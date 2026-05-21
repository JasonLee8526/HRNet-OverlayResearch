# ==============================================================================
# OverlayHRNet.py  V4 — 热力图直接监督版
# ==============================================================================
#
# 改动记录（V4, 2026-05-01）：
#   针对V3训练中overlay_loss长期停滞（165轮仅从0.336降到0.313）的问题，
#   经过诊断确认根因是：
#     1) patch裁切+indexX/indexY的几何构造让均匀softmax就能给出~0.15px
#        精度的"免费"预测，网络缺乏足够强的梯度信号继续学习
#     2) MAE损失的恒定梯度无法聚焦亚像素小误差
#     3) 1024个位置上的softmax初始接近均匀分布，从均匀到尖峰的学习路径太长
#
#   本次改动包含三项修复：
#     修复1: Softmax温度缩放 — 在softmax前乘以可学习温度参数τ
#            (初始值=10.0)，使softmax分布更尖锐，对logit微小差异更敏感
#     修复2: 热力图Gaussian GT监督 — 为每个patch生成以角点精确位置为中心
#            的Gaussian target热力图，添加MSE loss直接驱动热力图学习尖峰
#     修复3: overlay_loss从MAE改为SmoothL1(beta=0.1) — 小误差时梯度
#            按比例缩小，大误差时保持稳定，更适合亚像素精度任务
#
#   网络输出接口变化：
#     V3 forward返回: (pred_dx, pred_dy, coords_x, coords_y)
#     V4 forward返回: (pred_dx, pred_dy, coords_x, coords_y, heatmaps)
#     新增heatmaps返回，用于在训练循环中计算热力图监督loss
# ==============================================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dropblock import DropBlock2D


class OverlayHRNet(nn.Module):
    """
    套刻标记(Box-in-Box)端到端偏差测量网络 V4。

    相比V3的改动：
      - 新增可学习温度参数 self.softmax_temperature，初始值10.0
      - forward() 额外返回 heatmaps，用于计算热力图GT监督loss

    输入：8个32×32的RGB图像patch + 坐标索引
    输出：(pred_dx, pred_dy, coords_x, coords_y, heatmaps)

    参数：
        backbone: HRNetV2 backbone实例
        initial_temperature: softmax温度初始值，默认10.0
    """

    def __init__(self, backbone, initial_temperature=10.0):
        super(OverlayHRNet, self).__init__()

        # ===== Backbone =====
        self.backbone = backbone
        self.backbone.drop_block = DropBlock2D(block_size=7, drop_prob=0.1)

        # 获取backbone输出通道数
        self.last_inp_channels = self.backbone.last_inp_channels
        self.norm_layer = nn.BatchNorm2d

        # ===== 热力图生成头 =====
        # 结构与V3完全一致
        self.gen_heatmap = nn.Sequential(
            nn.Conv2d(
                in_channels=self.last_inp_channels,
                out_channels=self.last_inp_channels,
                kernel_size=1, stride=1, padding=0
            ),
            self.norm_layer(self.last_inp_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=self.last_inp_channels,
                out_channels=1,
                kernel_size=1, stride=1, padding=0
            ),
        )

        # ===== [V4新增] Softmax温度参数 =====
        # 温度越大，softmax对logit差异越敏感，分布越尖锐
        # 使用nn.Parameter使其可学习，训练过程中网络自行调节最优温度
        # 初始值10.0：让初始分布就不至于完全均匀
        self.softmax_temperature = nn.Parameter(
            torch.tensor(float(initial_temperature))
        )

        # 关键点数量：8个（外框4角 + 内框4角）
        self.num_keypoints = 8

    def _compute_coordinates(self, heatmaps, indexX, indexY):
        """
        坐标计算单元：从热力图计算亚像素坐标。

        与V3的唯一区别：softmax前乘以温度参数τ。

        参数：
            heatmaps: Tensor [batch, num_keypoints, 32, 32]
            indexX:   Tensor [batch, 32, num_keypoints]
            indexY:   Tensor [batch, num_keypoints, 32]

        返回：
            coords_x: Tensor [batch, num_keypoints, 1]
            coords_y: Tensor [batch, num_keypoints, 1]
        """
        batch_size = heatmaps.shape[0]
        coords_x_list = []
        coords_y_list = []

        # 温度参数：用softplus确保始终为正数，+1.0防止温度过低退化回原样
        temperature = F.softplus(self.softmax_temperature) + 1.0

        for k in range(self.num_keypoints):
            hm = heatmaps[:, k:k+1]  # [batch, 1, 32, 32]

            # ===== 带温度的2D Softmax =====
            hm_flat = hm.reshape(hm.shape[0], -1)              # [batch, 1024]
            hm_scaled = hm_flat * temperature                    # [V4] 温度缩放
            hm_softmax = F.softmax(hm_scaled, dim=1)             # [batch, 1024]
            hm_softmax = hm_softmax.reshape(hm.shape)            # [batch, 1, 32, 32]
            hm_softmax = torch.squeeze(hm_softmax, dim=1)        # [batch, 32, 32]

            # ===== 全局投票计算X坐标 =====
            ix = indexX[:, :, k:k+1]  # [batch, 32, 1]
            x_coord = torch.squeeze(torch.matmul(hm_softmax, ix), dim=2)  # [batch, 32]
            x_coord = x_coord.sum(dim=1)  # [batch]
            x_coord = x_coord.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1]

            # ===== 全局投票计算Y坐标 =====
            iy = indexY[:, k:k+1, :]  # [batch, 1, 32]
            y_coord = torch.squeeze(torch.matmul(iy, hm_softmax), dim=1)  # [batch, 32]
            y_coord = y_coord.sum(dim=1)  # [batch]
            y_coord = y_coord.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1]

            coords_x_list.append(x_coord)
            coords_y_list.append(y_coord)

        coords_x = torch.cat(coords_x_list, dim=1)  # [batch, 8, 1]
        coords_y = torch.cat(coords_y_list, dim=1)  # [batch, 8, 1]

        return coords_x, coords_y

    def forward(self, patches, indexX, indexY):
        """
        前向传播。

        参数：
            patches: Tensor [batch, 8, 3, 32, 32]
            indexX:  Tensor [batch, 32, 8]
            indexY:  Tensor [batch, 8, 32]

        返回：
            pred_dx:   Tensor [batch, 1]     — 预测X方向偏差
            pred_dy:   Tensor [batch, 1]     — 预测Y方向偏差
            coords_x:  Tensor [batch, 8, 1]  — 8个关键点X坐标
            coords_y:  Tensor [batch, 8, 1]  — 8个关键点Y坐标
            heatmaps:  Tensor [batch, 8, 32, 32] — [V4新增] 原始热力图
        """
        batch_size = patches.shape[0]

        # Step 1: Backbone特征提取
        flat_patches = patches.reshape(-1, 3, 32, 32)
        features = self.backbone(flat_patches)

        # Step 2: 生成热力图
        heatmaps = self.gen_heatmap(features)  # [batch*8, 1, 32, 32]
        heatmaps = heatmaps.reshape(batch_size, self.num_keypoints, 32, 32)

        # Step 3: 坐标计算（带温度的全局投票）
        coords_x, coords_y = self._compute_coordinates(heatmaps, indexX, indexY)

        # Step 4: 几何计算（套刻偏差）
        outer_x = coords_x[:, 0:4, :]
        outer_y = coords_y[:, 0:4, :]
        inner_x = coords_x[:, 4:8, :]
        inner_y = coords_y[:, 4:8, :]

        outer_center_x = outer_x.mean(dim=1)
        outer_center_y = outer_y.mean(dim=1)
        inner_center_x = inner_x.mean(dim=1)
        inner_center_y = inner_y.mean(dim=1)

        pred_dx = inner_center_x - outer_center_x
        pred_dy = inner_center_y - outer_center_y

        # [V4] 额外返回heatmaps
        return pred_dx, pred_dy, coords_x, coords_y, heatmaps

    def inference(self, patches, indexX, indexY):
        """
        推理接口（仅返回偏差预测值）。
        """
        pred_dx, pred_dy, _, _, _ = self.forward(patches, indexX, indexY)
        return pred_dx, pred_dy


# ==============================================================================
# 损失函数
# ==============================================================================

def compute_overlay_loss(pred_dx, pred_dy, true_dx, true_dy):
    """
    [V4] 主损失：SmoothL1替代MAE。

    SmoothL1(beta=0.1)的行为：
      - |误差| < 0.1像素时：loss = 误差²/(2×0.1)，梯度与误差成正比
      - |误差| >= 0.1像素时：loss = |误差| - 0.05，梯度恒定=±1
    这样在接近正确答案时梯度自动变小，大误差时依然有强纠正信号。

    参数：
        pred_dx, pred_dy: 网络预测的偏差 [batch, 1]
        true_dx, true_dy: 仿真的真实偏差 [batch, 1]

    返回：
        loss: 标量Tensor
    """
    loss_x = F.smooth_l1_loss(pred_dx, true_dx, beta=0.1)
    loss_y = F.smooth_l1_loss(pred_dy, true_dy, beta=0.1)
    return loss_x + loss_y


def compute_heatmap_loss(heatmaps, gt_heatmaps):
    """
    [V4新增] 热力图Gaussian GT监督损失。

    直接用MSE监督网络输出的热力图，使其学会在角点位置产生尖峰。
    对原始热力图做sigmoid映射到[0,1]后，与归一化的Gaussian GT比较。

    参数：
        heatmaps:    网络输出的原始热力图 [batch, 8, 32, 32]
        gt_heatmaps: Gaussian GT热力图    [batch, 8, 32, 32]，值域[0,1]

    返回：
        loss: 标量Tensor
    """
    return F.mse_loss(torch.sigmoid(heatmaps), gt_heatmaps)


def compute_shape_loss(coords_x, coords_y):
    """
    形状约束损失（与V3完全一致）。
    """
    def diag_loss(cx, cy, idx0, idx1, idx2, idx3):
        d1_x = cx[:, idx2, :] - cx[:, idx0, :]
        d1_y = cy[:, idx2, :] - cy[:, idx0, :]
        diag1 = torch.sqrt(d1_x ** 2 + d1_y ** 2 + 1e-8)

        d2_x = cx[:, idx3, :] - cx[:, idx1, :]
        d2_y = cy[:, idx3, :] - cy[:, idx1, :]
        diag2 = torch.sqrt(d2_x ** 2 + d2_y ** 2 + 1e-8)

        return torch.mean(torch.abs(diag1 - diag2))

    outer_loss = diag_loss(coords_x, coords_y, 0, 1, 2, 3)
    inner_loss = diag_loss(coords_x, coords_y, 4, 5, 6, 7)

    return outer_loss + inner_loss


def compute_symmetry_loss(coords_x, coords_y):
    """
    对称约束损失（与V3完全一致）。
    """
    def edge_symmetry_loss(cx, cy, idx_tl, idx_tr, idx_br, idx_bl):
        top_w = cx[:, idx_tr, :] - cx[:, idx_tl, :]
        bot_w = cx[:, idx_br, :] - cx[:, idx_bl, :]
        w_loss = torch.mean(torch.abs(top_w - bot_w))

        left_h = cy[:, idx_bl, :] - cy[:, idx_tl, :]
        right_h = cy[:, idx_br, :] - cy[:, idx_tr, :]
        h_loss = torch.mean(torch.abs(left_h - right_h))

        return w_loss + h_loss

    outer_sym = edge_symmetry_loss(coords_x, coords_y, 0, 1, 2, 3)
    inner_sym = edge_symmetry_loss(coords_x, coords_y, 4, 5, 6, 7)

    return outer_sym + inner_sym


def compute_total_loss(pred_dx, pred_dy, true_dx, true_dy,
                       coords_x, coords_y, heatmaps, gt_heatmaps,
                       w_overlay=1.0, w_heatmap=1.0,
                       w_shape=0.1, w_symmetry=0.1):
    """
    [V4] 计算总损失。

    总损失 = overlay×w_overlay + heatmap×w_heatmap + shape×w_shape + sym×w_symmetry

    参数：
        pred_dx, pred_dy: 预测偏差 [batch, 1]
        true_dx, true_dy: 真实偏差 [batch, 1]
        coords_x, coords_y: 角点坐标 [batch, 8, 1]
        heatmaps:    网络输出热力图 [batch, 8, 32, 32]
        gt_heatmaps: Gaussian GT热力图 [batch, 8, 32, 32]
        w_overlay, w_heatmap, w_shape, w_symmetry: 各损失分量的权重

    返回：
        total_loss, overlay_loss, heatmap_loss, shape_loss, symmetry_loss
    """
    overlay_loss = compute_overlay_loss(pred_dx, pred_dy, true_dx, true_dy)
    heatmap_loss = compute_heatmap_loss(heatmaps, gt_heatmaps)
    shape_loss = compute_shape_loss(coords_x, coords_y)
    symmetry_loss = compute_symmetry_loss(coords_x, coords_y)

    total_loss = (w_overlay * overlay_loss +
                  w_heatmap * heatmap_loss +
                  w_shape * shape_loss +
                  w_symmetry * symmetry_loss)

    return total_loss, overlay_loss, heatmap_loss, shape_loss, symmetry_loss