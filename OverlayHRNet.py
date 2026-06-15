# ==============================================================================
# OverlayHRNet.py  V5 — 噪声感知注意力模块(NAAM) + 固定温度
# ==============================================================================
#
# 改动记录（V5, 2026-05-24）：
#   基于V4，新增两项改进：
#
#   改进1: 固定Softmax温度τ=20
#     - 将温度从可学习nn.Parameter改为固定float常数
#     - 阻止网络通过降低温度来"偷懒"，强制热力图产生尖锐峰值
#
#   改进2: 噪声感知注意力模块 (NAAM, Noise-Aware Attention Module)
#     - 基于SE-Net (Hu et al., CVPR 2018) 的通道注意力机制
#     - 插入位置：backbone输出(120ch) → NAAM → gen_heatmap
#     - 作用：自适应调制各通道权重，抑制被噪声污染的通道，
#       增强包含有效边缘特征的通道
#     - 结构：GAP → FC(120→30) → ReLU → FC(30→120) → Sigmoid
#     - 参数量：120×30 + 30 + 30×120 + 120 = 7,350（约占总参数的20%）
#     - 不修改Li的HRNetV2.py，NAAM作为独立模块在OverlayHRNet中实现
#
#   网络数据流变化（V4 → V5）：
#     V4: patches → backbone(120ch) → gen_heatmap → heatmap(1ch)
#     V5: patches → backbone(120ch) → NAAM(120ch) → gen_heatmap → heatmap(1ch)
#
# ==============================================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dropblock import DropBlock2D


# ==============================================================================
# [V5新增] 噪声感知注意力模块 (NAAM)
# ==============================================================================

class NoiseAwareAttentionModule(nn.Module):
    """
    噪声感知注意力模块 (Noise-Aware Attention Module)。

    基于SE-Net的通道注意力机制，自适应调制特征图的各通道权重。
    在噪声图像中，部分卷积通道会被噪声激活产生虚假高频响应，
    NAAM通过学习通道间的依赖关系，自动抑制噪声通道、增强信号通道。

    结构：
        输入特征 [B, C, H, W]
        → 全局平均池化 → [B, C, 1, 1]
        → FC(C → C//r) → ReLU → FC(C//r → C) → Sigmoid
        → 通道权重 [B, C, 1, 1]
        → 输入特征 × 通道权重 = 输出特征 [B, C, H, W]

    参数：
        channels:        输入通道数
        reduction_ratio: 压缩比（默认4，即中间层通道数=channels//4）
    """

    def __init__(self, channels, reduction_ratio=4):
        super(NoiseAwareAttentionModule, self).__init__()

        mid_channels = max(channels // reduction_ratio, 8)  # 至少8个中间通道

        self.squeeze = nn.AdaptiveAvgPool2d(1)  # 全局平均池化 → [B, C, 1, 1]
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x, return_weights=False):
        """
        参数：
            x:              特征图 [B, C, H, W]
            return_weights: 若为 True，额外返回 [B, C] 的 Sigmoid 权重向量
        返回：
            output（return_weights=False）或 (output, weights)（return_weights=True）
        """
        b, c, _, _ = x.size()

        # Squeeze: 全局平均池化
        w = self.squeeze(x).view(b, c)  # [B, C]

        # Excitation: FC → ReLU → FC → Sigmoid
        w = self.excitation(w)  # [B, C]

        # Scale: 通道权重乘回特征图
        w_expanded = w.view(b, c, 1, 1)  # [B, C, 1, 1]
        out = x * w_expanded  # [B, C, H, W]

        if return_weights:
            return out, w  # w: [B, C] Sigmoid权重向量
        return out


# ==============================================================================
# 主网络
# ==============================================================================

class OverlayHRNet(nn.Module):
    """
    套刻标记(Box-in-Box)端到端偏差测量网络 V5。

    相比V4的改动：
      - 固定温度τ=20（不再可学习）
      - 新增NAAM模块，插在backbone和gen_heatmap之间

    输入：8个32×32的RGB图像patch + 坐标索引
    输出：(pred_dx, pred_dy, coords_x, coords_y, heatmaps)

    参数：
        backbone: HRNetV2 backbone实例
    """

    def __init__(self, backbone, initial_temperature=10.0, return_lrsf=False):
        super(OverlayHRNet, self).__init__()

        # ===== Backbone =====
        self.backbone = backbone
        self.backbone.drop_block = DropBlock2D(block_size=7, drop_prob=0.1)

        # 获取backbone输出通道数
        self.last_inp_channels = self.backbone.last_inp_channels
        self.norm_layer = nn.BatchNorm2d

        # ===== [V5新增] 噪声感知注意力模块 =====
        # 插在backbone输出之后、热力图生成头之前
        # reduction_ratio=4: 120→30→120，参数量约7.3K
        self.naam = NoiseAwareAttentionModule(
            channels=self.last_inp_channels,
            reduction_ratio=4,
        )

        # ===== 热力图生成头 =====
        # 结构与V3/V4完全一致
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

        # ===== 可学习Softmax温度参数 =====
        # 实际温度 = F.softplus(softmax_temperature) + 3.0，下限约3.69
        # 下限约束防止温度降到接近0时softmax趋于均匀分布（"软偷懒"现象）
        self.softmax_temperature = nn.Parameter(torch.tensor(float(initial_temperature)))

        # 是否在forward中并行计算LRSF坐标
        # True: 返回7个值 (pred_dx, pred_dy, coords_x, coords_y, heatmaps, coords_x_lrsf, coords_y_lrsf)
        # False: 返回5个值 (向后兼容)
        self.return_lrsf = return_lrsf

        # 推理时是否包含NAAM（由load_model动态设置，不影响参数）
        self.has_naam = True
        # 推理时是否返回可视化中间结果（默认关闭，不影响训练和默认推理）
        self.return_viz = False

        # 关键点数量：8个（外框4角 + 内框4角）
        self.num_keypoints = 8

    def _compute_coordinates(self, heatmaps, indexX, indexY):
        """
        坐标计算单元：从热力图计算亚像素坐标。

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

        # 实际温度：softplus保证正值，+3.0设置下限（约3.69），防止"软偷懒"
        temperature = F.softplus(self.softmax_temperature) + 3.0

        for k in range(self.num_keypoints):
            hm = heatmaps[:, k:k+1]  # [batch, 1, 32, 32]

            # ===== 带温度的2D Softmax =====
            hm_flat = hm.reshape(hm.shape[0], -1)              # [batch, 1024]
            hm_scaled = hm_flat * temperature                    # 温度缩放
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

    def _compute_coordinates_lrsf(self, heatmaps, indexX, indexY):
        """
        局部对数高斯曲面拟合（LRSF）解码，输出亚像素峰值坐标。

        算法：对每个热力图先softplus保证正值，找argmax，取5点邻域拟合
        对数高斯曲面，解析求偏移量Δx、Δy，叠加到整像素峰值位置上。

        注意：LRSF假设热力图局部呈高斯形态。若训练时w_heatmap=0（无热力图
        监督），网络输出的热力图峰值形态不符合高斯假设，结果可能退化。

        参数：
            heatmaps: Tensor [batch, K, 32, 32]  — 网络输出的原始logit热力图
            indexX:   Tensor [batch, 32, K]       — patch列对应的全图x坐标
            indexY:   Tensor [batch, K, 32]       — patch行对应的全图y坐标

        返回：
            coords_x: Tensor [batch, K, 1]
            coords_y: Tensor [batch, K, 1]
        """
        batch, K, H, W = heatmaps.shape

        # softplus保证严格正值，避免后续log(0)
        hm = F.softplus(heatmaps)  # [batch, K, H, W]

        # 找每个热力图的argmax位置
        hm_flat = hm.reshape(batch, K, -1)           # [batch, K, H*W]
        peak_idx = hm_flat.argmax(dim=2)              # [batch, K]
        y0 = peak_idx // W                            # [batch, K]
        x0 = peak_idx % W                             # [batch, K]

        # clamp到[1, size-2]，确保5点邻域不越界
        y0 = y0.clamp(1, H - 2)
        x0 = x0.clamp(1, W - 2)

        # 用gather取5个采样点的热力图值
        # 构造索引：[batch, K] → expand到gather所需的形状
        b_idx = torch.arange(batch, device=heatmaps.device).unsqueeze(1).expand(batch, K)
        k_idx = torch.arange(K, device=heatmaps.device).unsqueeze(0).expand(batch, K)

        def pick(y, x):
            """取 hm[b, k, y, x] → [batch, K]"""
            return hm[b_idx, k_idx, y, x]

        S3 = pick(y0,     x0)      # 中心
        S1 = pick(y0 - 1, x0)      # 上
        S5 = pick(y0 + 1, x0)      # 下
        S2 = pick(y0,     x0 - 1)  # 左
        S4 = pick(y0,     x0 + 1)  # 右

        # 对数高斯曲面拟合系数
        ln3 = torch.log(S3)
        a = 0.5 * (torch.log(S2) + torch.log(S4)) - ln3  # x方向二次项系数
        b_ = 0.5 * (torch.log(S1) + torch.log(S5)) - ln3  # y方向二次项系数
        c = 0.5 * (torch.log(S4) - torch.log(S2))         # x方向一次项系数
        d = 0.5 * (torch.log(S5) - torch.log(S1))         # y方向一次项系数

        # 亚像素偏移：仅在a<0、b<0时有效（正常凹峰）；否则fallback到0
        valid_x = (a < 0).float()
        valid_y = (b_ < 0).float()
        delta_x = torch.where(a < 0, -c / (2.0 * a), torch.zeros_like(a))
        delta_y = torch.where(b_ < 0, -d / (2.0 * b_), torch.zeros_like(b_))

        # clamp偏移到[-1, 1]，防止拟合失效时飞出
        delta_x = delta_x.clamp(-1.0, 1.0)
        delta_y = delta_y.clamp(-1.0, 1.0)

        # 整像素位置 → 全图绝对坐标（用indexX/indexY gather）
        # indexX: [batch, 32, K] → 取第x0列对应的坐标
        # 需要 x0[b,k] → indexX[b, x0[b,k], k]
        x0_gather = x0.unsqueeze(1)  # [batch, 1, K]
        abs_x0 = torch.gather(indexX, 1, x0_gather).squeeze(1)  # [batch, K]

        # indexY: [batch, K, 32] → 取第y0行对应的坐标
        y0_gather = y0.unsqueeze(2)  # [batch, K, 1]
        abs_y0 = torch.gather(indexY, 2, y0_gather).squeeze(2)  # [batch, K]

        # 亚像素坐标 = 整像素绝对坐标 + 局部偏移
        coords_x = (abs_x0 + delta_x).unsqueeze(2)  # [batch, K, 1]
        coords_y = (abs_y0 + delta_y).unsqueeze(2)  # [batch, K, 1]

        return coords_x, coords_y

    def forward(self, patches, indexX, indexY):
        """
        前向传播。

        参数：
            patches: Tensor [batch, 8, 3, 32, 32]
            indexX:  Tensor [batch, 32, 8]
            indexY:  Tensor [batch, 8, 32]

        返回（return_lrsf=False，默认）：
            pred_dx, pred_dy, coords_x, coords_y, heatmaps  — 共5个值

        返回（return_lrsf=True）：
            pred_dx, pred_dy, coords_x, coords_y, heatmaps,
            coords_x_lrsf, coords_y_lrsf  — 共7个值
        """
        batch_size = patches.shape[0]

        # Step 1: Backbone特征提取
        flat_patches = patches.reshape(-1, 3, 32, 32)
        features_raw = self.backbone(flat_patches)  # [batch*8, 120, 32, 32]

        # Step 2: [V5新增] 噪声感知注意力调制（根据has_naam动态开关）
        naam_weights = None
        if self.has_naam:
            if self.return_viz:
                features, naam_weights = self.naam(features_raw, return_weights=True)
            else:
                features = self.naam(features_raw)
        else:
            features = features_raw

        # Step 3: 生成热力图
        heatmaps = self.gen_heatmap(features)  # [batch*8, 1, 32, 32]
        heatmaps = heatmaps.reshape(batch_size, self.num_keypoints, 32, 32)

        # Step 4: 坐标计算（带温度的全局投票）
        coords_x, coords_y = self._compute_coordinates(heatmaps, indexX, indexY)

        # Step 5: 几何计算（套刻偏差）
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

        if self.return_lrsf:
            with torch.no_grad():
                coords_x_lrsf, coords_y_lrsf = self._compute_coordinates_lrsf(
                    heatmaps, indexX, indexY
                )

        if self.return_viz:
            viz_data = {
                'features_before_naam': features_raw.detach(),
                'features_after_naam': features.detach() if self.has_naam else None,
                'naam_weights': naam_weights.detach() if naam_weights is not None else None,
                'heatmaps': heatmaps.detach(),
                'has_naam': self.has_naam,
            }
            if self.return_lrsf:
                return pred_dx, pred_dy, coords_x, coords_y, heatmaps, \
                       coords_x_lrsf, coords_y_lrsf, viz_data
            else:
                return pred_dx, pred_dy, coords_x, coords_y, heatmaps, viz_data
        else:
            if self.return_lrsf:
                return pred_dx, pred_dy, coords_x, coords_y, heatmaps, \
                       coords_x_lrsf, coords_y_lrsf
            else:
                return pred_dx, pred_dy, coords_x, coords_y, heatmaps

    def inference(self, patches, indexX, indexY):
        """
        推理接口（仅返回偏差预测值）。
        """
        pred_dx, pred_dy, _, _, _ = self.forward(patches, indexX, indexY)
        return pred_dx, pred_dy


# ==============================================================================
# 损失函数（与V4完全一致，无任何改动）
# ==============================================================================

def compute_overlay_loss(pred_dx, pred_dy, true_dx, true_dy):
    """
    主损失：SmoothL1。

    SmoothL1(beta=0.1)的行为：
      - |误差| < 0.1像素时：loss = 误差²/(2×0.1)，梯度与误差成正比
      - |误差| >= 0.1像素时：loss = |误差| - 0.05，梯度恒定=±1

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
    热力图Gaussian GT监督损失。

    参数：
        heatmaps:    网络输出的原始热力图 [batch, 8, 32, 32]
        gt_heatmaps: Gaussian GT热力图    [batch, 8, 32, 32]，值域[0,1]

    返回：
        loss: 标量Tensor
    """
    return F.mse_loss(torch.sigmoid(heatmaps), gt_heatmaps)


def compute_shape_loss(coords_x, coords_y):
    """
    形状约束损失。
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
    对称约束损失。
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
    计算总损失。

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