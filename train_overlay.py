# ==============================================================================
# train_overlay.py
# 功能：套刻标记HRNet偏差测量网络的训练、验证和评估主入口
#
# 说明：
#   本文件是整个工程的运行入口，独立于yulongli的原始main.py。
#   它实现了完整的训练流程，包括：
#     1. 创建仿真数据集（动态生成Box-in-Box套刻标记图像）
#     2. 初始化网络模型（基于HRNetV2 backbone）
#     3. 训练循环（含学习率warmup、checkpoint保存、验证）
#     4. 系统性评估（与C++端TraditionalMethodTest()的测试模式一致）
#
#   训练策略完全遵循Li文献：
#     - 优化器：SGD, momentum=0.9, weight_decay=1e-4
#     - 学习率：从0.001开始，5个epoch warmup到0.01，之后多步衰减
#     - Batch size：8（与原文一致，因为每个样本包含8个patch）
#     - 总训练轮数：150 epochs
#
# 使用方法：
#   训练模式：  python train_overlay.py --mode train
#   评估模式：  python train_overlay.py --mode eval
#   可视化模式：python train_overlay.py --mode visualize
# ==============================================================================

import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.backends import cudnn

# 导入工程内的模块
from HRNetV2 import hrnet8
from OverlayHRNet import (
    OverlayHRNet,
    compute_total_loss,
    compute_overlay_loss,
    compute_heatmap_loss,
)
from OverlayDataset import OverlayDataset, OverlayTestDataset


def check_dir(root_dir):
    """创建必要的输出目录"""
    dirs = [
        root_dir,
        os.path.join(root_dir, "checkpoints"),
        os.path.join(root_dir, "logs"),
        os.path.join(root_dir, "visualizations"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def train(args):
    """
    训练主函数。

    训练流程：
      1. 创建训练集和验证集（动态仿真生成）
      2. 初始化模型和优化器
      3. 执行训练循环（每个epoch: 训练 → 验证 → 保存checkpoint）
      4. 训练结束后自动进行评估
    """
    # ===== 基础设置 =====
    root_dir = args.output_dir
    check_dir(root_dir)

    # 创建本次实验专属日志目录（以时间命名，不覆盖历史记录）
    experiment_time = time.strftime('%Y%m%d%H%M%S')
    experiment_dir = os.path.join(root_dir, "logs", experiment_time)
    os.makedirs(experiment_dir, exist_ok=True)

    # GPU/CPU设备选择
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[设备] 使用: {device}")
    if torch.cuda.is_available():
        print(f"[设备] GPU: {torch.cuda.get_device_name(0)}")
        cudnn.benchmark = True
        cudnn.deterministic = True
        cudnn.enabled = True

    torch.set_printoptions(precision=10)

    # ===== 创建数据集（V3：课程学习版） =====
    print("\n[数据] 创建训练数据集（V3 课程学习）...")
    dataset_train = OverlayDataset(
        num_samples=args.train_samples,
        image_size=args.image_size,
        outer_half=args.outer_half,
        inner_half=args.inner_half,
        patch_size=32,
        supersample=args.supersample,
        shift_range=(-args.max_shift, args.max_shift),
        is_validation=False,
        initial_stage=1,
    )
    print(f"  训练样本数: {len(dataset_train)}")
    train_dist = dataset_train.get_complexity_distribution()
    print("  退化复杂度分布:")
    for k, v in sorted(train_dist.items()):
        print(f"    {k}项退化: {v['count']}个 ({v['ratio']})")

    print("[数据] 创建验证数据集（固定第2阶段参数，保证跨阶段可比）...")
    dataset_valid = OverlayDataset(
        num_samples=args.valid_samples,
        image_size=args.image_size,
        outer_half=args.outer_half,
        inner_half=args.inner_half,
        patch_size=32,
        supersample=args.supersample,
        shift_range=(-args.max_shift, args.max_shift),
        is_validation=True,
    )
    print(f"  验证样本数: {len(dataset_valid)}")

    data_loader_train = DataLoader(
        dataset=dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True,
    )
    data_loader_valid = DataLoader(
        dataset=dataset_valid,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=8,
        pin_memory=True if torch.cuda.is_available() else False,
        persistent_workers=True,
    )

    # ===== 创建模型 =====
    print("\n[模型] 初始化 OverlayHRNet...")
    backbone = hrnet8(pretrained=False)
    model = OverlayHRNet(backbone)
    model.to(device)

    # 统计模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数量: {trainable_params:,}")

    # ===== 优化器和学习率策略 =====
    # 完全遵循Li文献的训练协议：SGD, momentum=0.9, weight_decay=1e-4
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr_init,
        momentum=0.9,
        weight_decay=1e-4,
        nesterov=False,
    )

    # 学习率策略：课程学习版 —— 每阶段独立 warmup + 余弦退火
    # 阶段1（1~100轮）: warmup 3轮 → 0.01 → 余弦退火到 0.0001
    # 阶段2（101~200轮）: warmup 2轮 → 0.005 → 余弦退火到 0.0001
    # 阶段3（201~300轮）: warmup 2轮 → 0.002 → 余弦退火到 0.00001
    import math

    stage_config = {
        1: {'start': 1,   'end': 100, 'warmup': 3, 'lr_max': 0.01,  'lr_min': 0.0001},
        2: {'start': 101, 'end': 200, 'warmup': 2, 'lr_max': 0.005, 'lr_min': 0.0001},
        3: {'start': 201, 'end': 300, 'warmup': 2, 'lr_max': 0.002, 'lr_min': 0.00001},
    }

    def get_lr_for_epoch(epoch):
        """根据epoch返回目标学习率（课程学习版）"""
        for stage_id, cfg in stage_config.items():
            if cfg['start'] <= epoch <= cfg['end']:
                local_epoch = epoch - cfg['start']  # 阶段内的相对epoch
                warmup = cfg['warmup']
                lr_max = cfg['lr_max']
                lr_min = cfg['lr_min']
                stage_len = cfg['end'] - cfg['start'] + 1
                cosine_epochs = stage_len - warmup

                if local_epoch < warmup:
                    # warmup：从lr_min线性增长到lr_max
                    return lr_min + (lr_max - lr_min) * (local_epoch + 1) / warmup
                else:
                    # 余弦退火：从lr_max平滑衰减到lr_min
                    progress = (local_epoch - warmup) / max(cosine_epochs, 1)
                    cosine_value = 0.5 * (1.0 + math.cos(math.pi * progress))
                    return lr_min + (lr_max - lr_min) * cosine_value
        return 0.00001  # fallback

    def lr_lambda(epoch):
        target_lr = get_lr_for_epoch(epoch + 1)  # epoch从0开始，训练从1开始
        return target_lr / args.lr_init  # LambdaLR乘以base_lr

    lrScheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ===== 检查是否有已有的checkpoint可以恢复 =====
    start_epoch = 1
    best_valid_loss = float('inf')
    best_epoch = 0
    train_losses = []
    valid_losses = []

    ckpt_path = os.path.join(root_dir, "checkpoints", "checkpoint.pth")
    if os.path.exists(ckpt_path) and args.resume:
        print(f"\n[恢复] 从 {ckpt_path} 加载checkpoint...")
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint['model'],strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_valid_loss = checkpoint.get('best_valid_loss', float('inf'))
        best_epoch = checkpoint.get('best_epoch', 0)
        train_losses = checkpoint.get('train_losses', [])
        valid_losses = checkpoint.get('valid_losses', [])
        print(f"  从第 {start_epoch} 轮继续训练，最佳验证Loss: {best_valid_loss:.6f} (第{best_epoch}轮)")

        # 恢复学习率调度器到正确的epoch位置
        # 逐步推进scheduler使其内部状态与当前epoch对齐
        for _ in range(start_epoch - 1):
            lrScheduler.step()
        print(f"  学习率已恢复到: {optimizer.param_groups[0]['lr']:.6f}")
    else:
        print("\n[开始] 从头训练新模型")

    # ===== 打开日志文件（全部写入本次实验目录） =====
    # 简要日志（与控制台输出一致）
    log_path = os.path.join(experiment_dir, "training_log.txt")
    log_file = open(log_path, 'w', encoding='utf-8')

    # CSV日志（用于数据分析）
    csv_path = os.path.join(experiment_dir, "training_metrics.csv")
    csv_file = open(csv_path, 'w', encoding='utf-8')
    csv_file.write("epoch,lr,temperature,train_total,train_overlay,train_heatmap,train_shape,train_sym,"
                   "valid_total,valid_overlay,best_epoch,best_loss,time_sec\n")

    # 详细日志（记录完整实验配置和每轮详细数据）
    detail_path = os.path.join(experiment_dir, "training_detail.txt")
    detail_file = open(detail_path, 'w', encoding='utf-8')

    # ===== 构建退化复杂度分布字符串（用于日志） =====
    train_dist = dataset_train.get_complexity_distribution()
    dist_lines = ""
    for k, v in sorted(train_dist.items()):
        dist_lines += f"    {k}项退化: {v['count']}个 ({v['ratio']})\n"

    # ===== 写入实验配置信息 =====
    config_header = (
        f"{'='*80}\n"
        f"  实验配置记录 (V4 — 热力图GT监督版)\n"
        f"{'='*80}\n"
        f"  实验ID:       {experiment_time}\n"
        f"  开始时间:     {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"  设备:         {device}\n"
        f"  GPU:          {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}\n"
        f"{'─'*80}\n"
        f"  [数据集参数]\n"
        f"  训练样本数:   {len(dataset_train)}\n"
        f"  验证样本数:   {len(dataset_valid)}\n"
        f"  图像尺寸:     {args.image_size}x{args.image_size}\n"
        f"  外框尺寸:     {args.outer_half*2}x{args.outer_half*2}\n"
        f"  内框尺寸:     {args.inner_half*2}x{args.inner_half*2}\n"
        f"  超采样倍率:   {args.supersample}x\n"
        f"  偏移范围:     +/-{args.max_shift} px\n"
        f"{'─'*80}\n"
        f"  [课程学习 — 3阶段退化参数]\n"
        # f"  阶段1(1-100):   PSF≤0.8  blur_y≤1.2  defocus≤0.8  noise≤8   rot±1.0°\n"
        # f"  阶段2(101-200): PSF≤1.2  blur_y≤2.5  defocus≤1.8  noise≤12  rot±1.5°\n"
        # f"  阶段3(201-300): PSF≤1.5  blur_y≤3.5  defocus≤2.5  noise≤15  rot±2.0°\n"
        f"  阶段1(1-100):   PSF≤0.8  blur_y≤0.8  defocus≤0.5  noise≤3   rot±3.0°\n"
        f"  阶段2(101-150): PSF≤1.2  blur_y≤1.5  defocus≤1.0  noise≤10  rot±5.0°\n"
        f"  阶段3(151-200): PSF≤1.5  blur_y≤2.5  defocus≤1.5  noise≤15  rot±5.0°\n"
        f"  验证集固定:     第2阶段参数（跨阶段可比）\n"
        f"{'─'*80}\n"
        f"  [退化复杂度分布（训练集）]\n"
        f"{dist_lines}"
        f"{'─'*80}\n"
        f"  [训练参数]\n"
        f"  总轮数:       {args.epochs}\n"
        f"  批大小:       {args.batch_size}\n"
        f"  初始学习率:   {args.lr_init}\n"
        f"  优化器:       SGD (momentum=0.9, weight_decay=1e-4)\n"
        f"  学习率策略:   课程学习版（每阶段独立warmup+余弦退火）\n"
        f"    阶段1: warmup 3轮→0.01  → cosine → 0.0001\n"
        f"    阶段2: warmup 2轮→0.005 → cosine → 0.0001\n"
        f"    阶段3: warmup 2轮→0.002 → cosine → 0.00001\n"
        f"  Loss权重:     overlay=1.0, heatmap=1.0, shape=0.1, symmetry=0.1\n"
        f"  DataLoader:   num_workers=8, persistent_workers=True\n"
        f"{'─'*80}\n"
        f"  [模型参数]\n"
        f"  Backbone:     HRNet8\n"
        f"  总参数量:     {total_params:,}\n"
        f"  可训练参数量: {trainable_params:,}\n"
        f"  起始轮次:     {start_epoch}\n"
        f"  恢复训练:     {'是' if start_epoch > 1 else '否'}\n"
        f"{'='*80}\n\n"
    )
    detail_file.write(config_header)
    log_file.write(config_header)
    print(config_header)

    # 详细日志的表头
    detail_file.write(
        f"{'Epoch':>6} | {'LR':>12} {'Temp':>6} | "
        f"{'Train_Total':>12} {'Train_Ovly':>12} {'Train_HMap':>12} {'Train_Shape':>12} {'Train_Sym':>12} | "
        f"{'Valid_Total':>12} {'Valid_Ovly':>12} | "
        f"{'Best_Ep':>8} {'Best_Loss':>12} | "
        f"{'Time(s)':>8} {'Cumul(min)':>10}\n"
    )
    detail_file.write(f"{'─'*170}\n")

    # 记录累计时间
    total_elapsed = 0.0

    # ===== 训练循环 =====
    print(f"\n{'='*70}")
    print(f"  开始训练: 第{start_epoch}轮 → 第{args.epochs}轮")
    print(f"{'='*70}")

    # 检测是否已完成所有轮次（从checkpoint恢复时可能发生）
    if start_epoch > args.epochs:
        print(f"\n[提示] 训练已在之前完成（已训练{start_epoch-1}轮）。")
        print(f"  如需重新训练，请删除 {ckpt_path} 后重新运行。")
        print(f"  如需仅评估，请运行: python train_overlay.py --mode eval")
        log_file.close()
        csv_file.close()
        detail_file.close()
        # 直接进入评估
        evaluate(args, experiment_dir=experiment_dir)
        return

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()

        # ----- 课程学习：阶段切换 -----
        # if epoch <= 100:
        #     new_stage = 1
        # elif epoch <= 200:
        #     new_stage = 2
        # else:
        #     new_stage = 3

        if epoch <= 100:
            new_stage = 1
        elif epoch <= 150:
            new_stage = 2
        else:
            new_stage = 3

        current_stage = dataset_train.get_current_stage()
        if new_stage != current_stage:
            dataset_train.set_curriculum_stage(new_stage)
            stage_msg = (
                f"\n{'='*70}\n"
                f"  [课程学习] 切换到第{new_stage}阶段 (Epoch {epoch})\n"
                f"  PSF sigma上限: {dataset_train._current_ranges['base_psf_sigma'][1]}\n"
                f"  非对称模糊sigma_y上限: {dataset_train._current_ranges['blur_sigma_y'][1]}\n"
                f"  离焦inner_sigma上限: {dataset_train._current_ranges['inner_defocus_sigma'][1]}\n"
                f"  CCD噪声read_std上限: {dataset_train._current_ranges['read_noise_std'][1]}\n"
                f"  旋转范围: {dataset_train._current_ranges['rotation_range']}\n"
                f"{'='*70}\n"
            )
            print(stage_msg)
            log_file.write(stage_msg)
            detail_file.write(stage_msg)

        # ----- 训练阶段 -----
        model.train()
        model.backbone.__setattr__("Istrain", True)  # 启用DropBlock
        torch.set_grad_enabled(True)

        train_loss_sum = 0.0
        train_overlay_sum = 0.0
        train_heatmap_sum = 0.0
        train_shape_sum = 0.0
        train_sym_sum = 0.0
        num_batches = 0

        for batch_idx, data in enumerate(data_loader_train):
            patches, indexX, indexY, gt_heatmaps, true_dx, true_dy = data

            # 数据送入设备
            patches = patches.to(device)
            indexX = indexX.to(device)
            indexY = indexY.to(device)
            gt_heatmaps = gt_heatmaps.to(device)
            true_dx = true_dx.to(device)
            true_dy = true_dy.to(device)

            # 前向传播（V4: 额外返回heatmaps）
            pred_dx, pred_dy, coords_x, coords_y, heatmaps = model(patches, indexX, indexY)


            # ===== [诊断] 仅在每个 epoch 的第一个 batch 打印一次 =====
            if batch_idx == 0 and (epoch == 1 or epoch % 20 == 0):
                with torch.no_grad():
                    gt0 = gt_heatmaps[0, 0]
                    pred0 = torch.sigmoid(heatmaps[0, 0])
                    gt_argmax = gt0.flatten().argmax().item()
                    pred_argmax = pred0.flatten().argmax().item()
                    gt_peaks_batch = []
                    for s_idx in range(min(4, gt_heatmaps.shape[0])):
                        a = gt_heatmaps[s_idx, 0].flatten().argmax().item()
                        gt_peaks_batch.append((a % 32, a // 32))
                    print(f"\n  [诊断 Epoch {epoch}]")
                    print(f"    GT: range=[{gt0.min():.3f},{gt0.max():.3f}] "
                          f"sum={gt0.sum():.2f} argmax=({gt_argmax%32},{gt_argmax//32})")
                    print(f"    Pred(sigmoid): range=[{pred0.min():.3f},{pred0.max():.3f}] "
                          f"sum={pred0.sum():.2f} argmax=({pred_argmax%32},{pred_argmax//32})")
                    print(f"    GT 前4样本峰值: {gt_peaks_batch}")
                    print(f"    Heatmap MSE: {F.mse_loss(pred0, gt0).item():.4f}\n")
            # ===== [诊断结束] =====

            # 计算损失（V4: 新增heatmap_loss）
            total_loss, overlay_loss, heatmap_loss, shape_loss, sym_loss = compute_total_loss(
                pred_dx, pred_dy, true_dx, true_dy, coords_x, coords_y,
                heatmaps, gt_heatmaps,
                w_overlay=1.0, w_heatmap=1.0, w_shape=0.1, w_symmetry=0.1,
            )

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # 累计统计
            train_loss_sum += total_loss.item()
            train_overlay_sum += overlay_loss.item()
            train_heatmap_sum += heatmap_loss.item()
            train_shape_sum += shape_loss.item()
            train_sym_sum += sym_loss.item()
            num_batches += 1

            # 每50个batch打印一次进度
            if (batch_idx + 1) % 50 == 0:
                print(f"  [Epoch {epoch}] Batch {batch_idx+1}/{len(data_loader_train)}, "
                      f"Loss: {total_loss.item():.6f}, "
                      f"Overlay: {overlay_loss.item():.6f}")

        # 学习率更新
        lrScheduler.step()

        # epoch训练平均损失
        avg_train_loss = train_loss_sum / num_batches
        avg_train_overlay = train_overlay_sum / num_batches
        avg_train_heatmap = train_heatmap_sum / num_batches
        avg_train_shape = train_shape_sum / num_batches
        avg_train_sym = train_sym_sum / num_batches

        # ----- 验证阶段 -----
        model.eval()
        model.backbone.__setattr__("Istrain", False)  # 关闭DropBlock
        torch.set_grad_enabled(False)

        valid_loss_sum = 0.0
        valid_overlay_sum = 0.0
        valid_num_batches = 0

        for data in data_loader_valid:
            patches, indexX, indexY, gt_heatmaps, true_dx, true_dy = data

            patches = patches.to(device)
            indexX = indexX.to(device)
            indexY = indexY.to(device)
            gt_heatmaps = gt_heatmaps.to(device)
            true_dx = true_dx.to(device)
            true_dy = true_dy.to(device)

            pred_dx, pred_dy, coords_x, coords_y, heatmaps = model(patches, indexX, indexY)

            total_loss, overlay_loss, _, _, _ = compute_total_loss(
                pred_dx, pred_dy, true_dx, true_dy, coords_x, coords_y,
                heatmaps, gt_heatmaps,
            )

            valid_loss_sum += total_loss.item()
            valid_overlay_sum += overlay_loss.item()
            valid_num_batches += 1

        avg_valid_loss = valid_loss_sum / valid_num_batches
        avg_valid_overlay = valid_overlay_sum / valid_num_batches

        # 记录损失
        train_losses.append(avg_train_loss)
        valid_losses.append(avg_valid_loss)

        # 更新最佳模型
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            best_epoch = epoch
            # 保存最佳模型
            best_path = os.path.join(root_dir, "checkpoints", "best_model.pth")
            torch.save(model.state_dict(), best_path)

        # 保存checkpoint
        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'best_valid_loss': best_valid_loss,
            'best_epoch': best_epoch,
            'train_losses': train_losses,
            'valid_losses': valid_losses,
        }
        torch.save(checkpoint, ckpt_path)

        epoch_time = time.time() - epoch_start
        total_elapsed += epoch_time
        current_lr = optimizer.param_groups[0]['lr']

        # 获取当前温度值（V4）
        current_temperature = (F.softplus(model.softmax_temperature) + 3.0).item()
        # current_temperature = model.softmax_temperature

        # 打印epoch总结（控制台 + 简要日志）
        summary = (
            f"[Epoch {epoch:3d}/{args.epochs}] "
            f"lr={current_lr:.6f} τ={current_temperature:.1f} | "
            f"Train: total={avg_train_loss:.6f} overlay={avg_train_overlay:.6f} "
            f"heatmap={avg_train_heatmap:.6f} "
            f"shape={avg_train_shape:.6f} sym={avg_train_sym:.6f} | "
            f"Valid: total={avg_valid_loss:.6f} overlay={avg_valid_overlay:.6f} | "
            f"Best: epoch={best_epoch} loss={best_valid_loss:.6f} | "
            f"Time: {epoch_time:.1f}s"
        )
        print(summary)
        log_file.write(summary + "\n")
        log_file.flush()

        # 写入CSV日志
        csv_file.write(f"{epoch},{current_lr:.8f},{current_temperature:.4f},"
                       f"{avg_train_loss:.8f},{avg_train_overlay:.8f},"
                       f"{avg_train_heatmap:.8f},{avg_train_shape:.8f},{avg_train_sym:.8f},"
                       f"{avg_valid_loss:.8f},"
                       f"{avg_valid_overlay:.8f},{best_epoch},{best_valid_loss:.8f},{epoch_time:.1f}\n")
        csv_file.flush()

        # 写入详细日志（对齐表格格式，含累计时间）
        detail_line = (
            f"{epoch:6d} | {current_lr:12.8f} {current_temperature:6.1f} | "
            f"{avg_train_loss:12.8f} {avg_train_overlay:12.8f} {avg_train_heatmap:12.8f} {avg_train_shape:12.8f} {avg_train_sym:12.8f} | "
            f"{avg_valid_loss:12.8f} {avg_valid_overlay:12.8f} | "
            f"{best_epoch:8d} {best_valid_loss:12.8f} | "
            f"{epoch_time:8.1f} {total_elapsed/60:10.1f}\n"
        )
        detail_file.write(detail_line)
        detail_file.flush()

    # ===== 训练结束，写入总结 =====
    end_time_str = time.strftime('%Y-%m-%d %H:%M:%S')

    train_summary = (
        f"\n{'='*80}\n"
        f"  训练总结\n"
        f"{'='*80}\n"
        f"  结束时间:       {end_time_str}\n"
        f"  总耗时:         {total_elapsed/60:.1f} 分钟 ({total_elapsed/3600:.2f} 小时)\n"
        f"  完成轮数:       {args.epochs}\n"
        f"  最佳轮次:       第 {best_epoch} 轮\n"
        f"  最佳验证Loss:   {best_valid_loss:.8f}\n"
        f"  最终训练overlay: {avg_train_overlay:.8f}\n"
        f"  最终验证overlay: {avg_valid_overlay:.8f}\n"
        f"  最终温度τ:      {current_temperature:.2f}\n"
        f"  模型保存路径:   {os.path.join(root_dir, 'checkpoints')}\n"
        f"  日志保存路径:   {experiment_dir}\n"
        f"{'='*80}\n"
    )

    log_file.write(train_summary)
    detail_file.write(train_summary)
    print(train_summary)

    log_file.close()
    csv_file.close()
    detail_file.close()

    print(f"本次实验日志保存在: {experiment_dir}")
    print(f"  - training_log.txt    (简要日志)")
    print(f"  - training_metrics.csv (CSV数据)")
    print(f"  - training_detail.txt  (详细日志)")

    # 训练完成后自动评估，评估结果也保存到本次实验目录
    print("\n" + "=" * 70)
    print("  自动评估开始")
    print("=" * 70)
    evaluate(args, experiment_dir=experiment_dir)


def evaluate(args, experiment_dir=None):
    """
    系统性评估函数。

    模拟C++端TraditionalMethodTest()的测试模式：
    对X轴、Y轴分别进行0.1~1.0的阶梯偏移测试，统计MAE和RMSE。

    参数：
        args: 命令行参数
        experiment_dir: 实验目录路径，如果提供则将结果保存到该目录
    """
    root_dir = args.output_dir
    # 评估结果保存路径：优先使用实验目录，否则使用默认logs目录
    if experiment_dir is None:
        # 手动eval模式时创建新的实验目录
        experiment_dir = os.path.join(root_dir, "logs", time.strftime('%Y%m%d%H%M%S') + "_eval")
        os.makedirs(experiment_dir, exist_ok=True)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ===== 加载最佳模型 =====
    best_path = os.path.join(root_dir, "checkpoints", "best_model.pth")
    if not os.path.exists(best_path):
        print(f"[错误] 未找到最佳模型: {best_path}")
        print("  请先运行训练: python train_overlay.py --mode train")
        return

    print(f"[模型] 加载最佳模型: {best_path}")
    backbone = hrnet8(pretrained=False)
    model = OverlayHRNet(backbone)
    model.load_state_dict(torch.load(best_path, map_location=device), strict=True)
    model.to(device)
    model.eval()
    model.backbone.__setattr__("Istrain", False)

    # ===== 创建测试数据集 =====
    test_dataset = OverlayTestDataset(
        image_size=args.image_size,
        outer_half=args.outer_half,
        inner_half=args.inner_half,
        patch_size=32,
        supersample=args.supersample,
        # noise_std=5.0,
        # blur_sigma=0.5,
        # angle=0.0,
        repeats=20,  # 每个条件重复20次取平均
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # ===== 逐样本评估 =====
    # 分别收集普通case和理想case的结果
    results_normal = {}   # key: (shift_x, shift_y), value: list of (err_x, err_y)
    results_ideal = {}    # 同上，仅理想case

    # 获取理想case的起始索引
    ideal_start = test_dataset.ideal_start_index
    num_repeats = test_dataset.repeats

    print("\n[评估] 开始系统性测试...")
    with torch.no_grad():
        for sample_idx, (patches, indexX, indexY, gt_heatmaps, true_dx, true_dy) in enumerate(test_loader):
            patches = patches.to(device)
            indexX = indexX.to(device)
            indexY = indexY.to(device)

            pred_dx, pred_dy = model.inference(patches, indexX, indexY)

            td = (round(true_dx.item(), 2), round(true_dy.item(), 2))
            err_x = pred_dx.item() - true_dx.item()
            err_y = pred_dy.item() - true_dy.item()

            # 判断当前样本属于普通case还是理想case
            case_idx = sample_idx // num_repeats
            if case_idx >= ideal_start:
                if td not in results_ideal:
                    results_ideal[td] = []
                results_ideal[td].append((err_x, err_y))
            else:
                if td not in results_normal:
                    results_normal[td] = []
                results_normal[td].append((err_x, err_y))

    # ===== 打印普通case结果表格 =====
    print("\n" + "=" * 95)
    print("  普通测试用例（含噪声 std=5.0, 模糊 sigma=0.5）")
    print("=" * 95)
    print(f"{'真实偏移':^20} | {'平均误差X':^15} | {'平均误差Y':^15} | {'MAE_X':^12} | {'MAE_Y':^12}")
    print("-" * 95)

    all_mae_x = []
    all_mae_y = []

    for key in sorted(results_normal.keys()):
        errs = results_normal[key]
        errs_x = [e[0] for e in errs]
        errs_y = [e[1] for e in errs]
        mean_err_x = np.mean(errs_x)
        mean_err_y = np.mean(errs_y)
        mae_x = np.mean(np.abs(errs_x))
        mae_y = np.mean(np.abs(errs_y))
        all_mae_x.append(mae_x)
        all_mae_y.append(mae_y)
        shift_str = f"({key[0]:.2f}, {key[1]:.2f})"
        print(f"{shift_str:^20} | {mean_err_x:^15.6f} | {mean_err_y:^15.6f} | {mae_x:^12.6f} | {mae_y:^12.6f}")

    print("-" * 95)
    total_mae_x = np.mean(all_mae_x) if all_mae_x else 0
    total_mae_y = np.mean(all_mae_y) if all_mae_y else 0
    print(f"{'普通用例平均':^20} | {'---':^15} | {'---':^15} | {total_mae_x:^12.6f} | {total_mae_y:^12.6f}")
    print("=" * 95)

    # ===== 打印理想case结果表格 =====
    print("\n" + "=" * 95)
    print("  理想测试用例（无噪声、无模糊、无旋转）")
    print("=" * 95)
    print(f"{'真实偏移':^20} | {'平均误差X':^15} | {'平均误差Y':^15} | {'MAE_X':^12} | {'MAE_Y':^12}")
    print("-" * 95)

    ideal_mae_x = []
    ideal_mae_y = []

    for key in sorted(results_ideal.keys()):
        errs = results_ideal[key]
        errs_x = [e[0] for e in errs]
        errs_y = [e[1] for e in errs]
        mean_err_x = np.mean(errs_x)
        mean_err_y = np.mean(errs_y)
        mae_x = np.mean(np.abs(errs_x))
        mae_y = np.mean(np.abs(errs_y))
        ideal_mae_x.append(mae_x)
        ideal_mae_y.append(mae_y)
        shift_str = f"({key[0]:.2f}, {key[1]:.2f}) [Ideal]"
        print(f"{shift_str:^20} | {mean_err_x:^15.6f} | {mean_err_y:^15.6f} | {mae_x:^12.6f} | {mae_y:^12.6f}")

    print("-" * 95)
    total_ideal_mae_x = np.mean(ideal_mae_x) if ideal_mae_x else 0
    total_ideal_mae_y = np.mean(ideal_mae_y) if ideal_mae_y else 0
    print(f"{'理想用例平均':^20} | {'---':^15} | {'---':^15} | {total_ideal_mae_x:^12.6f} | {total_ideal_mae_y:^12.6f}")
    print("=" * 95)

    # 保存结果到实验目录
    result_path = os.path.join(experiment_dir, "evaluation_results.txt")
    with open(result_path, 'w', encoding='utf-8') as f:
        f.write(f"评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write(f"{'='*70}\n")
        f.write(f"普通测试用例（含噪声 std=5.0, 模糊 sigma=0.5）\n")
        f.write(f"{'='*70}\n")
        f.write(f"总平均MAE_X: {total_mae_x:.6f} 像素\n")
        f.write(f"总平均MAE_Y: {total_mae_y:.6f} 像素\n\n")
        for key in sorted(results_normal.keys()):
            errs = results_normal[key]
            mae_x = np.mean(np.abs([e[0] for e in errs]))
            mae_y = np.mean(np.abs([e[1] for e in errs]))
            f.write(f"偏移({key[0]:.2f}, {key[1]:.2f}): MAE_X={mae_x:.6f}, MAE_Y={mae_y:.6f}\n")

        f.write(f"\n{'='*70}\n")
        f.write(f"理想测试用例（无噪声、无模糊、无旋转）\n")
        f.write(f"{'='*70}\n")
        f.write(f"总平均MAE_X: {total_ideal_mae_x:.6f} 像素\n")
        f.write(f"总平均MAE_Y: {total_ideal_mae_y:.6f} 像素\n\n")
        for key in sorted(results_ideal.keys()):
            errs = results_ideal[key]
            mae_x = np.mean(np.abs([e[0] for e in errs]))
            mae_y = np.mean(np.abs([e[1] for e in errs]))
            f.write(f"偏移({key[0]:.2f}, {key[1]:.2f}) [Ideal]: MAE_X={mae_x:.6f}, MAE_Y={mae_y:.6f}\n")

    print(f"\n评估结果已保存到: {result_path}")


def visualize(args):
    """
    可视化函数：生成热力图和预测结果的可视化图像。

    用于检查网络是否正确学到了关键点定位。
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[错误] 需要安装matplotlib: pip install matplotlib")
        return

    from engine.degradation import generate_overlay_image_with_degradation

    root_dir = args.output_dir
    vis_dir = os.path.join(root_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 加载模型
    best_path = os.path.join(root_dir, "checkpoints", "best_model.pth")
    if not os.path.exists(best_path):
        print(f"[错误] 未找到最佳模型: {best_path}")
        return

    backbone = hrnet8(pretrained=False)
    model = OverlayHRNet(backbone)
    model.load_state_dict(torch.load(best_path, map_location=device), strict=True)
    model.to(device)
    model.eval()
    model.backbone.__setattr__("Istrain", False)

    # 创建几个典型测试样本
    test_cases = [
        (0.3, 0.0, "X=0.3"),
        (0.0, 0.5, "Y=0.5"),
        (0.7, 0.3, "XY混合"),
    ]

    # 用于提取patch的辅助对象
    patch_helper = OverlayDataset(
        num_samples=1,
        image_size=args.image_size,
        outer_half=args.outer_half,
        inner_half=args.inner_half,
    )

    for case_idx, (sx, sy, desc) in enumerate(test_cases):
        # 使用degradation管线生成测试图像（中等退化）
        vis_config = {
            'image_size': args.image_size,
            'outer_half': args.outer_half,
            'inner_half': args.inner_half,
            'shift_x': sx,
            'shift_y': sy,
            'rotation_deg': 0.0,
            'supersample': args.supersample,
            'enable_base_psf': True,
            'base_psf_sigma': 0.6,
            'enable_layer_contrast': True,
            'bg_gray': 200,
            'outer_contrast': 100,
            'inner_contrast': 40,
            'enable_sensor_noise': True,
            'photon_gain': 1.0,
            'read_noise_std': 5.0,
            'enable_layer_defocus': False,
            'enable_asymmetric_blur': False,
            'enable_vignetting': False,
        }
        image, outer_c, inner_c = generate_overlay_image_with_degradation(vis_config)
        all_corners = outer_c + inner_c
        patches_np, indexX_np, indexY_np, _ = patch_helper._extract_patches(image, all_corners)

        # 转换为tensor并推理
        patches_t = torch.from_numpy(patches_np).unsqueeze(0).to(device)
        indexX_t = torch.from_numpy(indexX_np).unsqueeze(0).to(device)
        indexY_t = torch.from_numpy(indexY_np).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_dx, pred_dy, coords_x, coords_y, _ = model(patches_t, indexX_t, indexY_t)

        pred_dx_val = pred_dx.item()
        pred_dy_val = pred_dy.item()

        # 提取预测的角点坐标
        pred_coords = []
        for k in range(8):
            px = coords_x[0, k, 0].item()
            py = coords_y[0, k, 0].item()
            pred_coords.append((px, py))

        # 绘制可视化
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 左图：完整图像 + 真实角点 + 预测角点
        axes[0].imshow(image, cmap='gray', vmin=0, vmax=255)
        axes[0].set_title(f"{desc}\n真实: dx={sx:.3f}, dy={sy:.3f}\n预测: dx={pred_dx_val:.3f}, dy={pred_dy_val:.3f}")

        # 真实角点（红色×）
        for j, (cx, cy) in enumerate(all_corners):
            marker = 'r+' if j < 4 else 'b+'
            axes[0].plot(cx, cy, marker, markersize=12, markeredgewidth=2)

        # 预测角点（绿色圆）
        for j, (px, py) in enumerate(pred_coords):
            color = 'lime' if j < 4 else 'cyan'
            axes[0].plot(px, py, 'o', color=color, markersize=6, markeredgewidth=1, markeredgecolor='black')

        axes[0].legend(['真实外框', '真实内框', '预测外框', '预测内框'])

        # 右图：各patch可视化
        patch_names = ['O-TL', 'O-TR', 'O-BR', 'O-BL',
                       'I-TL', 'I-TR', 'I-BR', 'I-BL']
        axes[1].set_title("8个Patch概览")
        # 拼成2×4的网格
        grid = np.zeros((64, 128))
        for j in range(8):
            r, c = j // 4, j % 4
            patch_vis = (patches_np[j, 0] * 0.5 + 0.5) * 255
            grid[r*32:(r+1)*32, c*32:(c+1)*32] = patch_vis
        axes[1].imshow(grid, cmap='gray', vmin=0, vmax=255)
        for j in range(8):
            r, c = j // 4, j % 4
            axes[1].text(c*32+16, r*32+16, patch_names[j],
                        ha='center', va='center', color='red', fontsize=8,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        axes[1].axis('off')

        plt.tight_layout()
        save_path = os.path.join(vis_dir, f"case_{case_idx}_{desc}.png")
        plt.savefig(save_path, dpi=120)
        plt.close()
        print(f"  已保存可视化: {save_path}")

    print(f"\n所有可视化已保存到: {vis_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="套刻标记HRNet偏差测量 - 训练与评估",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 运行模式
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'eval', 'visualize'],
                        help='运行模式: train=训练, eval=评估, visualize=可视化')

    # 输出目录
    parser.add_argument('--output_dir', type=str, default='OverlayHRNet_Output',
                        help='输出目录（模型、日志、可视化）')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练总轮数')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批大小（16适合RTX 4060 8GB）')
    parser.add_argument('--lr_init', type=float, default=0.001,
                        help='初始学习率')
    parser.add_argument('--resume', action='store_true', default=True,
                        help='是否从checkpoint恢复训练')

    # 数据集参数
    parser.add_argument('--train_samples', type=int, default=12000,
                        help='训练样本数')
    parser.add_argument('--valid_samples', type=int, default=1000,
                        help='验证样本数')
    parser.add_argument('--image_size', type=int, default=128,
                        help='仿真图像边长')
    parser.add_argument('--outer_half', type=int, default=40,
                        help='外框半边长')
    parser.add_argument('--inner_half', type=int, default=20,
                        help='内框半边长')
    parser.add_argument('--supersample', type=int, default=10,
                        help='超采样倍率（训练用10即可，精度0.1像素；仿真工具用30）')
    parser.add_argument('--max_shift', type=float, default=3.0,
                        help='最大偏移量（像素）')

    args = parser.parse_args()

    print("=" * 70)
    print("  套刻标记(Box-in-Box) HRNet 端到端偏差测量系统")
    print("  V4 — 热力图GT监督 + 温度缩放 + SmoothL1")
    print("  基于 Li et al. (2024) 亚像素关键点定位方法")
    print("=" * 70)
    print(f"  模式: {args.mode}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  图像尺寸: {args.image_size}×{args.image_size}")
    print(f"  外框: {args.outer_half*2}×{args.outer_half*2}")
    print(f"  内框: {args.inner_half*2}×{args.inner_half*2}")
    print(f"  超采样: {args.supersample}×")
    print(f"  最大偏移: ±{args.max_shift} 像素")
    print("=" * 70)

    if args.mode == 'train':
        train(args)
    elif args.mode == 'eval':
        evaluate(args)
    elif args.mode == 'visualize':
        visualize(args)


if __name__ == "__main__":
    main()