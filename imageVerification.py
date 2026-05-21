# ==============================================================================
# verify_simulation.py
# 功能：单独验证仿真图像生成是否正确
#
# 运行方式：python verify_simulation.py
#
# 输出位置：工程目录下的 verify_output/ 文件夹
# 输出内容：
#   1. 完整的仿真图像（标注了角点位置和偏移信息）
#   2. 8个裁剪出的Patch图像
#   3. 控制台打印的详细数值信息
# ==============================================================================

import os
import numpy as np
import cv2

# 导入我们的数据集模块
from OverlayDataset import OverlayDataset


def draw_cross(img, x, y, color, size=8, thickness=1):
    """在图像上画十字标记（比圆点更容易看清亚像素位置）"""
    ix, iy = int(round(x)), int(round(y))
    cv2.line(img, (ix - size, iy), (ix + size, iy), color, thickness)
    cv2.line(img, (ix, iy - size), (ix, iy + size), color, thickness)


def verify():
    """验证仿真图像生成"""

    # ===== 创建输出目录 =====
    output_dir = "verify_output"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("  仿真图像验证")
    print("=" * 60)

    # ===== 定义几组测试用例 =====
    # 每组指定不同的偏移量，方便你肉眼验证
    test_cases = [
        # (shift_x, shift_y, noise_std, blur_sigma, angle, 描述)
        (0.0,  0.0,  0.0, 0.0, 0.0,  "zero_shift_clean"),
        (0.5,  0.0,  0.0, 0.0, 0.0,  "x05_clean"),
        (0.0,  0.5,  0.0, 0.0, 0.0,  "y05_clean"),
        (0.3,  0.7,  0.0, 0.0, 0.0,  "x03_y07_clean"),
        (0.5,  0.5,  8.0, 0.0, 0.0,  "x05_y05_noise"),
        (0.5,  0.5,  8.0, 1.0, 0.0,  "x05_y05_noise_blur"),
        (0.5,  0.5,  5.0, 0.5, 3.0,  "x05_y05_noise_blur_rot3"),
        (1.0,  -1.0, 0.0, 0.0, 0.0,  "x10_yn10_clean"),
    ]

    # 创建数据集实例（仅用于调用生成函数）
    dataset = OverlayDataset(
        num_samples=1,
        image_size=128,
        outer_half=40,
        inner_half=20,
        patch_size=32,
        supersample=10,
    )

    for case_idx, (sx, sy, noise, blur, angle, desc) in enumerate(test_cases):
        print(f"\n--- 测试用例 {case_idx}: {desc} ---")
        print(f"  设定偏移: shift_x={sx:.4f}, shift_y={sy:.4f}")
        print(f"  噪声std={noise:.1f}, 模糊sigma={blur:.1f}, 旋转={angle:.1f}度")

        # ===== 生成仿真图像 =====
        image, outer_corners, inner_corners = dataset._generate_image(
            sx, sy, noise, blur, angle
        )

        # ===== 打印角点坐标 =====
        print(f"  外框角点:")
        corner_names = ["左上", "右上", "右下", "左下"]
        for i, (cx, cy) in enumerate(outer_corners):
            print(f"    {corner_names[i]}: ({cx:.4f}, {cy:.4f})")

        print(f"  内框角点:")
        for i, (cx, cy) in enumerate(inner_corners):
            print(f"    {corner_names[i]}: ({cx:.4f}, {cy:.4f})")

        # ===== 计算并打印中心坐标和偏差 =====
        outer_cx = np.mean([c[0] for c in outer_corners])
        outer_cy = np.mean([c[1] for c in outer_corners])
        inner_cx = np.mean([c[0] for c in inner_corners])
        inner_cy = np.mean([c[1] for c in inner_corners])
        actual_dx = inner_cx - outer_cx
        actual_dy = inner_cy - outer_cy

        print(f"  外框中心: ({outer_cx:.4f}, {outer_cy:.4f})")
        print(f"  内框中心: ({inner_cx:.4f}, {inner_cy:.4f})")
        print(f"  实际偏差: dx={actual_dx:.4f}, dy={actual_dy:.4f}")
        print(f"  设定偏差: dx={sx:.4f}, dy={sy:.4f}")
        print(f"  偏差误差: |Δdx|={abs(actual_dx - sx):.6f}, |Δdy|={abs(actual_dy - sy):.6f}")

        # ===== 绘制标注图像 =====
        # 将灰度图转为彩色图以便标注
        img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # 放大4倍便于观察（128→512）
        scale = 4
        img_big = cv2.resize(img_color, (128 * scale, 128 * scale),
                             interpolation=cv2.INTER_NEAREST)

        # 画外框角点（红色）
        for i, (cx, cy) in enumerate(outer_corners):
            draw_cross(img_big, cx * scale, cy * scale, (0, 0, 255), size=12, thickness=2)
            cv2.putText(img_big, f"O{i}", (int(cx * scale) + 10, int(cy * scale) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # 画内框角点（蓝色）
        for i, (cx, cy) in enumerate(inner_corners):
            draw_cross(img_big, cx * scale, cy * scale, (255, 0, 0), size=12, thickness=2)
            cv2.putText(img_big, f"I{i}", (int(cx * scale) + 10, int(cy * scale) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

        # 画外框中心（红色圆）和内框中心（蓝色圆）
        cv2.circle(img_big, (int(outer_cx * scale), int(outer_cy * scale)),
                   6, (0, 0, 255), 2)
        cv2.circle(img_big, (int(inner_cx * scale), int(inner_cy * scale)),
                   6, (255, 0, 0), 2)

        # 在图上写偏移信息
        info_text = f"dx={sx:.2f} dy={sy:.2f}"
        cv2.putText(img_big, info_text, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 保存标注图像
        save_path = os.path.join(output_dir, f"case{case_idx}_{desc}.png")
        cv2.imwrite(save_path, img_big)
        print(f"  已保存: {save_path}")

        # ===== 裁剪并保存Patch =====
        all_corners = outer_corners + inner_corners
        patches, indexX, indexY = dataset._extract_patches(image, all_corners)

        patch_names = ["Outer_TL", "Outer_TR", "Outer_BR", "Outer_BL",
                       "Inner_TL", "Inner_TR", "Inner_BR", "Inner_BL"]

        # 将8个patch拼成一张大图保存
        patch_grid = np.zeros((2 * 32 * scale, 4 * 32 * scale), dtype=np.uint8)
        for j in range(8):
            row, col = j // 4, j % 4
            # 反归一化：从[-1,1]恢复到[0,255]
            patch_vis = ((patches[j, 0] * 0.5 + 0.5) * 255).astype(np.uint8)
            # 放大显示
            patch_big = cv2.resize(patch_vis, (32 * scale, 32 * scale),
                                   interpolation=cv2.INTER_NEAREST)
            r0, r1 = row * 32 * scale, (row + 1) * 32 * scale
            c0, c1 = col * 32 * scale, (col + 1) * 32 * scale
            patch_grid[r0:r1, c0:c1] = patch_big

        # 在patch网格上标注名称
        patch_grid_color = cv2.cvtColor(patch_grid, cv2.COLOR_GRAY2BGR)
        for j in range(8):
            row, col = j // 4, j % 4
            cx_text = col * 32 * scale + 5
            cy_text = row * 32 * scale + 20
            cv2.putText(patch_grid_color, patch_names[j], (cx_text, cy_text),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        patches_path = os.path.join(output_dir, f"case{case_idx}_patches.png")
        cv2.imwrite(patches_path, patch_grid_color)
        print(f"  Patch图: {patches_path}")

        # 打印indexX和indexY的首个patch信息（验证坐标索引是否正确）
        print(f"  Patch[0](外框左上) indexX范围: [{indexX[0,0]:.0f}, {indexX[-1,0]:.0f}]")
        print(f"  Patch[0](外框左上) indexY范围: [{indexY[0,0]:.0f}, {indexY[0,-1]:.0f}]")

    # ===== 原始尺寸图像（不放大，用于确认实际像素效果） =====
    print(f"\n--- 额外：保存原始尺寸图像 ---")
    for sx, sy, label in [(0.0, 0.0, "zero"), (0.5, 0.0, "x05"), (0.0, 0.5, "y05")]:
        img_raw, _, _ = dataset._generate_image(sx, sy, 0.0, 0.0, 0.0)
        raw_path = os.path.join(output_dir, f"raw_{label}.png")
        cv2.imwrite(raw_path, img_raw)
        print(f"  {raw_path}  (shift_x={sx}, shift_y={sy})")

    print(f"\n{'='*60}")
    print(f"  验证完成！所有图像保存在: {output_dir}/")
    print(f"  请打开该文件夹查看图像是否符合预期。")
    print(f"{'='*60}")
    print(f"\n验证要点：")
    print(f"  1. case0 (零偏移): 内外框应严格同心")
    print(f"  2. case1 (X偏移0.5): 内框应向右偏移约半个像素")
    print(f"  3. case2 (Y偏移0.5): 内框应向下偏移约半个像素")
    print(f"  4. 所有case: 控制台中'偏差误差'应接近0（<0.01）")
    print(f"  5. Patch图: 每个patch应包含一个清晰的L形角点区域")


if __name__ == "__main__":
    verify()