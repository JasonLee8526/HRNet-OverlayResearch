# ==============================================================================
# engine/degradation.py
# 功能：套刻标记仿真图像的物理退化函数库
#
# 说明：
#   本模块实现了5种物理退化因素，每种均支持全局均匀和空间非均匀两种模式。
#   设计为纯函数式接口（无状态），可被GUI工具和训练代码(OverlayDataset.py)
#   直接import复用。
#
#   退化施加顺序（模拟真实物理过程）：
#     1. 层间对比度差异（绘制阶段）
#     2. 层间差异化离焦（超采样空间内）
#     3. 下采样
#     4. 非对称光学模糊（最终图像上）
#     5. 照明不均匀（乘以渐晕场）
#     6. CCD传感器噪声（泊松+高斯）
#
# 使用方式：
#   from engine.degradation import apply_asymmetric_blur, apply_layer_defocus, ...
#   或者直接调用 apply_degradation_pipeline(config) 一次性施加所有退化
# ==============================================================================

import numpy as np
import cv2


# ============================================================================
#  1. 非对称光学模糊 (Asymmetric Optical Blur)
# ============================================================================

def _make_elliptical_kernel(sigma_x, sigma_y, theta_deg):
    """
    生成椭圆高斯卷积核。

    参数：
        sigma_x:    水平方向模糊强度
        sigma_y:    垂直方向模糊强度
        theta_deg:  椭圆旋转角度（度）

    返回：
        kernel: 二维numpy数组，归一化的椭圆高斯核
    """
    # 核大小取两个sigma中较大的，确保覆盖足够范围
    max_sigma = max(sigma_x, sigma_y)
    ksize = int(np.ceil(max_sigma * 6)) | 1  # 保证为奇数
    ksize = max(3, ksize)
    half = ksize // 2

    # 生成坐标网格
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)

    # 旋转坐标
    theta = np.deg2rad(theta_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x_rot = cos_t * x + sin_t * y
    y_rot = -sin_t * x + cos_t * y

    # 椭圆高斯
    # 避免除零：sigma为0时设一个极小值
    sx = max(sigma_x, 1e-6)
    sy = max(sigma_y, 1e-6)
    kernel = np.exp(-0.5 * (x_rot ** 2 / sx ** 2 + y_rot ** 2 / sy ** 2))

    # 归一化
    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel /= kernel_sum
    return kernel


def apply_asymmetric_blur(image, sigma_x, sigma_y, theta_deg=0.0,
                          spatial_variation=False, gradient_direction='X',
                          gradient_strength=0.0):
    """
    施加非对称光学模糊。

    参数：
        image:              输入图像 [H, W]，float64
        sigma_x, sigma_y:   基准模糊强度
        theta_deg:          椭圆核旋转角度
        spatial_variation:  是否启用空间非均匀模式
        gradient_direction: 非均匀变化方向 ('X', 'Y', 'Radial')
        gradient_strength:  变化强度，sigma在空间上的变化范围为 [sigma-strength, sigma+strength]

    返回：
        模糊后的图像 [H, W]，float64
    """
    # 如果两个sigma都太小，不需要模糊
    if sigma_x < 0.1 and sigma_y < 0.1:
        return image.copy()

    if not spatial_variation:
        # 全局均匀模式：整张图用同一个椭圆核
        kernel = _make_elliptical_kernel(sigma_x, sigma_y, theta_deg)
        return cv2.filter2D(image, -1, kernel)
    else:
        # 空间非均匀模式：将图像分块，每块用不同参数的核
        # 为了效率，分为4×4=16个区域，每个区域用插值得到的参数
        h, w = image.shape[:2]
        result = np.zeros_like(image)
        n_blocks = 4  # 每个方向分4块

        for bi in range(n_blocks):
            for bj in range(n_blocks):
                # 计算当前块的中心位置（归一化到[0,1]）
                cy = (bi + 0.5) / n_blocks
                cx = (bj + 0.5) / n_blocks

                # 根据方向计算空间变化因子 t ∈ [-1, 1]
                if gradient_direction == 'X':
                    t = (cx - 0.5) * 2.0  # 从左(-1)到右(+1)
                elif gradient_direction == 'Y':
                    t = (cy - 0.5) * 2.0
                else:  # Radial
                    r = np.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2) / 0.707
                    t = r  # 从中心(0)到边缘(1)

                # 根据因子调整sigma
                local_sx = max(0.1, sigma_x + gradient_strength * t)
                local_sy = max(0.1, sigma_y + gradient_strength * t)

                # 生成局部核
                kernel = _make_elliptical_kernel(local_sx, local_sy, theta_deg)

                # 计算块的像素范围
                y0 = int(bi * h / n_blocks)
                y1 = int((bi + 1) * h / n_blocks)
                x0 = int(bj * w / n_blocks)
                x1 = int((bj + 1) * w / n_blocks)

                # 扩展取patch（避免边界伪影），半径取核大小
                pad = kernel.shape[0] // 2
                py0 = max(0, y0 - pad)
                py1 = min(h, y1 + pad)
                px0 = max(0, x0 - pad)
                px1 = min(w, x1 + pad)

                patch = image[py0:py1, px0:px1]
                blurred_patch = cv2.filter2D(patch, -1, kernel)

                # 取出对应块区域
                ry0 = y0 - py0
                ry1 = ry0 + (y1 - y0)
                rx0 = x0 - px0
                rx1 = rx0 + (x1 - x0)
                result[y0:y1, x0:x1] = blurred_patch[ry0:ry1, rx0:rx1]

        return result


# ============================================================================
#  2. 层间差异化离焦 (Layer-Dependent Defocus)
# ============================================================================

def apply_layer_defocus(hr_image, outer_mask, inner_mask,
                        outer_defocus_sigma, inner_defocus_sigma,
                        spatial_variation=False, gradient_strength=0.0):
    """
    在超采样空间内对外框和内框分别施加不同的高斯模糊，模拟层间离焦。

    参数：
        hr_image:             超采样图像 [H_hr, W_hr]，float64
        outer_mask:           外框区域掩码 [H_hr, W_hr]，bool
        inner_mask:           内框区域掩码 [H_hr, W_hr]，bool
        outer_defocus_sigma:  外框离焦模糊sigma（超采样空间内的值）
        inner_defocus_sigma:  内框离焦模糊sigma
        spatial_variation:    是否启用层内空间变化
        gradient_strength:    空间变化强度

    返回：
        离焦处理后的超采样图像 [H_hr, W_hr]，float64
    """
    result = hr_image.copy()

    def _blur_region(img, mask, base_sigma, spatial_var, grad_str):
        """对指定区域施加模糊"""
        if base_sigma < 0.1:
            return img

        if not spatial_var:
            # 全局模式：整张图模糊后只取mask区域
            ksize = int(base_sigma * 6) | 1
            ksize = max(3, ksize)
            blurred = cv2.GaussianBlur(img, (ksize, ksize), base_sigma)
            # 只替换mask区域
            out = img.copy()
            out[mask] = blurred[mask]
            return out
        else:
            # 非均匀模式：sigma沿Y方向线性变化（模拟晶圆表面弯曲）
            h, w = img.shape[:2]
            out = img.copy()
            n_strips = 8  # 分8个水平条带

            for si in range(n_strips):
                y0 = int(si * h / n_strips)
                y1 = int((si + 1) * h / n_strips)
                t = (si / (n_strips - 1)) - 0.5  # [-0.5, 0.5]
                local_sigma = max(0.1, base_sigma + grad_str * t * 2)

                ksize = int(local_sigma * 6) | 1
                ksize = max(3, ksize)

                strip = img[y0:y1, :]
                blurred_strip = cv2.GaussianBlur(strip, (ksize, ksize), local_sigma)

                strip_mask = mask[y0:y1, :]
                out[y0:y1, :][strip_mask] = blurred_strip[strip_mask]

            return out

    # 先处理外框区域
    result = _blur_region(result, outer_mask, outer_defocus_sigma,
                          spatial_variation, gradient_strength)
    # 再处理内框区域（内框在外框之上，后处理覆盖前面的）
    result = _blur_region(result, inner_mask, inner_defocus_sigma,
                          spatial_variation, gradient_strength)

    return result


# ============================================================================
#  3. 层间对比度差异 (Layer Contrast Difference)
# ============================================================================

def apply_layer_contrast(hr_image, outer_mask, inner_mask,
                         bg_gray, outer_contrast, inner_contrast):
    """
    为内外框设置不同的灰度对比度。

    在绘制阶段调用，替代原始代码中统一的灰度设置。

    参数：
        hr_image:        超采样图像 [H_hr, W_hr]，float64（已填充背景灰度）
        outer_mask:      外框区域掩码（不含内框区域）
        inner_mask:      内框区域掩码
        bg_gray:         背景灰度值
        outer_contrast:  外框与背景的灰度差（外框灰度 = bg_gray - outer_contrast）
        inner_contrast:  内框与外框的灰度差（内框灰度 = 外框灰度 + inner_contrast）

    返回：
        设置对比度后的图像
    """
    result = hr_image.copy()

    outer_gray = max(0, min(255, bg_gray - outer_contrast))
    inner_gray = max(0, min(255, outer_gray + inner_contrast))

    result[outer_mask] = outer_gray
    result[inner_mask] = inner_gray

    return result


# ============================================================================
#  4. CCD传感器噪声模型 (Sensor Noise Model)
# ============================================================================

def apply_sensor_noise(image, photon_gain=1.0, read_noise_std=5.0):
    """
    施加物理真实的CCD传感器噪声：泊松噪声 + 高斯读出噪声。

    泊松噪声特点：亮区域噪声大、暗区域噪声小（与真实光子统计一致）。

    参数：
        image:          输入图像 [H, W]，float64，值域 [0, 255]
        photon_gain:    光子增益，越小泊松噪声越大
        read_noise_std: 读出噪声标准差

    返回：
        加噪后的图像 [H, W]，float64，值域 [0, 255]
    """
    result = image.copy()

    # 泊松噪声：将灰度值映射为光子数，施加泊松分布，再映射回灰度
    if photon_gain > 0.01:
        # 确保非负
        img_positive = np.maximum(result, 0)
        # 转换为光子数
        photon_count = img_positive * photon_gain
        # 泊松采样（每个像素独立）
        noisy_photons = np.random.poisson(photon_count.astype(np.float64))
        # 转换回灰度
        result = noisy_photons / photon_gain

    # 高斯读出噪声
    if read_noise_std > 0.01:
        gaussian_noise = np.random.normal(0, read_noise_std, result.shape)
        result = result + gaussian_noise

    return np.clip(result, 0, 255)


# ============================================================================
#  5. 照明不均匀 (Illumination Non-uniformity / Vignetting)
# ============================================================================

def apply_vignetting(image, strength=0.15, center_x=0.0, center_y=0.0):
    """
    施加照明不均匀（渐晕效应）。

    参数：
        image:     输入图像 [H, W]，float64
        strength:  渐晕强度，0表示无渐晕，0.5表示边缘衰减50%
        center_x:  渐晕中心X偏移（归一化，-0.5~0.5）
        center_y:  渐晕中心Y偏移（归一化，-0.5~0.5）

    返回：
        加渐晕后的图像 [H, W]，float64
    """
    if strength < 0.001:
        return image.copy()

    h, w = image.shape[:2]

    # 生成坐标网格（归一化到[-0.5, 0.5]）
    y_coords = np.linspace(-0.5, 0.5, h)
    x_coords = np.linspace(-0.5, 0.5, w)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')

    # 计算到渐晕中心的距离
    dx = xx - center_x
    dy = yy - center_y
    r_sq = dx ** 2 + dy ** 2

    # 最大可能距离的平方（用于归一化）
    r_max_sq = 0.5  # 约为对角线距离的一半的平方

    # 渐晕衰减场：中心为1，边缘衰减
    # 使用余弦衰减，比线性衰减更自然
    vignette_field = 1.0 - strength * (r_sq / r_max_sq)
    vignette_field = np.clip(vignette_field, 0, 1)

    return image * vignette_field


# ============================================================================
#  6. 完整退化管线 (Degradation Pipeline)
# ============================================================================

def generate_overlay_image_with_degradation(config):
    """
    完整的图像生成+退化管线。

    按照真实物理过程的顺序施加退化：
      1. 超采样空间绘制 → 2. 层间对比度 → 3. 层间离焦 →
      4. 旋转 → 5. 下采样 → 6. 非对称光学模糊 →
      7. 照明不均匀 → 8. CCD噪声

    参数：
        config: 字典，包含所有生成和退化参数，字段如下：
            # 几何参数
            image_size:    图像边长(px)
            outer_half:    外框半边长(px)
            inner_half:    内框半边长(px)
            shift_x:       X方向亚像素偏移
            shift_y:       Y方向亚像素偏移
            rotation_deg:  旋转角度(度)
            supersample:   超采样倍率

            # 层间对比度
            enable_layer_contrast:  是否启用
            bg_gray:               背景灰度
            outer_contrast:        外框对比度
            inner_contrast:        内框对比度

            # 层间离焦
            enable_layer_defocus:         是否启用
            outer_defocus_sigma:          外框离焦sigma
            inner_defocus_sigma:          内框离焦sigma
            defocus_spatial_variation:    空间非均匀
            defocus_gradient_strength:    变化强度

            # 非对称光学模糊
            enable_asymmetric_blur:       是否启用
            blur_sigma_x:                 水平sigma
            blur_sigma_y:                 垂直sigma
            blur_theta:                   旋转角度
            blur_spatial_variation:       空间非均匀
            blur_gradient_direction:      变化方向
            blur_gradient_strength:       变化强度

            # 照明不均匀
            enable_vignetting:            是否启用
            vignette_strength:            强度
            vignette_center_x:            中心X偏移
            vignette_center_y:            中心Y偏移

            # CCD噪声
            enable_sensor_noise:          是否启用
            photon_gain:                  光子增益
            read_noise_std:               读出噪声标准差

    返回：
        image:         最终图像 [image_size, image_size]，uint8
        outer_corners: 外框4个角点坐标 [(x,y), ...]，左上、右上、右下、左下
        inner_corners: 内框4个角点坐标
        config:        完整参数字典（含默认值填充）
    """
    # ===== 提取参数（带默认值） =====
    sz = config.get('image_size', 128)
    oh = config.get('outer_half', 40)
    ih = config.get('inner_half', 20)
    shift_x = config.get('shift_x', 0.0)
    shift_y = config.get('shift_y', 0.0)
    angle = config.get('rotation_deg', 0.0)
    S = config.get('supersample', 10)
    hr_size = sz * S

    # ===== Step 1: 超采样空间绘制（JasonLee C++风格的整数rectangle填充） =====
    # 关键说明：
    #   本实现完全对齐JasonLee的C++ ImageSimulator.cpp：
    #     - 矩形边界用int(round(...))取整到超采样像素网格上
    #     - 亚像素精度由"超采样倍率S"保证：1/S 像素的偏移粒度
    #     - 默认S=30时，偏移精度为0.033像素
    #   绝对不使用任何形式的边缘alpha混合或抗锯齿填充。
    #   这样能保证从绘制到下采样的整个流程中，只有INTER_AREA一次产生
    #   边缘过渡像素，最终图像边缘锐利、不会出现"双层边界重影"。
    bg_gray = config.get('bg_gray', 200)
    hr_img = np.full((hr_size, hr_size), float(bg_gray), dtype=np.float64)

    center = hr_size / 2.0
    oh_hr = oh * S
    ih_hr = ih * S

    # ----- 外框边界（整数对齐到超采样网格） -----
    # 外框中心固定在图像中心（前层）
    outer_left   = int(round(center - oh_hr))
    outer_right  = int(round(center + oh_hr))
    outer_top    = int(round(center - oh_hr))
    outer_bottom = int(round(center + oh_hr))

    # ----- 内框边界（含亚像素偏移，整数对齐到超采样网格） -----
    # 偏移量乘以S得到超采样空间内的整数偏移，精度为1/S像素
    inner_cx_hr = center + shift_x * S
    inner_cy_hr = center + shift_y * S
    inner_left   = int(round(inner_cx_hr - ih_hr))
    inner_right  = int(round(inner_cx_hr + ih_hr))
    inner_top    = int(round(inner_cy_hr - ih_hr))
    inner_bottom = int(round(inner_cy_hr + ih_hr))

    # ----- 生成布尔掩码（供后续离焦步骤使用） -----
    outer_mask = np.zeros((hr_size, hr_size), dtype=bool)
    outer_mask[outer_top:outer_bottom, outer_left:outer_right] = True
    inner_mask = np.zeros((hr_size, hr_size), dtype=bool)
    inner_mask[inner_top:inner_bottom, inner_left:inner_right] = True
    # 外框去除内框重叠部分（外框实际为环形区域）
    outer_only_mask = outer_mask & (~inner_mask)

    # ===== Step 2: 层间对比度差异（决定内外框灰度值） =====
    if config.get('enable_layer_contrast', True):
        outer_contrast = config.get('outer_contrast', 100)
        inner_contrast = config.get('inner_contrast', 40)
        outer_gray = max(0, min(255, bg_gray - outer_contrast))
        inner_gray = max(0, min(255, outer_gray + inner_contrast))
    else:
        contrast = 90
        outer_gray = max(0, bg_gray - contrast)
        inner_gray = bg_gray  # 内框透出背景

    # ----- 整数填充矩形（等价于JasonLee的 rectangle(..., -1) 实心填充） -----
    # 先画外框（矩形整个覆盖外框区域），再画内框覆盖中心
    hr_img[outer_top:outer_bottom, outer_left:outer_right] = float(outer_gray)
    hr_img[inner_top:inner_bottom, inner_left:inner_right] = float(inner_gray)

    # ===== Step 3: 层间差异化离焦 =====
    if config.get('enable_layer_defocus', False):
        outer_def_sigma = config.get('outer_defocus_sigma', 0.3) * S
        inner_def_sigma = config.get('inner_defocus_sigma', 1.5) * S
        def_spatial = config.get('defocus_spatial_variation', False)
        def_grad = config.get('defocus_gradient_strength', 0.0) * S
        hr_img = apply_layer_defocus(hr_img, outer_only_mask, inner_mask,
                                     outer_def_sigma, inner_def_sigma,
                                     def_spatial, def_grad)

    # ===== Step 4: 旋转处理（INTER_NEAREST + 单次变换） =====
    # 关键说明：
    #   严格遵循JasonLee的C++实现——在超高分辨率下用最近邻插值旋转。
    #   之所以用INTER_NEAREST而不是INTER_LINEAR/INTER_CUBIC，是因为：
    #     - 最近邻不会产生任何边缘平滑，保持了整数填充矩形的硬边缘
    #     - 在高倍超采样下(默认S=30)，最近邻的锯齿精度为1/30像素，
    #       经过INTER_AREA下采样后锯齿被完全平滑掉
    #     - 任何带插值的旋转都会引入额外的边缘过渡像素，最终叠加到
    #       下采样过渡上，产生"双层边缘重影"
    if abs(angle) > 0.01:
        rot_mat = cv2.getRotationMatrix2D((center, center), angle, 1.0)
        hr_img = cv2.warpAffine(hr_img, rot_mat, (hr_size, hr_size),
                                borderValue=float(bg_gray),
                                flags=cv2.INTER_NEAREST)

    # ===== Step 5: 下采样到目标分辨率 =====
    img = cv2.resize(hr_img, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float64)

    # ===== Step 5.5: 基础光学PSF（物理正确的最小模糊） =====
    # 即使在"理想"条件下，真实光学系统也存在非零的点扩散函数。
    # 这一步同时起到两个作用：
    #   (1) 物理现实：模拟衍射极限、CCD积分、采样前置滤波等固有模糊
    #   (2) 消除INTER_AREA对斜边的离散阶梯伪影，避免视觉上的"重影"
    # 默认sigma=0.6已足够小，不会破坏亚像素定位精度。
    if config.get('enable_base_psf', True):
        psf_sigma = config.get('base_psf_sigma', 0.6)
        if psf_sigma > 0.01:
            # 核大小：约6σ宽，保证奇数
            ksize = max(3, int(psf_sigma * 6) | 1)
            img = cv2.GaussianBlur(img, (ksize, ksize), psf_sigma)

    # ===== Step 6: 非对称光学模糊 =====
    if config.get('enable_asymmetric_blur', False):
        blur_sx = config.get('blur_sigma_x', 0.8)
        blur_sy = config.get('blur_sigma_y', 1.5)
        blur_theta = config.get('blur_theta', 0.0)
        blur_spatial = config.get('blur_spatial_variation', False)
        blur_grad_dir = config.get('blur_gradient_direction', 'X')
        blur_grad_str = config.get('blur_gradient_strength', 0.5)
        img = apply_asymmetric_blur(img, blur_sx, blur_sy, blur_theta,
                                    blur_spatial, blur_grad_dir, blur_grad_str)

    # ===== Step 7: 照明不均匀 =====
    if config.get('enable_vignetting', False):
        vig_str = config.get('vignette_strength', 0.15)
        vig_cx = config.get('vignette_center_x', 0.0)
        vig_cy = config.get('vignette_center_y', 0.0)
        img = apply_vignetting(img, vig_str, vig_cx, vig_cy)

    # ===== Step 8: CCD传感器噪声 =====
    if config.get('enable_sensor_noise', False):
        gain = config.get('photon_gain', 1.0)
        read_std = config.get('read_noise_std', 5.0)
        img = apply_sensor_noise(img, gain, read_std)

    # ===== 转换为uint8 =====
    img = np.clip(img, 0, 255).astype(np.uint8)

    # ===== 计算角点的精确像素坐标 =====
    cx_outer = sz / 2.0
    cy_outer = sz / 2.0
    oh_f = float(oh)
    cx_inner = sz / 2.0 + shift_x
    cy_inner = sz / 2.0 + shift_y
    ih_f = float(ih)

    def _rotate_point(px, py, cx, cy, angle_deg):
        rad = np.deg2rad(angle_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        dx, dy = px - cx, py - cy
        return cos_a * dx - sin_a * dy + cx, sin_a * dx + cos_a * dy + cy

    img_cx, img_cy = sz / 2.0, sz / 2.0

    # 外框角点：左上、右上、右下、左下
    outer_corners_raw = [
        (cx_outer - oh_f, cy_outer - oh_f),
        (cx_outer + oh_f, cy_outer - oh_f),
        (cx_outer + oh_f, cy_outer + oh_f),
        (cx_outer - oh_f, cy_outer + oh_f),
    ]
    # 内框角点
    inner_corners_raw = [
        (cx_inner - ih_f, cy_inner - ih_f),
        (cx_inner + ih_f, cy_inner - ih_f),
        (cx_inner + ih_f, cy_inner + ih_f),
        (cx_inner - ih_f, cy_inner + ih_f),
    ]

    if abs(angle) > 0.01:
        outer_corners = [_rotate_point(p[0], p[1], img_cx, img_cy, angle)
                         for p in outer_corners_raw]
        inner_corners = [_rotate_point(p[0], p[1], img_cx, img_cy, angle)
                         for p in inner_corners_raw]
    else:
        outer_corners = outer_corners_raw
        inner_corners = inner_corners_raw

    return img, outer_corners, inner_corners


def get_default_config():
    """返回包含所有参数默认值的配置字典"""
    return {
        # ----- 基础光学PSF（点扩散函数） -----
        # 物理背景：任何真实光学系统都有非零的点扩散函数(PSF)，
        # 即使在"理想"条件下也无法产生完全锐利的阶跃边缘。
        # 在仿真中加一个sigma≈0.6的小高斯模糊，作用有二：
        #   1) 符合物理现实：真实显微镜采集的图像本就有sigma在0.5~1.0
        #      之间的内建模糊（由衍射极限、CCD积分效应等决定）
        #   2) 消除INTER_AREA下采样在斜边上产生的离散阶梯伪影，
        #      使旋转图像看起来"干净连续"而不是"阶梯抖动"
        # 用户可以通过将sigma设为0禁用此效应（用于绝对理想的测试场景）
        'enable_base_psf': True,
        'base_psf_sigma': 0.6,

        # 几何参数
        'image_size': 128,
        'outer_half': 40,
        'inner_half': 20,
        'shift_x': 0.0,
        'shift_y': 0.0,
        'rotation_deg': 0.0,
        # 超采样倍率：30倍意味着亚像素精度为1/30≈0.033像素
        # 对齐JasonLee C++代码的SCALE=50做法（略低以控制内存消耗）
        # 用户可通过几何参数Tab的滑块调整范围
        'supersample': 30,

        # 层间对比度
        'enable_layer_contrast': True,
        'bg_gray': 200,
        'outer_contrast': 100,
        'inner_contrast': 40,

        # 层间离焦
        'enable_layer_defocus': False,
        'outer_defocus_sigma': 0.3,
        'inner_defocus_sigma': 1.5,
        'defocus_spatial_variation': False,
        'defocus_gradient_strength': 0.0,

        # 非对称光学模糊
        'enable_asymmetric_blur': False,
        'blur_sigma_x': 0.8,
        'blur_sigma_y': 1.5,
        'blur_theta': 0.0,
        'blur_spatial_variation': False,
        'blur_gradient_direction': 'X',
        'blur_gradient_strength': 0.5,

        # 照明不均匀
        'enable_vignetting': False,
        'vignette_strength': 0.15,
        'vignette_center_x': 0.0,
        'vignette_center_y': 0.0,

        # CCD噪声
        'enable_sensor_noise': False,
        'photon_gain': 1.0,
        'read_noise_std': 5.0,
    }
