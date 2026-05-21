# ==============================================================================
# engine/xie_sigmoid_method.py
# 功能：谢子苗论文 "亚像素级晶圆套刻误差测量算法研究" 中算法的完整实现
#
# 算法流程（粗精结合）：
#   1. 图像预处理：灰度转换、中值滤波降噪、直方图均衡化增强
#   2. 像素级粗定位：
#      a) Sobel梯度计算
#      b) RMS梯度曲线计算（X方向按列RMS、Y方向按行RMS）
#      c) 模板匹配（Spearman相关系数）定位起始位置
#      d) 从起始位置找4个极大值→像素级边缘位置
#   3. 亚像素级精确定位：
#      a) 在每条边缘附近截取灰度曲线
#      b) Sigmoid模型 S(x) = a / (1 + exp(-b*(x-c))) + d 拟合
#      c) 参数c即为亚像素边缘位置
#   4. 套刻误差计算：
#      Δx = ((e2-e1) + (e4-e3)) / 2   （论文公式2.1）
#      Δy = ((f2-f1) + (f4-f3)) / 2
#
# 参考论文图3.2的边缘定义：
#   X方向（竖直边缘）：e1, e2, e3, e4 从左到右
#     e1 = 外框左边缘, e2 = 内框左边缘, e3 = 内框右边缘, e4 = 外框右边缘
#   Y方向（水平边缘）：f1, f2, f3, f4 从上到下
#     f1 = 外框上边缘, f2 = 内框上边缘, f3 = 内框下边缘, f4 = 外框下边缘
#
# 依赖：numpy, scipy, cv2
# ==============================================================================

import numpy as np
import cv2

try:
    from scipy.optimize import curve_fit
    from scipy.stats import spearmanr
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False


def _check_scipy():
    """检查scipy是否可用，不可用时抛出明确错误"""
    if not _SCIPY_AVAILABLE:
        raise ImportError(
            "谢子苗方法需要scipy库，请安装: pip install scipy"
        )


# ============================================================================
#  Step 1: 图像预处理
# ============================================================================

def preprocess_image(image, use_equalize_hist=False):
    """
    图像预处理流程：灰度转换 → 中值滤波 → 归一化（或直方图均衡化）。

    参数：
        image:             numpy数组，灰度图[H,W] uint8 或 RGB图[H,W,3] uint8
        use_equalize_hist: 是否使用直方图均衡化（默认False）。
                           False时使用min-max归一化到0-255，保留亚像素灰度信息。
                           True时使用cv2.equalizeHist，适合灰度级丰富的真实图像。

    返回：
        processed: 预处理后的灰度图 [H,W] uint8
    """
    # 灰度转换（如果是彩色图）
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 中值滤波降噪（论文选择中值滤波，窗口3×3）
    denoised = cv2.medianBlur(gray, 3)

    if use_equalize_hist:
        # 直方图均衡化（论文原始方案，适合灰度分布丰富的真实采集图像）
        processed = cv2.equalizeHist(denoised)
    else:
        # min-max归一化到0-255（保留亚像素过渡灰度信息）
        img_f = denoised.astype(np.float64)
        v_min, v_max = img_f.min(), img_f.max()
        if v_max - v_min > 1e-6:
            processed = ((img_f - v_min) / (v_max - v_min) * 255.0)
        else:
            processed = img_f
        processed = np.clip(processed, 0, 255).astype(np.uint8)

    return processed


# ============================================================================
#  Step 2a: Sobel梯度计算
# ============================================================================

def compute_sobel_gradients(image):
    """
    用Sobel算子计算X和Y方向的梯度图。

    参数：
        image: 灰度图 [H,W] uint8

    返回：
        grad_x: X方向梯度（绝对值） [H,W] float64
        grad_y: Y方向梯度（绝对值） [H,W] float64
    """
    img_f = image.astype(np.float64)
    # Sobel X方向：检测竖直边缘
    grad_x = np.abs(cv2.Sobel(img_f, cv2.CV_64F, 1, 0, ksize=3))
    # Sobel Y方向：检测水平边缘
    grad_y = np.abs(cv2.Sobel(img_f, cv2.CV_64F, 0, 1, ksize=3))
    return grad_x, grad_y


# ============================================================================
#  Step 2b: RMS梯度曲线计算
# ============================================================================

def compute_rms_gradient(grad_x, grad_y):
    """
    计算X方向和Y方向的RMS梯度曲线。

    论文公式3.21：
      X方向：对梯度图的每一列，计算该列所有行的RMS值，得到长度为n的曲线
      Y方向：对梯度图的每一行，计算该行所有列的RMS值，得到长度为m的曲线

    参数：
        grad_x: X方向梯度图 [m, n]
        grad_y: Y方向梯度图 [m, n]

    返回：
        rms_x: X方向RMS曲线，长度为n（列数）
        rms_y: Y方向RMS曲线，长度为m（行数）
    """
    m, n = grad_x.shape

    # X方向：对每列求RMS → G_n = sqrt(sum(G_in^2) / m)
    rms_x = np.sqrt(np.mean(grad_x ** 2, axis=0))

    # Y方向：对每行求RMS → G_m = sqrt(sum(G_im^2) / n)
    rms_y = np.sqrt(np.mean(grad_y ** 2, axis=1))

    return rms_x, rms_y


# ============================================================================
#  Step 2c: 模板生成
# ============================================================================

def generate_template_image(image_size, outer_half, inner_half):
    """
    生成标准片图像（偏移量为0、无退化、无旋转）。

    用于模板匹配时提取RMS梯度模板。

    参数：
        image_size: 图像尺寸
        outer_half: 外框半边长（像素）
        inner_half: 内框半边长（像素）

    返回：
        template_img: 标准片灰度图 [image_size, image_size] uint8
    """
    from engine.degradation import generate_overlay_image_with_degradation

    config = {
        'image_size': image_size,
        'outer_half': outer_half,
        'inner_half': inner_half,
        'shift_x': 0.0,
        'shift_y': 0.0,
        'rotation_deg': 0.0,
        'supersample': 30,
        'enable_base_psf': False,
        'base_psf_sigma': 0.0,
        'enable_layer_contrast': True,
        'bg_gray': 200,
        'outer_contrast': 100,
        'inner_contrast': 40,
        'enable_layer_defocus': False,
        'enable_asymmetric_blur': False,
        'enable_vignetting': False,
        'enable_sensor_noise': False,
    }

    img, _, _ = generate_overlay_image_with_degradation(config)
    return img


def extract_rms_template(rms_curve, num_edges=4, margin=15):
    """
    从标准片的RMS梯度曲线中提取模板。

    论文算法2：找到曲线的第1和第4个极大值位置，
    从第1个极大值左数margin个像素到第4个极大值右数margin个像素。

    参数：
        rms_curve: 一维RMS梯度曲线
        num_edges: 需要找的极大值数量（默认4）
        margin:    模板向外扩展的像素数（默认15）

    返回：
        template: 截取的模板曲线
        start_offset: 模板起始位置在原曲线中的索引
    """
    peaks = _find_top_peaks(rms_curve, num_peaks=num_edges)

    if len(peaks) < num_edges:
        # 边缘太少，回退到使用整条曲线
        return rms_curve.copy(), 0

    peaks_sorted = sorted(peaks)
    p1 = peaks_sorted[0]
    p4 = peaks_sorted[-1]

    start = max(0, p1 - margin)
    end = min(len(rms_curve), p4 + margin + 1)

    template = rms_curve[start:end].copy()
    return template, start


def _find_top_peaks(curve, num_peaks=4, min_distance=5):
    """
    找到曲线中最显著的num_peaks个极大值位置。

    使用简单的局部极大值检测 + 按幅值排序选前N个。
    注意：此函数为通用辅助函数，仅在模板提取等不需要结构约束的场景使用。
    边缘定位应使用 find_edges_by_structure()。

    参数：
        curve:       一维曲线
        num_peaks:   需要返回的极大值个数
        min_distance: 相邻极大值的最小间距

    返回：
        peaks: 极大值位置的列表（已按位置排序）
    """
    n = len(curve)
    if n < 3:
        return []

    # 找所有局部极大值
    candidates = []
    for i in range(1, n - 1):
        if curve[i] > curve[i - 1] and curve[i] > curve[i + 1]:
            candidates.append((curve[i], i))

    # 按幅值降序排序
    candidates.sort(key=lambda x: x[0], reverse=True)

    # 选取时保证相邻极大值间距足够
    selected = []
    for val, idx in candidates:
        if all(abs(idx - s) >= min_distance for s in selected):
            selected.append(idx)
        if len(selected) >= num_peaks:
            break

    return sorted(selected)


def find_edges_by_structure(rms_curve, image_size, outer_half, inner_half,
                            search_radius=8):
    """
    利用几何结构约束在RMS梯度曲线中定位4条边缘。

    已知套刻标记的几何参数，4条边缘的预期位置可以直接算出：
      e1 = center - outer_half    （外框左/上）
      e2 = center - inner_half    （内框左/上）
      e3 = center + inner_half    （内框右/下）
      e4 = center + outer_half    （外框右/下）
    在每个预期位置的 ±search_radius 范围内，选择RMS梯度最大的
    局部极大值作为该边缘的像素级位置。

    这样即使内框梯度远弱于外框，也不会被外框的峰挤掉。

    参数：
        rms_curve:     RMS梯度曲线
        image_size:    图像尺寸
        outer_half:    外框半边长
        inner_half:    内框半边长
        search_radius: 每条边缘附近的搜索半径（默认8像素）

    返回：
        edges: 4个像素级边缘位置列表 [e1, e2, e3, e4]
    """
    n = len(rms_curve)
    center = image_size / 2.0

    # 4条边缘的预期位置
    expected = [
        center - outer_half,   # e1: 外框左/上
        center - inner_half,   # e2: 内框左/上
        center + inner_half,   # e3: 内框右/下
        center + outer_half,   # e4: 外框右/下
    ]

    edges = []
    for exp_pos in expected:
        # 搜索区间
        left = max(1, int(exp_pos - search_radius))
        right = min(n - 1, int(exp_pos + search_radius) + 1)

        # 在区间内找所有局部极大值
        best_val = -1.0
        best_idx = int(round(exp_pos))  # 兜底：无极大值时用预期位置

        for i in range(left, right):
            if i < 1 or i >= n - 1:
                continue
            if rms_curve[i] >= rms_curve[i - 1] and rms_curve[i] >= rms_curve[i + 1]:
                if rms_curve[i] > best_val:
                    best_val = rms_curve[i]
                    best_idx = i

        edges.append(best_idx)

    return edges


# ============================================================================
#  Step 2d: 模板匹配（Spearman相关系数滑动匹配）
# ============================================================================

def template_match_spearman(rms_curve, template):
    """
    用Spearman相关系数进行模板滑动匹配，找到最佳匹配起始位置。

    论文3.3.3：模板从左到右逐像素滑动，计算Spearman相关系数，
    系数最大处即为起始位置。

    参数：
        rms_curve: 待测图像的RMS梯度曲线
        template:  标准片的RMS梯度模板

    返回：
        best_start: 最佳匹配的起始位置（索引）
    """
    _check_scipy()
    tlen = len(template)
    n = len(rms_curve)

    if tlen >= n:
        return 0

    best_corr = -2.0
    best_start = 0

    for start in range(n - tlen + 1):
        segment = rms_curve[start:start + tlen]
        # 使用scipy计算Spearman相关系数
        corr, _ = spearmanr(template, segment)
        if np.isnan(corr):
            corr = 0.0
        if corr > best_corr:
            best_corr = corr
            best_start = start

    return best_start


def find_pixel_edges(rms_curve, match_start, template_length, num_edges=4):
    """
    从模板匹配得到的起始位置开始，在RMS梯度曲线中找到4个极大值。

    论文算法2步骤8：从起始位置开始的前4个梯度极大值所对应的像素位置。

    参数：
        rms_curve:       待测图像RMS曲线
        match_start:     模板匹配得到的起始位置
        template_length: 模板长度（搜索范围限定）
        num_edges:       需要找的边缘数（默认4）

    返回：
        edges: 4个像素级边缘位置列表
    """
    search_end = min(len(rms_curve), match_start + template_length)
    search_region = rms_curve[match_start:search_end]

    peaks = _find_top_peaks(search_region, num_peaks=num_edges, min_distance=3)

    # 转回全局坐标
    edges = [match_start + p for p in peaks]

    return edges


# ============================================================================
#  Step 3: Sigmoid模型亚像素级拟合
# ============================================================================

def sigmoid_model(x, a, b, c, d):
    """
    Sigmoid模型（论文公式4.15）：
        S(x) = a / (1 + exp(-b*(x-c))) + d

    参数含义：
        a: 控制函数值域范围（灰度跳变幅度）
        b: 控制过渡区陡峭程度
        c: 边缘位置（x轴偏移 = 亚像素边缘坐标）
        d: y轴偏移（最小灰度值）
    """
    # 防止exp溢出
    z = -b * (x - c)
    z = np.clip(z, -500, 500)
    return a / (1.0 + np.exp(z)) + d


def fit_sigmoid_edge(gray_profile, pixel_edge_pos, fit_half_width=15):
    """
    在像素级边缘位置附近截取灰度剖面，用Sigmoid模型拟合得到亚像素边缘位置。

    参数：
        gray_profile:    一维灰度曲线（完整的一行或一列的灰度平均/RMS值）
        pixel_edge_pos:  像素级边缘位置（整数索引）
        fit_half_width:  拟合窗口半宽度（边缘左右各取多少个像素，默认15）

    返回：
        subpixel_pos: 亚像素边缘位置（float）
        r_squared:    拟合的R-Squared值
        fit_params:   拟合参数 (a, b, c, d)
    """
    _check_scipy()
    n = len(gray_profile)
    left = max(0, pixel_edge_pos - fit_half_width)
    right = min(n, pixel_edge_pos + fit_half_width + 1)

    x_data = np.arange(left, right, dtype=np.float64)
    y_data = gray_profile[left:right].astype(np.float64)

    if len(x_data) < 6:
        # 数据点太少，直接返回像素级位置
        return float(pixel_edge_pos), 0.0, (0, 0, pixel_edge_pos, 0)

    # 初始参数估计
    y_min, y_max = np.min(y_data), np.max(y_data)
    a0 = y_max - y_min
    if a0 < 1:
        a0 = 1.0
    b0 = 0.5  # 适中的陡峭程度
    c0 = float(pixel_edge_pos)
    d0 = y_min

    # 判断灰度变化方向（从暗到亮 or 从亮到暗）
    if y_data[-1] < y_data[0]:
        # 从亮到暗：a为负值
        a0 = -a0
        d0 = y_max

    try:
        popt, _ = curve_fit(
            sigmoid_model, x_data, y_data,
            p0=[a0, b0, c0, d0],
            maxfev=5000,
            # 合理的参数范围
            bounds=(
                [-500, -10, left - 5, -500],   # 下界
                [500,   10, right + 5, 500]     # 上界
            )
        )
        a_fit, b_fit, c_fit, d_fit = popt
    except (RuntimeError, ValueError):
        # 拟合失败，返回像素级位置
        return float(pixel_edge_pos), 0.0, (0, 0, pixel_edge_pos, 0)

    # 计算R-Squared
    y_pred = sigmoid_model(x_data, *popt)
    ss_res = np.sum((y_data - y_pred) ** 2)
    ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0

    return c_fit, r_squared, tuple(popt)


# ============================================================================
#  Step 4: 灰度剖面提取
# ============================================================================

def extract_gray_profiles(image):
    """
    从图像中提取X方向和Y方向的灰度剖面。

    X方向：对每列取灰度均值 → 长度为 width 的一维曲线
    Y方向：对每行取灰度均值 → 长度为 height 的一维曲线

    参数：
        image: 灰度图 [H, W] uint8或float

    返回：
        profile_x: X方向灰度剖面（按列平均）
        profile_y: Y方向灰度剖面（按行平均）
    """
    img_f = image.astype(np.float64)
    # X方向：沿列平均（结果长度=width）
    profile_x = np.mean(img_f, axis=0)
    # Y方向：沿行平均（结果长度=height）
    profile_y = np.mean(img_f, axis=1)
    return profile_x, profile_y


# ============================================================================
#  完整流程封装
# ============================================================================

def measure_overlay_error(image, image_size, outer_half, inner_half,
                          preprocess=True, fit_half_width=15,
                          use_equalize_hist=False):
    """
    谢子苗算法完整流程：对单张图像测量套刻误差。

    参数：
        image:              灰度图 [H, W] uint8
        image_size:         图像尺寸（用于生成标准模板）
        outer_half:         外框半边长
        inner_half:         内框半边长
        preprocess:         是否进行预处理（默认True）
        fit_half_width:     Sigmoid拟合窗口半宽度
        use_equalize_hist:  是否使用直方图均衡化（默认False）

    返回：
        result: 字典，包含:
            - pred_dx: 预测的X方向套刻偏差
            - pred_dy: 预测的Y方向套刻偏差
            - edges_x_pixel: X方向4条边缘的像素级位置
            - edges_y_pixel: Y方向4条边缘的像素级位置
            - edges_x_subpixel: X方向4条边缘的亚像素位置
            - edges_y_subpixel: Y方向4条边缘的亚像素位置
            - r_squared_x: X方向4条边的拟合R²
            - r_squared_y: Y方向4条边的拟合R²
    """
    result = {}

    # ---- Step 1: 预处理 ----
    if preprocess:
        proc_img = preprocess_image(image, use_equalize_hist=use_equalize_hist)
    else:
        proc_img = image.copy() if len(image.shape) == 2 else \
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ---- Step 2a: Sobel梯度 ----
    grad_x, grad_y = compute_sobel_gradients(proc_img)

    # ---- Step 2b: RMS梯度曲线 ----
    rms_x, rms_y = compute_rms_gradient(grad_x, grad_y)

    # ---- Step 2c: 结构约束像素级边缘定位 ----
    # 利用已知的几何参数直接在预期区间内选峰，不依赖模板匹配
    edges_x_pixel = find_edges_by_structure(
        rms_x, image_size, outer_half, inner_half
    )
    edges_y_pixel = find_edges_by_structure(
        rms_y, image_size, outer_half, inner_half
    )

    result['edges_x_pixel'] = edges_x_pixel
    result['edges_y_pixel'] = edges_y_pixel

    # ---- Step 3: 灰度剖面 + Sigmoid亚像素拟合 ----
    profile_x, profile_y = extract_gray_profiles(proc_img)

    edges_x_sub = []
    r_sq_x = []
    for px_pos in edges_x_pixel:
        sub_pos, r2, _ = fit_sigmoid_edge(profile_x, px_pos, fit_half_width)
        edges_x_sub.append(sub_pos)
        r_sq_x.append(r2)

    edges_y_sub = []
    r_sq_y = []
    for px_pos in edges_y_pixel:
        sub_pos, r2, _ = fit_sigmoid_edge(profile_y, px_pos, fit_half_width)
        edges_y_sub.append(sub_pos)
        r_sq_y.append(r2)

    result['edges_x_subpixel'] = edges_x_sub
    result['edges_y_subpixel'] = edges_y_sub
    result['r_squared_x'] = r_sq_x
    result['r_squared_y'] = r_sq_y

    # ---- Step 4: 计算套刻误差 ----
    if len(edges_x_sub) == 4:
        e1, e2, e3, e4 = edges_x_sub
        outer_center_x = (e1 + e4) / 2.0
        inner_center_x = (e2 + e3) / 2.0
        pred_dx = inner_center_x - outer_center_x
    else:
        pred_dx = float('nan')

    if len(edges_y_sub) == 4:
        f1, f2, f3, f4 = edges_y_sub
        outer_center_y = (f1 + f4) / 2.0
        inner_center_y = (f2 + f3) / 2.0
        pred_dy = inner_center_y - outer_center_y
    else:
        pred_dy = float('nan')

    result['pred_dx'] = pred_dx
    result['pred_dy'] = pred_dy

    return result


# ============================================================================
#  供GUI调用的单张测试接口
# ============================================================================

def test_single_xie(image, true_dx=None, true_dy=None,
                    image_size=128, outer_half=40, inner_half=20,
                    use_equalize_hist=False):
    """
    用谢子苗方法测试单张图像，返回与ModelTester.test_single()兼容的结果字典。

    参数：
        image:              灰度图 [H,W] uint8
        true_dx:            真实X偏移
        true_dy:            真实Y偏移
        image_size:         图像尺寸
        outer_half:         外框半边长
        inner_half:         内框半边长
        use_equalize_hist:  是否使用直方图均衡化（默认False）

    返回：
        result: 包含 pred_dx, pred_dy, error_dx, error_dy 等的字典
    """
    try:
        raw_result = measure_overlay_error(
            image, image_size, outer_half, inner_half,
            use_equalize_hist=use_equalize_hist
        )
    except Exception as e:
        return {"error": f"谢子苗方法处理失败: {e}"}

    pred_dx = raw_result.get('pred_dx', float('nan'))
    pred_dy = raw_result.get('pred_dy', float('nan'))

    if np.isnan(pred_dx) or np.isnan(pred_dy):
        return {"error": "边缘检测失败（未能找到4条有效边缘）"}

    result = {
        "pred_dx": pred_dx,
        "pred_dy": pred_dy,
        "edges_x_pixel": raw_result.get('edges_x_pixel', []),
        "edges_y_pixel": raw_result.get('edges_y_pixel', []),
        "edges_x_subpixel": raw_result.get('edges_x_subpixel', []),
        "edges_y_subpixel": raw_result.get('edges_y_subpixel', []),
        "r_squared_x": raw_result.get('r_squared_x', []),
        "r_squared_y": raw_result.get('r_squared_y', []),
    }

    if true_dx is not None and true_dy is not None:
        result["true_dx"] = true_dx
        result["true_dy"] = true_dy
        result["error_dx"] = pred_dx - true_dx
        result["error_dy"] = pred_dy - true_dy
        result["abs_error_dx"] = abs(pred_dx - true_dx)
        result["abs_error_dy"] = abs(pred_dy - true_dy)

    return result


def test_batch_xie(data_dir, image_size=128, outer_half=40, inner_half=20,
                   use_equalize_hist=False, progress_callback=None):
    """
    用谢子苗方法批量测试metadata.json目录。

    参数：
        data_dir:           包含images/和metadata.json的目录
        image_size, outer_half, inner_half: 几何参数
        use_equalize_hist:  是否使用直方图均衡化
        progress_callback:  进度回调 callback(current, total)

    返回：
        results, summary
    """
    import os
    import json

    meta_path = os.path.join(data_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return [], {"error": f"未找到metadata.json: {meta_path}"}

    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    samples = metadata.get("samples", [])
    if not samples:
        return [], {"error": "metadata.json中无样本"}

    results = []
    abs_errors_x = []
    abs_errors_y = []

    for i, sample in enumerate(samples):
        img_path = os.path.join(data_dir, "images", sample["filename"])
        if not os.path.exists(img_path):
            results.append({"filename": sample["filename"],
                            "error": "图片文件不存在"})
            if progress_callback:
                progress_callback(i + 1, len(samples))
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            results.append({"filename": sample["filename"],
                            "error": "图片读取失败"})
            if progress_callback:
                progress_callback(i + 1, len(samples))
            continue

        true_dx = sample.get("true_shift_x", None)
        true_dy = sample.get("true_shift_y", None)

        r = test_single_xie(img, true_dx, true_dy,
                            image_size, outer_half, inner_half,
                            use_equalize_hist=use_equalize_hist)
        r["filename"] = sample["filename"]
        results.append(r)

        if "abs_error_dx" in r:
            abs_errors_x.append(r["abs_error_dx"])
            abs_errors_y.append(r["abs_error_dy"])

        if progress_callback:
            progress_callback(i + 1, len(samples))

    # 汇总
    summary = {"total": len(samples), "tested": len(results)}
    if abs_errors_x:
        summary["MAE_X"] = float(np.mean(abs_errors_x))
        summary["MAE_Y"] = float(np.mean(abs_errors_y))
        summary["RMSE_X"] = float(np.sqrt(np.mean(np.array(abs_errors_x) ** 2)))
        summary["RMSE_Y"] = float(np.sqrt(np.mean(np.array(abs_errors_y) ** 2)))
        summary["MAX_X"] = float(np.max(abs_errors_x))
        summary["MAX_Y"] = float(np.max(abs_errors_y))

    return results, summary


def test_batch_from_csv_xie(csv_path, image_size=128, outer_half=40,
                            inner_half=20, use_equalize_hist=False,
                            progress_callback=None, save_images_dir=None):
    """
    用谢子苗方法从CSV参数表导入测试（内存中生成图像）。

    参数：
        csv_path: CSV文件路径
        image_size, outer_half, inner_half: 几何参数
        use_equalize_hist:  是否使用直方图均衡化
        progress_callback: 进度回调
        save_images_dir:   若不为None，将每个测试用例的图片保存到此目录

    返回：
        results, summary
    """
    import csv
    import os
    from engine.overlay_generator import OverlayImageGenerator
    from engine.model_tester import ModelTester

    generator = OverlayImageGenerator()

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        return [], {"error": "CSV中无数据行"}

    # ---- 若需要保存图片，确保目录存在 ----
    if save_images_dir:
        os.makedirs(save_images_dir, exist_ok=True)

    results = []
    abs_errors_x = []
    abs_errors_y = []

    total = len(rows)
    for i, row in enumerate(rows):
        filename = row.get("filename", f"row_{i + 1}")

        try:
            config = ModelTester._csv_row_to_config(row)
        except Exception as e:
            results.append({"filename": filename,
                            "error": f"参数解析失败: {e}"})
            if progress_callback:
                progress_callback(i + 1, total)
            continue

        try:
            image, _, _, full_config = generator.generate_single(config)
        except Exception as e:
            results.append({"filename": filename,
                            "error": f"图像生成失败: {e}"})
            if progress_callback:
                progress_callback(i + 1, total)
            continue

        # ---- 保存图片（若启用） ----
        if save_images_dir:
            try:
                import cv2
                img_name = ModelTester._build_image_filename(i + 1, full_config)
                img_path = os.path.join(save_images_dir, img_name)
                cv2.imwrite(img_path, image)
            except Exception:
                pass  # 图片保存失败不影响测试流程

        true_dx = float(config.get('shift_x', 0))
        true_dy = float(config.get('shift_y', 0))

        r = test_single_xie(image, true_dx, true_dy,
                            image_size, outer_half, inner_half,
                            use_equalize_hist=use_equalize_hist)
        r["filename"] = filename
        results.append(r)

        if "abs_error_dx" in r:
            abs_errors_x.append(r["abs_error_dx"])
            abs_errors_y.append(r["abs_error_dy"])

        if progress_callback:
            progress_callback(i + 1, total)

    summary = {
        "total": total,
        "tested": len([r for r in results if "error" not in r]),
        "errors": len([r for r in results if "error" in r]),
        "source": csv_path,
    }
    if abs_errors_x:
        summary["MAE_X"] = float(np.mean(abs_errors_x))
        summary["MAE_Y"] = float(np.mean(abs_errors_y))
        summary["RMSE_X"] = float(np.sqrt(np.mean(np.array(abs_errors_x) ** 2)))
        summary["RMSE_Y"] = float(np.sqrt(np.mean(np.array(abs_errors_y) ** 2)))
        summary["MAX_X"] = float(np.max(abs_errors_x))
        summary["MAX_Y"] = float(np.max(abs_errors_y))

    return results, summary