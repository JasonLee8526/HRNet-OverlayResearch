# ==============================================================================
# OverlayDataset.py  V4 — 热力图GT监督版
# ==============================================================================
#
# 改动记录：
#   V4（2026-05-01）：
#   - 新增 _generate_gt_heatmaps() 方法：为每个patch生成以角点在patch内
#     精确亚像素位置为中心的Gaussian热力图，作为热力图监督的GT
#   - __getitem__ 新增返回 gt_heatmaps [8, 32, 32]
#   - OverlayTestDataset.__getitem__ 同步新增返回 gt_heatmaps
#   - Gaussian sigma = 2.0像素，峰值归一化到1.0
#
# 输出格式（每个样本）：
#   - patches:      Tensor [8, 3, 32, 32]
#   - indexX:        Tensor [32, 8]
#   - indexY:        Tensor [8, 32]
#   - gt_heatmaps:   Tensor [8, 32, 32]    ← V4新增
#   - shift_x:       float
#   - shift_y:       float
# ==============================================================================

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

from engine.degradation import generate_overlay_image_with_degradation


# ==============================================================================
# 课程学习：3阶段参数范围定义（与V3完全一致）
# ==============================================================================

# STAGE_1_RANGES = {
#     'rotation_range': (-1.0, 1.0),
#     'base_psf_sigma': (0.1, 0.8),
#     'bg_gray': (150, 240),
#     'outer_contrast': (40, 160),
#     'inner_contrast': (0, 80),
#     'outer_defocus_sigma': (0.0, 0.5),
#     'inner_defocus_sigma': (0.0, 0.8),
#     'defocus_gradient_strength': (0.0, 0.8),
#     'blur_sigma_x': (0.1, 0.8),
#     'blur_sigma_y': (0.1, 1.2),
#     'blur_theta': (-180.0, 180.0),
#     'blur_gradient_strength': (0.0, 0.8),
#     'vignette_strength': (0.01, 0.2),
#     'vignette_center_x': (-0.5, 0.5),
#     'vignette_center_y': (-0.5, 0.5),
#     'photon_gain': (0.5, 2.0),
#     'read_noise_std': (0.0, 8.0),
# }

# STAGE_2_RANGES = {
#     'rotation_range': (-1.5, 1.5),
#     'base_psf_sigma': (0.1, 1.2),
#     'bg_gray': (130, 250),
#     'outer_contrast': (30, 180),
#     'inner_contrast': (0, 100),
#     'outer_defocus_sigma': (0.0, 0.8),
#     'inner_defocus_sigma': (0.0, 1.8),
#     'defocus_gradient_strength': (0.0, 1.2),
#     'blur_sigma_x': (0.1, 1.5),
#     'blur_sigma_y': (0.1, 2.5),
#     'blur_theta': (-180.0, 180.0),
#     'blur_gradient_strength': (0.0, 1.2),
#     'vignette_strength': (0.01, 0.35),
#     'vignette_center_x': (-0.6, 0.6),
#     'vignette_center_y': (-0.6, 0.6),
#     'photon_gain': (0.3, 2.5),
#     'read_noise_std': (0.0, 12.0),
# }

# STAGE_3_RANGES = {
#     'rotation_range': (-2.0, 2.0),
#     'base_psf_sigma': (0.1, 1.5),
#     'bg_gray': (120, 255),
#     'outer_contrast': (25, 200),
#     'inner_contrast': (0, 120),
#     'outer_defocus_sigma': (0.0, 1.0),
#     'inner_defocus_sigma': (0.0, 2.5),
#     'defocus_gradient_strength': (0.0, 1.5),
#     'blur_sigma_x': (0.1, 2.0),
#     'blur_sigma_y': (0.1, 3.5),
#     'blur_theta': (-180.0, 180.0),
#     'blur_gradient_strength': (0.0, 1.5),
#     'vignette_strength': (0.01, 0.45),
#     'vignette_center_x': (-0.7, 0.7),
#     'vignette_center_y': (-0.7, 0.7),
#     'photon_gain': (0.2, 3.0),
#     'read_noise_std': (0.0, 15.0),
# }

# 阶段1（epoch 1-100）：低噪声基线训练
STAGE_1_RANGES = {
    'rotation_range': (-3.0, 3.0),
    'base_psf_sigma': (0.3, 0.8),
    'bg_gray': (170, 220),
    'outer_contrast': (60, 120),
    'inner_contrast': (0, 40),
    'outer_defocus_sigma': (0.0, 0.3),
    'inner_defocus_sigma': (0.0, 0.5),
    'defocus_gradient_strength': (0.0, 0.3),
    'blur_sigma_x': (0.1, 0.5),
    'blur_sigma_y': (0.1, 0.8),
    'blur_theta': (-180.0, 180.0),
    'blur_gradient_strength': (0.0, 0.3),
    'vignette_strength': (0.01, 0.1),
    'vignette_center_x': (-0.3, 0.3),
    'vignette_center_y': (-0.3, 0.3),
    'photon_gain': (0.8, 1.5),
    'read_noise_std': (0.0, 3.0),
}

# 阶段2（epoch 101-150）：引入中等噪声
STAGE_2_RANGES = {
    'rotation_range': (-5.0, 5.0),
    'base_psf_sigma': (0.3, 1.2),
    'bg_gray': (150, 230),
    'outer_contrast': (40, 140),
    'inner_contrast': (0, 60),
    'outer_defocus_sigma': (0.0, 0.5),
    'inner_defocus_sigma': (0.0, 1.0),
    'defocus_gradient_strength': (0.0, 0.5),
    'blur_sigma_x': (0.1, 1.0),
    'blur_sigma_y': (0.1, 1.5),
    'blur_theta': (-180.0, 180.0),
    'blur_gradient_strength': (0.0, 0.5),
    'vignette_strength': (0.01, 0.2),
    'vignette_center_x': (-0.4, 0.4),
    'vignette_center_y': (-0.4, 0.4),
    'photon_gain': (0.5, 2.0),
    'read_noise_std': (0.0, 10.0),
}

# 阶段3（epoch 151-200）：引入较强噪声
STAGE_3_RANGES = {
    'rotation_range': (-5.0, 5.0),
    'base_psf_sigma': (0.3, 1.5),
    'bg_gray': (130, 240),
    'outer_contrast': (30, 160),
    'inner_contrast': (0, 80),
    'outer_defocus_sigma': (0.0, 0.8),
    'inner_defocus_sigma': (0.0, 1.5),
    'defocus_gradient_strength': (0.0, 0.8),
    'blur_sigma_x': (0.1, 1.5),
    'blur_sigma_y': (0.1, 2.5),
    'blur_theta': (-180.0, 180.0),
    'blur_gradient_strength': (0.0, 0.8),
    'vignette_strength': (0.01, 0.3),
    'vignette_center_x': (-0.5, 0.5),
    'vignette_center_y': (-0.5, 0.5),
    'photon_gain': (0.3, 2.5),
    'read_noise_std': (0.0, 15.0),
}

CURRICULUM_STAGES = {
    1: STAGE_1_RANGES,
    2: STAGE_2_RANGES,
    3: STAGE_3_RANGES,
}

# 训练集最大参数范围（基于 STAGE_3_RANGES 上界），用于超范围警告
TRAINING_MAX_RANGES = {
    'read_noise_std':      15.0,
    'blur_sigma_x':         1.5,
    'blur_sigma_y':         2.5,
    'inner_defocus_sigma':  1.5,
    'outer_defocus_sigma':  0.8,
    'rotation_deg':         5.0,
    'base_psf_sigma':       1.5,
    'photon_gain_min':      0.3,
    'photon_gain_max':      2.5,
    'vignette_strength':    0.3,
}

OPTIONAL_DEGRADATIONS = [
    ('enable_layer_contrast', ['bg_gray', 'outer_contrast', 'inner_contrast']),
    ('enable_layer_defocus', ['outer_defocus_sigma', 'inner_defocus_sigma',
                              'defocus_gradient_strength']),
    ('enable_asymmetric_blur', ['blur_sigma_x', 'blur_sigma_y', 'blur_theta',
                                'blur_gradient_strength']),
    ('enable_vignetting', ['vignette_strength', 'vignette_center_x',
                           'vignette_center_y']),
    ('enable_sensor_noise', ['photon_gain', 'read_noise_std']),
]

COMPLEXITY_WEIGHTS = {
    0: 0.08,
    1: 0.10,
    2: 0.15,
    3: 0.20,
    4: 0.27,
    5: 0.20,
}

_weight_sum = sum(COMPLEXITY_WEIGHTS.values())
assert abs(_weight_sum - 1.0) < 0.02, \
    f"COMPLEXITY_WEIGHTS总和应接近1.0，实际为{_weight_sum}"


def _build_sample_complexity_table(num_samples):
    """为每个样本预分配退化复杂度。"""
    table = []
    remaining = num_samples
    keys = sorted(COMPLEXITY_WEIGHTS.keys())

    for i, complexity in enumerate(keys):
        if i == len(keys) - 1:
            count = remaining
        else:
            count = int(round(num_samples * COMPLEXITY_WEIGHTS[complexity]))
            remaining -= count
        table.extend([complexity] * count)

    table = table[:num_samples]

    rng = np.random.RandomState(42)
    rng.shuffle(table)

    return np.array(table, dtype=np.int32)


# ==============================================================================
# [V4新增] Gaussian GT热力图生成辅助函数
# ==============================================================================

def generate_gaussian_heatmap(center_x, center_y, size=32, sigma=2.0):
    """
    生成以(center_x, center_y)为中心的2D Gaussian热力图。

    center_x/center_y是角点在patch局部坐标系中的位置（亚像素精度）。
    这些值通常在15~17之间（因为patch以角点为中心裁切，角点大约在patch中央）。

    参数：
        center_x: 角点在patch内的x坐标（float，亚像素精度）
        center_y: 角点在patch内的y坐标（float，亚像素精度）
        size:     patch边长，默认32
        sigma:    Gaussian标准差，默认2.0像素

    返回：
        heatmap: numpy数组 [size, size]，float32，峰值=1.0
    """
    # 生成坐标网格 [0, 1, ..., 31]
    x = np.arange(0, size, dtype=np.float32)
    y = np.arange(0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)  # xx[i,j]=j, yy[i,j]=i

    # 2D Gaussian
    heatmap = np.exp(-((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2.0 * sigma ** 2))

    # 峰值归一化到1.0
    max_val = heatmap.max()
    if max_val > 0:
        heatmap /= max_val

    return heatmap


class OverlayDataset(Dataset):
    """
    套刻标记仿真数据集 V4 —— 热力图GT监督版。

    相比V3的变化：
      - _extract_patches() 额外返回 gt_heatmaps
      - __getitem__() 额外返回 gt_heatmaps Tensor [8, 32, 32]

    参数说明：
        num_samples:    数据集大小
        image_size:     仿真图像边长，默认128
        outer_half:     外框半边长，默认40
        inner_half:     内框半边长，默认20
        patch_size:     裁剪patch边长，默认32
        supersample:    超采样倍率，默认10
        shift_range:    亚像素偏移随机范围
        is_validation:  是否为验证集（固定使用第2阶段参数）
        initial_stage:  初始课程阶段（1/2/3）
        heatmap_sigma:  GT热力图的Gaussian sigma，默认2.0像素
    """

    def __init__(
        self,
        num_samples=15000,
        image_size=128,
        outer_half=40,
        inner_half=20,
        patch_size=32,
        supersample=10,
        shift_range=(-3.0, 3.0),
        is_validation=False,
        initial_stage=1,
        heatmap_sigma=2.0,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.image_size = image_size
        self.outer_half = outer_half
        self.inner_half = inner_half
        self.patch_size = patch_size
        self.supersample = supersample
        self.shift_range = shift_range
        self.is_validation = is_validation
        self.heatmap_sigma = heatmap_sigma

        # 预分配每个样本的退化复杂度
        self.complexity_table = _build_sample_complexity_table(num_samples)

        # 课程学习阶段
        if is_validation:
            self._current_ranges = STAGE_2_RANGES
            self._current_stage = 2
        else:
            self._current_ranges = CURRICULUM_STAGES[initial_stage]
            self._current_stage = initial_stage

        # [V5] 预计算8个patch的固定裁切位置
        # 以理想无偏移无旋转时的角点为中心，patch位置在整个训练中保持不变
        # 这样角点在patch内的位置随shift/rotation连续变化，网络才能学到亚像素信息
        center = image_size / 2.0
        corners_ideal = [
            # 外框4角 (理想位置)
            (center - outer_half, center - outer_half),  # 左上
            (center + outer_half, center - outer_half),  # 右上
            (center + outer_half, center + outer_half),  # 右下
            (center - outer_half, center + outer_half),  # 左下
            # 内框4角 (理想位置，无偏移)
            (center - inner_half, center - inner_half),  # 左上
            (center + inner_half, center - inner_half),  # 右上
            (center + inner_half, center + inner_half),  # 右下
            (center - inner_half, center + inner_half),  # 左下
        ]
        self.fixed_patch_positions = []
        for cx, cy in corners_ideal:
            tl_x = int(cx - patch_size / 2)
            tl_y = int(cy - patch_size / 2)
            self.fixed_patch_positions.append((tl_x, tl_y))

    def set_curriculum_stage(self, stage):
        """切换课程学习阶段。"""
        if self.is_validation:
            return
        assert stage in CURRICULUM_STAGES, f"阶段必须是1/2/3，收到{stage}"
        self._current_ranges = CURRICULUM_STAGES[stage]
        self._current_stage = stage

    def get_current_stage(self):
        """返回当前课程阶段编号。"""
        return self._current_stage

    def __len__(self):
        return self.num_samples

    def _random_param(self, key):
        """从当前阶段的参数范围中随机采样。"""
        low, high = self._current_ranges[key]
        if isinstance(low, int) and isinstance(high, int):
            return np.random.randint(low, high + 1)
        return np.random.uniform(low, high)

    def _build_config(self, index):
        """为第index个样本构建degradation config（与V3完全一致）。"""
        num_degradations = int(self.complexity_table[index])

        shift_x = np.random.uniform(self.shift_range[0], self.shift_range[1])
        shift_y = np.random.uniform(self.shift_range[0], self.shift_range[1])

        rot_low, rot_high = self._current_ranges['rotation_range']
        rotation = np.random.uniform(rot_low, rot_high)

        config = {
            'image_size': self.image_size,
            'outer_half': self.outer_half,
            'inner_half': self.inner_half,
            'shift_x': shift_x,
            'shift_y': shift_y,
            'rotation_deg': rotation,
            'supersample': self.supersample,
            'enable_base_psf': True,
            'base_psf_sigma': self._random_param('base_psf_sigma'),
            'enable_layer_contrast': False,
            'enable_layer_defocus': False,
            'enable_asymmetric_blur': False,
            'enable_vignetting': False,
            'enable_sensor_noise': False,
        }

        if num_degradations == 0:
            config['bg_gray'] = np.random.randint(170, 220)
            config['outer_contrast'] = np.random.randint(60, 120)
            config['inner_contrast'] = 0
            return config, shift_x, shift_y

        selected_indices = np.random.choice(
            len(OPTIONAL_DEGRADATIONS), size=num_degradations, replace=False
        )

        for idx in selected_indices:
            enable_key, param_keys = OPTIONAL_DEGRADATIONS[idx]
            config[enable_key] = True

            for pkey in param_keys:
                config[pkey] = self._random_param(pkey)

            if enable_key == 'enable_layer_defocus':
                config['defocus_spatial_variation'] = (np.random.random() < 0.3)
                if not config['defocus_spatial_variation']:
                    config['defocus_gradient_strength'] = 0.0

            if enable_key == 'enable_asymmetric_blur':
                config['blur_spatial_variation'] = (np.random.random() < 0.3)
                if config['blur_spatial_variation']:
                    config['blur_gradient_direction'] = np.random.choice(
                        ['X', 'Y', 'Radial']
                    )
                else:
                    config['blur_gradient_strength'] = 0.0

        if not config['enable_layer_contrast']:
            config['bg_gray'] = np.random.randint(170, 220)
            config['outer_contrast'] = np.random.randint(60, 120)
            config['inner_contrast'] = 0

        return config, shift_x, shift_y

    def _extract_patches(self, image, corners):
        """
        从图像中裁剪8个固定位置的32×32 Patch。

        [V5] 关键改动：patch裁切位置固定为理想无偏移时的位置，不再跟随角点移动。
        这样角点在patch内的局部坐标随shift/rotation连续变化，
        网络才能从图像内容中学习亚像素定位。

        参数：
            image:   灰度图像 [H, W]
            corners: 8个角点的实际坐标列表 [(cx, cy), ...] （含shift和rotation）

        返回：
            patches:     [num_points, 3, ps, ps]
            indexX:      [ps, num_points]
            indexY:      [num_points, ps]
            gt_heatmaps: [num_points, ps, ps]
        """
        ps = self.patch_size
        num_points = len(corners)

        patches = np.zeros((num_points, 3, ps, ps), dtype=np.float32)
        indexX = np.zeros((ps, num_points), dtype=np.float32)
        indexY = np.zeros((num_points, ps), dtype=np.float32)
        gt_heatmaps = np.zeros((num_points, ps, ps), dtype=np.float32)

        for i, (cx, cy) in enumerate(corners):
            # [V5] 使用固定的裁切位置，不依赖角点的实际坐标
            tl_x, tl_y = self.fixed_patch_positions[i]

            patch_gray = image[tl_y:tl_y + ps, tl_x:tl_x + ps].astype(np.float32)
            # 双边滤波去噪（保边缘去高频噪声）
            # patch_gray = cv2.bilateralFilter(patch_gray.astype(np.uint8), 5, 50, 50).astype(np.float32)
            patch_gray = cv2.GaussianBlur(
                patch_gray.astype(np.uint8), (3, 3), 0
            ).astype(np.float32)
            patch_norm = (patch_gray / 255.0 - 0.5) / 0.5
            patches[i, 0] = patch_norm
            patches[i, 1] = patch_norm
            patches[i, 2] = patch_norm

            # indexX/indexY记录patch在原图中的绝对像素坐标（固定不变）
            indexX[:, i] = np.arange(tl_x, tl_x + ps, dtype=np.float32)
            indexY[i, :] = np.arange(tl_y, tl_y + ps, dtype=np.float32)

            # GT热力图：角点在patch内的精确亚像素位置
            # cx, cy 是角点含shift/rotation后的实际坐标
            # tl_x, tl_y 是固定的patch左上角坐标
            local_x = cx - tl_x
            local_y = cy - tl_y
            gt_heatmaps[i] = generate_gaussian_heatmap(
                local_x, local_y, size=ps, sigma=self.heatmap_sigma
            )

        return patches, indexX, indexY, gt_heatmaps

    def __getitem__(self, index):
        config, shift_x, shift_y = self._build_config(index)

        image, outer_corners, inner_corners = \
            generate_overlay_image_with_degradation(config)

        all_corners = outer_corners + inner_corners
        patches, indexX, indexY, gt_heatmaps = self._extract_patches(image, all_corners)

        return (
            torch.from_numpy(patches),
            torch.from_numpy(indexX),
            torch.from_numpy(indexY),
            torch.from_numpy(gt_heatmaps),
            torch.tensor([shift_x], dtype=torch.float32),
            torch.tensor([shift_y], dtype=torch.float32),
        )

    def get_complexity_distribution(self):
        """返回退化复杂度分布统计。"""
        unique, counts = np.unique(self.complexity_table, return_counts=True)
        dist = {}
        for u, c in zip(unique, counts):
            dist[int(u)] = {
                'count': int(c),
                'ratio': f'{c / len(self.complexity_table) * 100:.1f}%'
            }
        return dist


class OverlayTestDataset(Dataset):
    """套刻标记测试数据集（固定偏移，用于系统性评估）。

    [V4] __getitem__新增返回gt_heatmaps，保持与OverlayDataset接口一致。
    """

    def __init__(self, image_size=128, outer_half=40, inner_half=20,
                 patch_size=32, supersample=10, repeats=10,
                 heatmap_sigma=2.0):
        super().__init__()
        self.image_size = image_size
        self.outer_half = outer_half
        self.inner_half = inner_half
        self.patch_size = patch_size
        self.supersample = supersample
        self.repeats = repeats
        self.heatmap_sigma = heatmap_sigma

        self.test_cases = []
        self.test_cases.append((0.0, 0.0, "Zero Reference"))
        for i in range(1, 11):
            val = i * 0.1
            self.test_cases.append((val, 0.0, f"X-Step {val:.1f}"))
        for i in range(1, 11):
            val = i * 0.1
            self.test_cases.append((0.0, val, f"Y-Step {val:.1f}"))
        self.test_cases.append((0.25, 0.25, "Quarter"))
        self.test_cases.append((0.50, 0.50, "Half"))
        self.test_cases.append((0.75, 0.75, "3/4"))
        self.test_cases.append((1.50, 1.50, "Large"))

        self.ideal_start_index = len(self.test_cases)
        self.test_cases.append((0.0, 0.0, "Ideal-Zero"))
        self.test_cases.append((0.3, 0.0, "Ideal-X03"))
        self.test_cases.append((0.0, 0.5, "Ideal-Y05"))
        self.test_cases.append((0.5, 0.5, "Ideal-XY05"))

        self.total = len(self.test_cases) * self.repeats

        self._patch_extractor = OverlayDataset(
            num_samples=1, image_size=image_size,
            outer_half=outer_half, inner_half=inner_half,
            patch_size=patch_size, supersample=supersample,
            heatmap_sigma=heatmap_sigma,
        )

    def __len__(self):
        return self.total

    def _make_test_config(self, shift_x, shift_y, is_ideal=False):
        config = {
            'image_size': self.image_size,
            'outer_half': self.outer_half,
            'inner_half': self.inner_half,
            'shift_x': shift_x,
            'shift_y': shift_y,
            'supersample': self.supersample,
            'rotation_deg': 0.0,
            'enable_base_psf': True,
            'base_psf_sigma': 0.6,
        }
        if is_ideal:
            config['enable_layer_contrast'] = False
            config['enable_layer_defocus'] = False
            config['enable_asymmetric_blur'] = False
            config['enable_vignetting'] = False
            config['enable_sensor_noise'] = False
            config['bg_gray'] = 200
            config['outer_contrast'] = 100
            config['inner_contrast'] = 0
        else:
            config['enable_layer_contrast'] = True
            config['bg_gray'] = 200
            config['outer_contrast'] = 100
            config['inner_contrast'] = 40
            config['enable_layer_defocus'] = False
            config['enable_asymmetric_blur'] = False
            config['enable_vignetting'] = False
            config['enable_sensor_noise'] = True
            config['photon_gain'] = 1.0
            config['read_noise_std'] = 5.0
        return config

    def __getitem__(self, index):
        case_idx = index // self.repeats
        shift_x, shift_y, desc = self.test_cases[case_idx]
        is_ideal = (case_idx >= self.ideal_start_index)
        config = self._make_test_config(shift_x, shift_y, is_ideal)

        image, outer_corners, inner_corners = \
            generate_overlay_image_with_degradation(config)

        all_corners = outer_corners + inner_corners
        patches, indexX, indexY, gt_heatmaps = self._patch_extractor._extract_patches(
            image, all_corners
        )

        return (
            torch.from_numpy(patches),
            torch.from_numpy(indexX),
            torch.from_numpy(indexY),
            torch.from_numpy(gt_heatmaps),
            torch.tensor([shift_x], dtype=torch.float32),
            torch.tensor([shift_y], dtype=torch.float32),
        )