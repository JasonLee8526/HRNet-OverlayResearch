# ==============================================================================
# engine/overlay_generator.py
# 功能：套刻标记仿真图像的批量生成引擎
#
# 说明：
#   封装degradation.py的退化管线，提供单张生成和批量生成接口，
#   同时负责元数据(metadata.json)的管理和图片文件的保存。
# ==============================================================================

import os
import json
import time
import numpy as np
import cv2
from engine.degradation import (
    generate_overlay_image_with_degradation,
    get_default_config,
)


class OverlayImageGenerator:
    """
    套刻标记仿真图像生成器。

    支持两种模式：
      - 手动模式：使用指定的固定参数生成图像
      - 随机模式：在给定参数范围内随机采样生成图像
    """

    def __init__(self):
        self.default_config = get_default_config()

    def generate_single(self, config):
        """
        生成单张图像。

        参数：
            config: 参数字典（缺失字段会用默认值填充）

        返回：
            image:         numpy数组 [H, W]，uint8
            outer_corners: 外框角点列表
            inner_corners: 内框角点列表
            full_config:   完整参数字典
        """
        # 用默认值填充缺失字段
        full_config = self.default_config.copy()
        full_config.update(config)

        image, outer_corners, inner_corners = \
            generate_overlay_image_with_degradation(full_config)

        return image, outer_corners, inner_corners, full_config

    def generate_random_config(self, random_ranges):
        """
        从给定的参数范围中随机采样生成一组配置。

        参数：
            random_ranges: 字典，key是参数名，value是(min, max)元组
                          对于bool型参数，value是True/False表示是否启用

        返回：
            config: 随机采样后的参数字典
        """
        config = self.default_config.copy()

        for key, val in random_ranges.items():
            if isinstance(val, bool):
                config[key] = val
            elif isinstance(val, (list, tuple)) and len(val) == 2:
                low, high = val
                if isinstance(low, int) and isinstance(high, int):
                    config[key] = np.random.randint(low, high + 1)
                else:
                    config[key] = np.random.uniform(low, high)
            elif isinstance(val, str):
                config[key] = val
            else:
                config[key] = val

        return config

    def generate_batch(self, output_dir, count, config=None, random_ranges=None,
                       progress_callback=None):
        """
        批量生成图像并保存到指定目录。

        参数：
            output_dir:        输出目录路径
            count:             生成数量
            config:            手动模式的固定参数（与random_ranges二选一）
            random_ranges:     随机模式的参数范围
            progress_callback: 进度回调函数 callback(current, total, image)

        返回：
            metadata: 包含所有样本信息的字典
        """
        # 创建输出目录
        images_dir = os.path.join(output_dir, "images")
        os.makedirs(images_dir, exist_ok=True)

        metadata = {"samples": [], "generation_info": {}}
        start_time = time.time()

        for i in range(count):
            # 确定本次使用的参数
            if random_ranges is not None:
                cur_config = self.generate_random_config(random_ranges)
            elif config is not None:
                cur_config = self.default_config.copy()
                cur_config.update(config)
            else:
                cur_config = self.default_config.copy()

            # 生成图像
            image, outer_corners, inner_corners, full_config = \
                self.generate_single(cur_config)

            # 保存图像
            filename = f"sample_{i + 1:05d}.png"
            filepath = os.path.join(images_dir, filename)
            cv2.imwrite(filepath, image)

            # 记录元数据
            sample_info = {
                "filename": filename,
                "true_shift_x": float(full_config['shift_x']),
                "true_shift_y": float(full_config['shift_y']),
                "rotation_deg": float(full_config['rotation_deg']),
                "degradation": {
                    "asymmetric_blur": {
                        "enabled": full_config.get('enable_asymmetric_blur', False),
                        "sigma_x": float(full_config.get('blur_sigma_x', 0)),
                        "sigma_y": float(full_config.get('blur_sigma_y', 0)),
                        "theta": float(full_config.get('blur_theta', 0)),
                        "spatial": full_config.get('blur_spatial_variation', False),
                    },
                    "layer_defocus": {
                        "enabled": full_config.get('enable_layer_defocus', False),
                        "outer_sigma": float(full_config.get('outer_defocus_sigma', 0)),
                        "inner_sigma": float(full_config.get('inner_defocus_sigma', 0)),
                        "spatial": full_config.get('defocus_spatial_variation', False),
                    },
                    "layer_contrast": {
                        "enabled": full_config.get('enable_layer_contrast', True),
                        "outer": int(full_config.get('outer_contrast', 100)),
                        "inner": int(full_config.get('inner_contrast', 40)),
                        "bg": int(full_config.get('bg_gray', 200)),
                    },
                    "sensor_noise": {
                        "enabled": full_config.get('enable_sensor_noise', False),
                        "gain": float(full_config.get('photon_gain', 1.0)),
                        "read_std": float(full_config.get('read_noise_std', 5.0)),
                    },
                    "vignetting": {
                        "enabled": full_config.get('enable_vignetting', False),
                        "strength": float(full_config.get('vignette_strength', 0.15)),
                        "cx": float(full_config.get('vignette_center_x', 0.0)),
                        "cy": float(full_config.get('vignette_center_y', 0.0)),
                    },
                },
                "outer_corners": [[float(c[0]), float(c[1])] for c in outer_corners],
                "inner_corners": [[float(c[0]), float(c[1])] for c in inner_corners],
                "geometry": {
                    "image_size": int(full_config['image_size']),
                    "outer_half": int(full_config['outer_half']),
                    "inner_half": int(full_config['inner_half']),
                    "supersample": int(full_config['supersample']),
                }
            }
            metadata["samples"].append(sample_info)

            # 进度回调
            if progress_callback:
                progress_callback(i + 1, count, image)

        elapsed = time.time() - start_time
        metadata["generation_info"] = {
            "total_count": count,
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "output_dir": output_dir,
        }

        # 保存元数据
        meta_path = os.path.join(output_dir, "metadata.json")
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        return metadata

    # ==================================================================
    #  V2 批量生成：追加模式 + CSV数据清单（不覆盖已有数据）
    # ==================================================================

    # CSV表头固定列定义（顺序不可更改，新增列只能追加在末尾）
    CSV_COLUMNS = [
        # --- 文件信息 ---
        "filename",
        # --- 几何参数 ---
        "image_size", "outer_half", "inner_half",
        "shift_x", "shift_y", "rotation_deg", "supersample",
        # --- 基础光学PSF ---
        "enable_base_psf", "base_psf_sigma",
        # --- 层间对比度 ---
        "enable_layer_contrast", "bg_gray", "outer_contrast", "inner_contrast",
        # --- 层间离焦 ---
        "enable_layer_defocus", "outer_defocus_sigma", "inner_defocus_sigma",
        "defocus_spatial_variation", "defocus_gradient_strength",
        # --- 非对称光学模糊 ---
        "enable_asymmetric_blur", "blur_sigma_x", "blur_sigma_y", "blur_theta",
        "blur_spatial_variation", "blur_gradient_direction", "blur_gradient_strength",
        # --- 照明不均匀 ---
        "enable_vignetting", "vignette_strength", "vignette_center_x", "vignette_center_y",
        # --- CCD噪声 ---
        "enable_sensor_noise", "photon_gain", "read_noise_std",
        # --- 角点坐标（外框4点 + 内框4点，每点x,y） ---
        "outer_c0_x", "outer_c0_y", "outer_c1_x", "outer_c1_y",
        "outer_c2_x", "outer_c2_y", "outer_c3_x", "outer_c3_y",
        "inner_c0_x", "inner_c0_y", "inner_c1_x", "inner_c1_y",
        "inner_c2_x", "inner_c2_y", "inner_c3_x", "inner_c3_y",
    ]

    def _config_to_csv_row(self, filename, full_config, outer_corners, inner_corners):
        """
        将单张图像的完整参数和角点坐标转为CSV行数据（与CSV_COLUMNS一一对应）。
        """
        row = {}
        row["filename"] = filename

        # 几何参数
        for key in ["image_size", "outer_half", "inner_half",
                     "shift_x", "shift_y", "rotation_deg", "supersample"]:
            row[key] = full_config.get(key, "")

        # 基础光学PSF
        row["enable_base_psf"] = full_config.get("enable_base_psf", True)
        row["base_psf_sigma"] = full_config.get("base_psf_sigma", 0.6)

        # 层间对比度
        row["enable_layer_contrast"] = full_config.get("enable_layer_contrast", True)
        row["bg_gray"] = full_config.get("bg_gray", 200)
        row["outer_contrast"] = full_config.get("outer_contrast", 100)
        row["inner_contrast"] = full_config.get("inner_contrast", 40)

        # 层间离焦
        row["enable_layer_defocus"] = full_config.get("enable_layer_defocus", False)
        row["outer_defocus_sigma"] = full_config.get("outer_defocus_sigma", 0.3)
        row["inner_defocus_sigma"] = full_config.get("inner_defocus_sigma", 1.5)
        row["defocus_spatial_variation"] = full_config.get("defocus_spatial_variation", False)
        row["defocus_gradient_strength"] = full_config.get("defocus_gradient_strength", 0.0)

        # 非对称光学模糊
        row["enable_asymmetric_blur"] = full_config.get("enable_asymmetric_blur", False)
        row["blur_sigma_x"] = full_config.get("blur_sigma_x", 0.8)
        row["blur_sigma_y"] = full_config.get("blur_sigma_y", 1.5)
        row["blur_theta"] = full_config.get("blur_theta", 0.0)
        row["blur_spatial_variation"] = full_config.get("blur_spatial_variation", False)
        row["blur_gradient_direction"] = full_config.get("blur_gradient_direction", "X")
        row["blur_gradient_strength"] = full_config.get("blur_gradient_strength", 0.5)

        # 照明不均匀
        row["enable_vignetting"] = full_config.get("enable_vignetting", False)
        row["vignette_strength"] = full_config.get("vignette_strength", 0.15)
        row["vignette_center_x"] = full_config.get("vignette_center_x", 0.0)
        row["vignette_center_y"] = full_config.get("vignette_center_y", 0.0)

        # CCD噪声
        row["enable_sensor_noise"] = full_config.get("enable_sensor_noise", False)
        row["photon_gain"] = full_config.get("photon_gain", 1.0)
        row["read_noise_std"] = full_config.get("read_noise_std", 5.0)

        # 角点坐标
        for i, (x, y) in enumerate(outer_corners):
            row[f"outer_c{i}_x"] = float(x)
            row[f"outer_c{i}_y"] = float(y)
        for i, (x, y) in enumerate(inner_corners):
            row[f"inner_c{i}_x"] = float(x)
            row[f"inner_c{i}_y"] = float(y)

        return row

    def generate_batch_v2(self, base_output_dir, count, config=None,
                          random_ranges=None, progress_callback=None):
        """
        V2批量生成：追加模式，图片和CSV数据清单存放在带时间戳的子文件夹中。

        与generate_batch的区别：
          - 输出目录为 base_output_dir/image_yyyyMMddhhmmss/
          - 图片直接存在该文件夹中（不再有images子目录）
          - 不生成metadata.json，改为生成params.csv数据清单
          - 每次生成都创建新文件夹，不覆盖已有数据

        参数：
            base_output_dir:   基础输出路径（子文件夹自动创建）
            count:             生成数量
            config:            手动模式的固定参数
            random_ranges:     随机模式的参数范围
            progress_callback: 进度回调 callback(current, total, image)

        返回：
            metadata: 兼容旧格式的字典（含generation_info和samples）
        """
        import csv

        # 创建带时间戳的子文件夹
        timestamp = time.strftime('%Y%m%d%H%M%S')
        folder_name = f"image_{timestamp}"
        output_dir = os.path.join(base_output_dir, folder_name)
        os.makedirs(output_dir, exist_ok=True)

        csv_path = os.path.join(output_dir, "params.csv")
        metadata = {"samples": [], "generation_info": {}}
        start_time = time.time()

        # 打开CSV文件，写入表头
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=self.CSV_COLUMNS)
            writer.writeheader()

            for i in range(count):
                # 确定本次使用的参数
                if random_ranges is not None:
                    cur_config = self.generate_random_config(random_ranges)
                elif config is not None:
                    cur_config = self.default_config.copy()
                    cur_config.update(config)
                else:
                    cur_config = self.default_config.copy()

                # 生成图像
                image, outer_corners, inner_corners, full_config = \
                    self.generate_single(cur_config)

                # 保存图像（直接存在时间戳文件夹中）
                filename = f"sample_{i + 1:05d}.png"
                filepath = os.path.join(output_dir, filename)
                cv2.imwrite(filepath, image)

                # 写入CSV行
                csv_row = self._config_to_csv_row(
                    filename, full_config, outer_corners, inner_corners
                )
                writer.writerow(csv_row)

                # 兼容旧格式的metadata（供GUI回调使用）
                sample_info = {
                    "filename": filename,
                    "true_shift_x": float(full_config['shift_x']),
                    "true_shift_y": float(full_config['shift_y']),
                    "outer_corners": [[float(c[0]), float(c[1])]
                                      for c in outer_corners],
                    "inner_corners": [[float(c[0]), float(c[1])]
                                      for c in inner_corners],
                }
                metadata["samples"].append(sample_info)

                # 进度回调
                if progress_callback:
                    progress_callback(i + 1, count, image)

        elapsed = time.time() - start_time
        metadata["generation_info"] = {
            "total_count": count,
            "elapsed_seconds": round(elapsed, 2),
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "output_dir": output_dir,
            "csv_path": csv_path,
            "folder_name": folder_name,
        }

        return metadata

    @staticmethod
    def validate_csv_format(csv_path):
        """
        校验CSV文件格式是否符合本工具的标准。

        返回：
            (is_valid, message, row_count)
            - is_valid: True/False
            - message:  校验结果描述
            - row_count: 数据行数（不含表头）
        """
        import csv

        if not os.path.exists(csv_path):
            return False, f"文件不存在: {csv_path}", 0

        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                actual_columns = reader.fieldnames

                if actual_columns is None:
                    return False, "CSV文件为空或格式错误（无法读取表头）", 0

                # 检查必要列是否存在（角点坐标列为可选，不再要求必须包含）
                required_columns = [
                    c for c in OverlayImageGenerator.CSV_COLUMNS
                    if not c.startswith("outer_c") and not c.startswith("inner_c")
                ]
                missing = [c for c in required_columns if c not in actual_columns]
                if missing:
                    return False, (
                        f"CSV缺少必要列（共缺{len(missing)}列）:\n"
                        f"  {', '.join(missing[:10])}"
                        f"{'...' if len(missing) > 10 else ''}"
                    ), 0

                # 检查数据行数及关键字段可读性
                row_count = 0
                errors = []
                for row_idx, row in enumerate(reader):
                    row_count += 1
                    # 检查关键数值字段
                    for key in ["shift_x", "shift_y", "image_size"]:
                        val = row.get(key, "").strip()
                        if not val:
                            errors.append(f"第{row_idx + 2}行: {key}为空")
                        else:
                            try:
                                float(val)
                            except ValueError:
                                errors.append(f"第{row_idx + 2}行: {key}='{val}'无法转为数值")

                    if len(errors) >= 5:
                        errors.append("...（更多错误省略）")
                        break

                if row_count == 0:
                    return False, "CSV文件只有表头，没有数据行", 0

                if errors:
                    return False, (
                        f"CSV数据格式有误（共{row_count}行数据）:\n"
                        + "\n".join(errors)
                    ), row_count

                return True, f"格式校验通过，共{row_count}条数据", row_count

        except Exception as e:
            return False, f"读取CSV时出错: {e}", 0