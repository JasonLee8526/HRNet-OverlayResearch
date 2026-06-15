# ==============================================================================
# engine/model_tester.py
# 功能：封装HRNet模型的加载、推理和误差计算
#
# 说明：
#   提供模型加载和测试接口，供GUI的模型测试Tab调用。
#   内部复用现有的OverlayHRNet、HRNetV2等模块。
#   如果torch或模型文件不可用，会优雅地返回错误信息而不崩溃。
# ==============================================================================

import os
import time
import json
import numpy as np
import cv2

# torch相关导入放在try中，因为测试环境可能没有安装
_TORCH_AVAILABLE = False
_TORCH_NUMPY_COMPATIBLE = True
_COMPAT_ERROR_MSG = ""
try:
    import torch
    _TORCH_AVAILABLE = True

    # ---------- NumPy / PyTorch 兼容性检测 ----------
    # 常见问题：当用户升级NumPy到2.x但PyTorch版本较旧时，
    # torch.from_numpy() 会抛出 "Numpy is not available" RuntimeError。
    # 在这里做一次前置检测，将问题尽早暴露给用户并给出解决方案。
    try:
        _test_arr = np.zeros((2, 2), dtype=np.float32)
        _test_tensor = torch.from_numpy(_test_arr)
        del _test_tensor, _test_arr
    except Exception as _compat_err:
        _TORCH_NUMPY_COMPATIBLE = False
        _compat_err_str = str(_compat_err)
        _numpy_version = getattr(np, "__version__", "unknown")
        _torch_version = getattr(torch, "__version__", "unknown")
        _COMPAT_ERROR_MSG = (
            f"NumPy与PyTorch版本不兼容: {_compat_err_str}\n"
            f"  当前NumPy版本: {_numpy_version}\n"
            f"  当前PyTorch版本: {_torch_version}\n"
            f"\n解决方案（任选其一）：\n"
            f"  1) 降级NumPy（推荐，最简单）: pip install \"numpy<2.0\"\n"
            f"  2) 升级PyTorch到最新版本: pip install --upgrade torch\n"
        )
except ImportError:
    pass


class ModelTester:
    """
    HRNet套刻偏差测量模型测试器。

    使用流程：
      1. load_model(pth_path) 加载训练好的模型
      2. test_single(image, outer_corners, inner_corners, true_dx, true_dy) 测试单张
      3. test_batch(output_dir) 批量测试指定目录下的所有图像
    """

    def __init__(self):
        self.model = None
        self.device = None
        self.model_path = None
        self.model_info = {}
        self.outer_half = 40
        self.inner_half = 20
        self.patch_size = 32
        self.use_lrsf = False  # True时用LRSF坐标重新计算偏差
        self.enable_viz_output = False  # 是否开启可视化输出（保存磁盘）
        self.viz_output_dir = None     # 可视化输出根目录

    def is_torch_available(self):
        return _TORCH_AVAILABLE

    def get_compatibility_error(self):
        """
        返回PyTorch/NumPy兼容性错误信息（如果存在）。
        供GUI在加载模型前提前显示诊断信息。
        """
        if not _TORCH_NUMPY_COMPATIBLE:
            return _COMPAT_ERROR_MSG
        return None

    def load_model(self, pth_path):
        """
        加载训练好的.pth模型文件。

        参数：
            pth_path: .pth文件路径

        返回：
            success: bool
            message: 状态消息
        """
        if not _TORCH_AVAILABLE:
            return False, "PyTorch未安装，无法加载模型"

        # 优先检查NumPy/PyTorch兼容性，避免后续推理时再报错
        if not _TORCH_NUMPY_COMPATIBLE:
            return False, f"环境不兼容，无法加载模型。\n{_COMPAT_ERROR_MSG}"

        if not os.path.exists(pth_path):
            return False, f"模型文件不存在: {pth_path}"

        try:
            # 动态导入（避免在没有这些模块时报错）
            from HRNetV2 import hrnet8
            from OverlayHRNet import OverlayHRNet

            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            backbone = hrnet8(pretrained=False)
            self.model = OverlayHRNet(backbone, return_lrsf=True)

            state_dict = torch.load(pth_path, map_location=self.device)

            compat_note = ""

            # ── 兼容旧版模型（softmax_temperature 为 float，未保存进 state_dict）──
            if "softmax_temperature" not in state_dict:
                state_dict["softmax_temperature"] = torch.tensor(10.0)
                compat_note += " [旧版模型，温度参数已自动补全为10.0]"

            # ── 兼容无NAAM的旧模型（checkpoint中不含 'naam.' 开头的键）──
            has_naam_in_ckpt = any(k.startswith('naam.') for k in state_dict.keys())
            if not has_naam_in_ckpt:
                self.model.has_naam = False
                self.model.load_state_dict(state_dict, strict=False)
                compat_note += " [旧版模型，不含NAAM]"
            else:
                self.model.has_naam = True
                self.model.load_state_dict(state_dict, strict=True)

            self.model.to(self.device)
            self.model.eval()
            # 关闭DropBlock
            self.model.backbone.__setattr__("Istrain", False)

            naam_status = "含NAAM" if self.model.has_naam else "无NAAM"
            # 统计参数量
            total_params = sum(p.numel() for p in self.model.parameters())
            self.model_path = pth_path
            self.model_info = {
                "path": pth_path,
                "params": total_params,
                "device": str(self.device),
                "load_time": time.strftime('%Y-%m-%d %H:%M:%S'),
                "compat_note": compat_note.strip(),
                "has_naam": self.model.has_naam,
            }

            return True, (f"模型加载成功 | {naam_status} | 参数量: {total_params:,} "
                          f"| 设备: {self.device}{compat_note}")

        except Exception as e:
            return False, f"模型加载失败: {str(e)}"

    
    def _extract_patches(self, image, corners):
        """
        从图像中裁剪固定位置的32×32 Patch。
        [修正] 与训练侧 OverlayDataset._extract_patches 保持完全一致——
        使用理想无偏移时的固定 patch 位置，而不是跟随当前 cx/cy。
        """
        ps = self.patch_size
        h, w = image.shape[:2]
        num_points = len(corners)

        # 基于理想无偏移角点位置预计算固定 patch 位置
        # 与 OverlayDataset.__init__ 中的 fixed_patch_positions 完全一致
        image_size = h  # 假设是正方形图像
        center = image_size / 2.0
        outer_half = self.outer_half if hasattr(self, 'outer_half') else 40
        inner_half = self.inner_half if hasattr(self, 'inner_half') else 20
        corners_ideal = [
            (center - outer_half, center - outer_half),  # 外框左上
            (center + outer_half, center - outer_half),  # 外框右上
            (center + outer_half, center + outer_half),  # 外框右下
            (center - outer_half, center + outer_half),  # 外框左下
            (center - inner_half, center - inner_half),  # 内框左上
            (center + inner_half, center - inner_half),  # 内框右上
            (center + inner_half, center + inner_half),  # 内框右下
            (center - inner_half, center + inner_half),  # 内框左下
        ]
        fixed_positions = [
            (int(cx - ps / 2), int(cy - ps / 2)) for cx, cy in corners_ideal
        ]

        patches = np.zeros((num_points, 3, ps, ps), dtype=np.float32)
        indexX = np.zeros((ps, num_points), dtype=np.float32)
        indexY = np.zeros((num_points, ps), dtype=np.float32)

        for i in range(num_points):
            # [修正] 使用固定 patch 位置，不再依赖 corners 中的 cx/cy
            tl_x, tl_y = fixed_positions[i]
            tl_x = max(0, min(tl_x, w - ps))
            tl_y = max(0, min(tl_y, h - ps))

            patch_gray = image[tl_y:tl_y + ps, tl_x:tl_x + ps].astype(np.float32)
            # 与训练侧 OverlayDataset._extract_patches 保持一致：轻度高斯模糊预去噪
            patch_gray = cv2.GaussianBlur(
                patch_gray.astype(np.uint8), (3, 3), 0
            ).astype(np.float32)
            patch_norm = (patch_gray / 255.0 - 0.5) / 0.5
            patches[i, 0] = patch_norm
            patches[i, 1] = patch_norm
            patches[i, 2] = patch_norm

            indexX[:, i] = np.arange(tl_x, tl_x + ps, dtype=np.float32)
            indexY[i, :] = np.arange(tl_y, tl_y + ps, dtype=np.float32)

        return patches, indexX, indexY


    def test_single(self, image, outer_corners, inner_corners,
                    true_dx=None, true_dy=None):
        """
        对单张图像进行推理测试。

        参数：
            image:          灰度图 [H, W]，uint8
            outer_corners:  外框4个角点 [(x,y), ...]
            inner_corners:  内框4个角点
            true_dx:        真实X偏移（可选，用于计算误差）
            true_dy:        真实Y偏移（可选）

        返回：
            result: 字典，包含预测值和误差
        """
        if self.model is None:
            return {"error": "模型未加载"}

        # 兼容性兜底：确保推理前环境正常
        if not _TORCH_NUMPY_COMPATIBLE:
            return {"error": f"NumPy/PyTorch不兼容:\n{_COMPAT_ERROR_MSG}"}

        all_corners = list(outer_corners) + list(inner_corners)

        # 确保corners是元组列表
        all_corners = [(float(c[0]), float(c[1])) for c in all_corners]

        patches, indexX, indexY = self._extract_patches(image, all_corners)

        # 转为tensor并推理
        viz_data = None
        heatmaps_out = None
        try:
            if self.enable_viz_output and hasattr(self.model, 'return_viz'):
                self.model.return_viz = True

            with torch.no_grad():
                patches_t = torch.from_numpy(patches).unsqueeze(0).to(self.device)
                indexX_t = torch.from_numpy(indexX).unsqueeze(0).to(self.device)
                indexY_t = torch.from_numpy(indexY).unsqueeze(0).to(self.device)

                outputs = self.model(patches_t, indexX_t, indexY_t)

                # 解析输出：return_viz=True 时 viz_data 始终是最后一个元素
                if getattr(self.model, 'return_viz', False):
                    viz_data = outputs[-1]
                    main_outputs = outputs[:-1]
                else:
                    main_outputs = outputs

                if len(main_outputs) == 7:  # return_lrsf=True
                    pred_dx, pred_dy, coords_x, coords_y, heatmaps_out, \
                        coords_x_lrsf, coords_y_lrsf = main_outputs
                else:                        # return_lrsf=False
                    pred_dx, pred_dy, coords_x, coords_y, heatmaps_out = main_outputs
                    coords_x_lrsf = coords_y_lrsf = None

                # 若启用LRSF，用LRSF坐标重新计算套刻偏差
                if self.use_lrsf and coords_x_lrsf is not None:
                    outer_x_c = coords_x_lrsf[:, 0:4, :].mean(dim=1)
                    outer_y_c = coords_y_lrsf[:, 0:4, :].mean(dim=1)
                    inner_x_c = coords_x_lrsf[:, 4:8, :].mean(dim=1)
                    inner_y_c = coords_y_lrsf[:, 4:8, :].mean(dim=1)
                    pred_dx = inner_x_c - outer_x_c
                    pred_dy = inner_y_c - outer_y_c
                    coords_x = coords_x_lrsf
                    coords_y = coords_y_lrsf
        except RuntimeError as e:
            # 典型错误：RuntimeError: Numpy is not available
            # （用户在推理阶段才首次触发from_numpy时抛出）
            err_str = str(e)
            if "numpy" in err_str.lower() or "Numpy" in err_str:
                _numpy_version = getattr(np, "__version__", "unknown")
                _torch_version = getattr(torch, "__version__", "unknown")
                return {"error": (
                    f"推理失败：NumPy与PyTorch版本不兼容\n"
                    f"  错误: {err_str}\n"
                    f"  NumPy: {_numpy_version}, PyTorch: {_torch_version}\n"
                    f"  解决: pip install \"numpy<2.0\"  或  pip install --upgrade torch"
                )}
            raise
        finally:
            if hasattr(self.model, 'return_viz'):
                self.model.return_viz = False

        pred_dx_val = pred_dx.item()
        pred_dy_val = pred_dy.item()

        result = {
            "pred_dx": pred_dx_val,
            "pred_dy": pred_dy_val,
        }

        if true_dx is not None and true_dy is not None:
            result["true_dx"] = true_dx
            result["true_dy"] = true_dy
            result["error_dx"] = pred_dx_val - true_dx
            result["error_dy"] = pred_dy_val - true_dy
            result["abs_error_dx"] = abs(pred_dx_val - true_dx)
            result["abs_error_dy"] = abs(pred_dy_val - true_dy)

        # 提取预测的角点坐标
        pred_corners = []
        for k in range(8):
            px = coords_x[0, k, 0].item()
            py = coords_y[0, k, 0].item()
            pred_corners.append((px, py))
        result["pred_corners"] = pred_corners

        # 存储图像和角点数据（供UI显示，不落盘）
        result['image'] = image
        result['outer_corners'] = outer_corners
        result['inner_corners'] = inner_corners
        result['patches_input'] = patches  # [8, 3, 32, 32] numpy

        # 轻量热力图供UI直接显示（[8,32,32]，约32KB）
        if viz_data is not None:
            result['heatmaps_np'] = viz_data['heatmaps'][0].cpu().numpy()
            result['viz_data'] = viz_data  # 完整中间结果，供 save_viz_output 使用
        elif heatmaps_out is not None:
            result['heatmaps_np'] = heatmaps_out[0].cpu().numpy()

        return result

    def save_viz_output(self, result, case_dir):
        """
        将单个测试用例的可视化数据保存到 case_dir 目录。

        保存内容：
          original_image.png, patches_input.png, heatmaps_8patches.png,
          prediction_overlay.png, result_summary.json
          含NAAM时额外保存：naam_features_before.png, naam_features_after.png,
          naam_weights.png, naam_weights.json
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
        except ImportError:
            return  # matplotlib未安装，静默跳过

        os.makedirs(case_dir, exist_ok=True)
        viz = result.get('viz_data')
        has_naam = viz.get('has_naam', False) if viz else False
        corner_names = ['外左上', '外右上', '外右下', '外左下',
                        '内左上', '内右上', '内右下', '内左下']

        image = result.get('image')

        # --- 1. 原始图像 ---
        if image is not None:
            cv2.imwrite(os.path.join(case_dir, 'original_image.png'), image)

        # --- 2. 热力图拼接（2行×4列，jet伪彩色）---
        hm_np = result.get('heatmaps_np')
        if hm_np is None and viz is not None:
            hm_np = viz['heatmaps'][0].cpu().numpy()
        if hm_np is not None:
            fig, axes = plt.subplots(2, 4, figsize=(12, 6))
            for i in range(8):
                ax = axes[i // 4][i % 4]
                hm_i = hm_np[i]
                hm_min, hm_max = hm_i.min(), hm_i.max()
                hm_norm = (hm_i - hm_min) / (hm_max - hm_min + 1e-8)
                ax.imshow(hm_norm, cmap='jet', interpolation='nearest')
                ax.set_title(corner_names[i], fontsize=10)
                ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(case_dir, 'heatmaps_8patches.png'), dpi=150)
            plt.close()

        # --- 3. 输入Patch拼接（2行×4列，灰度）---
        patches_np = result.get('patches_input')
        if patches_np is not None:
            fig, axes = plt.subplots(2, 4, figsize=(12, 6))
            for i in range(8):
                ax = axes[i // 4][i % 4]
                patch_display = patches_np[i, 0] * 0.5 + 0.5  # 反归一化到 [0,1]
                ax.imshow(patch_display, cmap='gray', vmin=0, vmax=1,
                          interpolation='nearest')
                ax.set_title(corner_names[i], fontsize=10)
                ax.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(case_dir, 'patches_input.png'), dpi=150)
            plt.close()

        # --- 4. 预测角点叠加图（放大4×，含连接线和图例）---
        if image is not None:
            SCALE = 4
            overlay_small = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            h_s, w_s = overlay_small.shape[:2]
            overlay = cv2.resize(overlay_small, (w_s * SCALE, h_s * SCALE),
                                 interpolation=cv2.INTER_NEAREST)

            true_pts = [(float(x), float(y))
                        for x, y in (list(result.get('outer_corners', []))
                                     + list(result.get('inner_corners', [])))]
            pred_pts = [(float(x), float(y))
                        for x, y in result.get('pred_corners', [])]

            # 每对真实-预测之间画灰色细线
            for (tx, ty), (px, py) in zip(true_pts, pred_pts):
                cv2.line(overlay,
                         (int(round(tx * SCALE)), int(round(ty * SCALE))),
                         (int(round(px * SCALE)), int(round(py * SCALE))),
                         (160, 160, 160), 1, cv2.LINE_AA)

            # 真实角点：绿色十字（外框大，内框小）
            for i, (x, y) in enumerate(true_pts):
                sz = 14 if i < 4 else 10
                cv2.drawMarker(overlay,
                               (int(round(x * SCALE)), int(round(y * SCALE))),
                               (0, 220, 0), cv2.MARKER_CROSS, sz, 2)

            # 预测角点：外框蓝圆，内框红圆
            for i, (x, y) in enumerate(pred_pts):
                color = (255, 80, 0) if i < 4 else (0, 80, 255)  # BGR: 橙/蓝
                cv2.circle(overlay,
                           (int(round(x * SCALE)), int(round(y * SCALE))),
                           5, color, 2)

            # 图例（右下角）
            lx, ly = overlay.shape[1] - 10, overlay.shape[0] - 10
            legend_items = [
                ((0, 220, 0),   cv2.MARKER_CROSS, "真实角点"),
                ((255, 80, 0),  None,              "预测-外框"),
                ((0, 80, 255),  None,              "预测-内框"),
            ]
            for j, (col, mk, txt) in enumerate(legend_items):
                y_leg = ly - j * 22
                if mk is not None:
                    cv2.drawMarker(overlay, (lx - 80, y_leg), col, mk, 12, 2)
                else:
                    cv2.circle(overlay, (lx - 80, y_leg), 5, col, 2)
                cv2.putText(overlay, txt, (lx - 68, y_leg + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

            cv2.imwrite(os.path.join(case_dir, 'prediction_overlay.png'), overlay)

        # --- 5. NAAM相关（仅含NAAM的模型）---
        if has_naam and viz is not None:
            feat_before = viz.get('features_before_naam')
            feat_after = viz.get('features_after_naam')
            if feat_before is not None:
                self._save_feature_grid(
                    feat_before.cpu().numpy(), case_dir,
                    'naam_features_before.png', '特征图 (NAAM前)'
                )
            if feat_after is not None:
                self._save_feature_grid(
                    feat_after.cpu().numpy(), case_dir,
                    'naam_features_after.png', '特征图 (NAAM后)'
                )
            naam_w = viz.get('naam_weights')
            if naam_w is not None:
                weights = naam_w[0].cpu().numpy()  # [C]，取第一个patch
                fig, ax = plt.subplots(figsize=(14, 4))
                colors = ['#2196F3' if w > 0.5 else '#F44336' for w in weights]
                ax.bar(range(len(weights)), weights, color=colors, width=0.8)
                ax.set_xlabel('通道索引')
                ax.set_ylabel('注意力权重')
                ax.set_title('NAAM 通道注意力权重 (蓝>0.5=保留, 红<0.5=抑制)')
                ax.set_xlim(-1, len(weights))
                ax.set_ylim(0, 1)
                ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
                plt.tight_layout()
                plt.savefig(os.path.join(case_dir, 'naam_weights.png'), dpi=150)
                plt.close()

                weights_data = {
                    'weights': weights.tolist(),
                    'mean': float(weights.mean()),
                    'std': float(weights.std()),
                    'min_channel': int(weights.argmin()),
                    'max_channel': int(weights.argmax()),
                    'suppressed_count': int((weights < 0.3).sum()),
                    'enhanced_count': int((weights > 0.7).sum()),
                }
                with open(os.path.join(case_dir, 'naam_weights.json'), 'w',
                          encoding='utf-8') as f:
                    json.dump(weights_data, f, indent=2)

        # --- 6. 数值结果汇总 ---
        summary = {
            'pred_dx': result.get('pred_dx'),
            'pred_dy': result.get('pred_dy'),
            'true_dx': result.get('true_dx'),
            'true_dy': result.get('true_dy'),
            'error_dx': result.get('error_dx'),
            'error_dy': result.get('error_dy'),
            'has_naam': has_naam,
        }
        with open(os.path.join(case_dir, 'result_summary.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    def _save_feature_grid(self, feat_np, case_dir, filename, title):
        """
        对 batch*8 个patch各选激活最强的通道，2×4拼接保存。

        feat_np: [batch*8, C, H, W] numpy
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        corner_names = ['外左上', '外右上', '外右下', '外左下',
                        '内左上', '内右上', '内右下', '内左下']
        num_patches = min(8, feat_np.shape[0])
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        fig.suptitle(title, fontsize=12)
        for i in range(8):
            ax = axes[i // 4][i % 4]
            if i < num_patches:
                patch_feat = feat_np[i]  # [C, H, W]
                best_ch = int(patch_feat.mean(axis=(1, 2)).argmax())
                feat_img = patch_feat[best_ch]
                f_min, f_max = feat_img.min(), feat_img.max()
                feat_norm = (feat_img - f_min) / (f_max - f_min + 1e-8)
                ax.imshow(feat_norm, cmap='viridis', interpolation='nearest')
                ax.set_title(f'{corner_names[i]}\nch{best_ch}', fontsize=9)
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(case_dir, filename), dpi=150)
        plt.close()

    def test_batch(self, data_dir, progress_callback=None):
        """
        批量测试指定目录下的所有已生成图像。

        参数：
            data_dir:          包含images/和metadata.json的目录
            progress_callback: 进度回调 callback(current, total)

        返回：
            results: 测试结果列表
            summary: 汇总统计字典
        """
        import cv2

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
                results.append({"filename": sample["filename"], "error": "图片文件不存在"})
                continue

            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                results.append({"filename": sample["filename"], "error": "图片读取失败"})
                continue

            outer_corners = [tuple(c) for c in sample["outer_corners"]]
            inner_corners = [tuple(c) for c in sample["inner_corners"]]
            true_dx = sample["true_shift_x"]
            true_dy = sample["true_shift_y"]

            result = self.test_single(image, outer_corners, inner_corners,
                                      true_dx, true_dy)
            result["filename"] = sample["filename"]

            # 可视化输出（磁盘保存，保存后释放大型张量）
            if self.enable_viz_output and self.viz_output_dir \
                    and 'viz_data' in result:
                fname_no_ext = os.path.splitext(sample["filename"])[0]
                case_dir = os.path.join(
                    self.viz_output_dir, f"{i+1:04d}_{fname_no_ext}"
                )
                try:
                    self.save_viz_output(result, case_dir)
                except Exception:
                    pass
                result.pop('viz_data', None)  # 释放大型张量，保留轻量数据

            results.append(result)

            if "abs_error_dx" in result:
                abs_errors_x.append(result["abs_error_dx"])
                abs_errors_y.append(result["abs_error_dy"])

            if progress_callback:
                progress_callback(i + 1, len(samples))

        # 汇总统计
        summary = {"total": len(samples), "tested": len(results)}
        if abs_errors_x:
            summary["MAE_X"] = float(np.mean(abs_errors_x))
            summary["MAE_Y"] = float(np.mean(abs_errors_y))
            summary["RMSE_X"] = float(np.sqrt(np.mean(np.array(abs_errors_x) ** 2)))
            summary["RMSE_Y"] = float(np.sqrt(np.mean(np.array(abs_errors_y) ** 2)))
            summary["MAX_X"] = float(np.max(abs_errors_x))
            summary["MAX_Y"] = float(np.max(abs_errors_y))

        return results, summary

    def save_test_log(self, results, summary, log_dir):
        """保存测试日志到文件"""
        os.makedirs(log_dir, exist_ok=True)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        log_path = os.path.join(log_dir, f"test_log_{timestamp}.txt")

        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"套刻偏差测量模型测试日志\n")
            f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"模型: {self.model_path}\n")
            f.write(f"{'=' * 80}\n\n")

            # 汇总
            f.write("【汇总统计】\n")
            for k, v in summary.items():
                if isinstance(v, float):
                    f.write(f"  {k}: {v:.6f}\n")
                else:
                    f.write(f"  {k}: {v}\n")
            f.write(f"\n{'=' * 80}\n\n")

            # 详细结果
            f.write("【详细结果】\n")
            f.write(f"{'文件名':^25} | {'真实dx':^10} | {'真实dy':^10} | "
                    f"{'预测dx':^10} | {'预测dy':^10} | {'误差dx':^10} | {'误差dy':^10}\n")
            f.write("-" * 100 + "\n")

            for r in results:
                if "error" in r and isinstance(r.get("error"), str):
                    f.write(f"{r.get('filename', '?'):^25} | 错误: {r['error']}\n")
                else:
                    f.write(f"{r.get('filename', '?'):^25} | "
                            f"{r.get('true_dx', 0):^10.4f} | {r.get('true_dy', 0):^10.4f} | "
                            f"{r.get('pred_dx', 0):^10.4f} | {r.get('pred_dy', 0):^10.4f} | "
                            f"{r.get('error_dx', 0):^10.4f} | {r.get('error_dy', 0):^10.4f}\n")

        return log_path

    # ==================================================================
    #  从CSV参数表导入测试（内存中生成图像，不落盘）
    # ==================================================================

    def test_batch_from_csv(self, csv_path, progress_callback=None,
                           save_images_dir=None):
        """
        从CSV参数表读取参数，在内存中生成图像，直接推理得到结果。

        流程：读CSV → 逐行重建config → generate_single → test_single
        图像默认不保存到磁盘，节省IO开销。

        参数：
            csv_path:          CSV文件路径
            progress_callback: 进度回调 callback(current, total)
            save_images_dir:   若不为None，将每个测试用例的图片保存到此目录

        返回：
            results:  测试结果列表（每个元素包含filename、true/pred/error等）
            summary:  汇总统计字典
        """
        import csv
        from engine.overlay_generator import OverlayImageGenerator

        generator = OverlayImageGenerator()

        # ---- 读取CSV ----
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
        error_log = []  # 记录有问题的行

        total = len(rows)
        for i, row in enumerate(rows):
            filename = row.get("filename", f"row_{i + 1}")

            try:
                # ---- 从CSV行重建config字典 ----
                config = self._csv_row_to_config(row)
            except Exception as e:
                error_msg = f"参数解析失败: {e}"
                results.append({"filename": filename, "error": error_msg})
                error_log.append({"filename": filename, "error": error_msg})
                if progress_callback:
                    progress_callback(i + 1, total)
                continue

            try:
                # ---- 在内存中生成图像 ----
                image, outer_corners, inner_corners, full_config = \
                    generator.generate_single(config)
            except Exception as e:
                error_msg = f"图像生成失败: {e}"
                results.append({"filename": filename, "error": error_msg})
                error_log.append({"filename": filename, "error": error_msg})
                if progress_callback:
                    progress_callback(i + 1, total)
                continue

            # ---- 保存图片（若启用） ----
            if save_images_dir:
                try:
                    import cv2
                    img_name = self._build_image_filename(i + 1, full_config)
                    img_path = os.path.join(save_images_dir, img_name)
                    cv2.imwrite(img_path, image)
                except Exception:
                    pass  # 图片保存失败不影响测试流程

            # ---- 推理 ----
            true_dx = float(config.get('shift_x', 0))
            true_dy = float(config.get('shift_y', 0))

            result = self.test_single(image, outer_corners, inner_corners,
                                       true_dx, true_dy)
            result["filename"] = filename

            # 可视化输出（磁盘保存，保存后释放大型张量）
            if self.enable_viz_output and self.viz_output_dir \
                    and 'viz_data' in result:
                fname_no_ext = os.path.splitext(filename)[0]
                case_dir = os.path.join(
                    self.viz_output_dir, f"{i+1:04d}_{fname_no_ext}"
                )
                try:
                    self.save_viz_output(result, case_dir)
                except Exception:
                    pass
                result.pop('viz_data', None)  # 释放大型张量，保留轻量数据

            results.append(result)

            if "abs_error_dx" in result:
                abs_errors_x.append(result["abs_error_dx"])
                abs_errors_y.append(result["abs_error_dy"])

            if progress_callback:
                progress_callback(i + 1, total)

        # ---- 汇总统计 ----
        summary = {
            "total": total,
            "tested": len([r for r in results if "error" not in r]),
            "errors": len(error_log),
            "source": csv_path,
        }
        if abs_errors_x:
            summary["MAE_X"] = float(np.mean(abs_errors_x))
            summary["MAE_Y"] = float(np.mean(abs_errors_y))
            summary["RMSE_X"] = float(np.sqrt(np.mean(np.array(abs_errors_x) ** 2)))
            summary["RMSE_Y"] = float(np.sqrt(np.mean(np.array(abs_errors_y) ** 2)))
            summary["MAX_X"] = float(np.max(abs_errors_x))
            summary["MAX_Y"] = float(np.max(abs_errors_y))

        # 记录错误日志
        if error_log:
            try:
                from engine.error_logger import log_message
                for entry in error_log[:20]:  # 最多记录20条
                    log_message(
                        f"CSV导入测试错误 [{entry['filename']}]: {entry['error']}",
                        level="WARN"
                    )
            except Exception:
                pass

        return results, summary

    @staticmethod
    def check_param_ranges(config) -> list:
        """
        检查 config 中的参数是否超出训练集范围。
        返回超出范围的警告字符串列表，空列表表示全部在范围内。
        """
        try:
            from OverlayDataset import TRAINING_MAX_RANGES
        except ImportError:
            return []

        warnings_out = []
        max_checks = [
            ('read_noise_std',     TRAINING_MAX_RANGES.get('read_noise_std')),
            ('blur_sigma_x',       TRAINING_MAX_RANGES.get('blur_sigma_x')),
            ('blur_sigma_y',       TRAINING_MAX_RANGES.get('blur_sigma_y')),
            ('inner_defocus_sigma',TRAINING_MAX_RANGES.get('inner_defocus_sigma')),
            ('outer_defocus_sigma',TRAINING_MAX_RANGES.get('outer_defocus_sigma')),
            ('rotation_deg',       TRAINING_MAX_RANGES.get('rotation_deg')),
            ('base_psf_sigma',     TRAINING_MAX_RANGES.get('base_psf_sigma')),
            ('vignette_strength',  TRAINING_MAX_RANGES.get('vignette_strength')),
        ]
        for key, max_val in max_checks:
            if max_val is None:
                continue
            val = config.get(key)
            if val is not None and abs(float(val)) > max_val:
                warnings_out.append(
                    f"{key}={float(val):.2f} (训练范围≤{max_val})"
                )

        gain = config.get('photon_gain')
        if gain is not None:
            gain = float(gain)
            g_min = TRAINING_MAX_RANGES.get('photon_gain_min', 0.3)
            g_max = TRAINING_MAX_RANGES.get('photon_gain_max', 2.5)
            if gain < g_min:
                warnings_out.append(f"photon_gain={gain:.2f} (训练范围≥{g_min})")
            elif gain > g_max:
                warnings_out.append(f"photon_gain={gain:.2f} (训练范围≤{g_max})")

        return warnings_out

    @staticmethod
    def _csv_row_to_config(row):
        """
        将CSV的一行数据转换为generate_single所需的config字典。

        对bool型字段（True/False字符串）做正确解析。
        对数值型字段做float/int转换。
        """
        config = {}

        def parse_bool(val):
            """解析CSV中的布尔值（可能是 'True'/'False' 字符串）"""
            if isinstance(val, bool):
                return val
            s = str(val).strip().lower()
            return s in ('true', '1', 'yes')

        def parse_float(val, default=0.0):
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        def parse_int(val, default=0):
            try:
                return int(float(val))
            except (ValueError, TypeError):
                return default

        # 几何参数
        config['image_size'] = parse_int(row.get('image_size'), 128)
        config['outer_half'] = parse_int(row.get('outer_half'), 40)
        config['inner_half'] = parse_int(row.get('inner_half'), 20)
        config['shift_x'] = parse_float(row.get('shift_x'), 0.0)
        config['shift_y'] = parse_float(row.get('shift_y'), 0.0)
        config['rotation_deg'] = parse_float(row.get('rotation_deg'), 0.0)
        config['supersample'] = parse_int(row.get('supersample'), 30)

        # 基础光学PSF
        config['enable_base_psf'] = parse_bool(row.get('enable_base_psf', 'True'))
        config['base_psf_sigma'] = parse_float(row.get('base_psf_sigma'), 0.6)

        # 层间对比度
        config['enable_layer_contrast'] = parse_bool(row.get('enable_layer_contrast', 'True'))
        config['bg_gray'] = parse_int(row.get('bg_gray'), 200)
        config['outer_contrast'] = parse_int(row.get('outer_contrast'), 100)
        config['inner_contrast'] = parse_int(row.get('inner_contrast'), 40)

        # 层间离焦
        config['enable_layer_defocus'] = parse_bool(row.get('enable_layer_defocus', 'False'))
        config['outer_defocus_sigma'] = parse_float(row.get('outer_defocus_sigma'), 0.3)
        config['inner_defocus_sigma'] = parse_float(row.get('inner_defocus_sigma'), 1.5)
        config['defocus_spatial_variation'] = parse_bool(row.get('defocus_spatial_variation', 'False'))
        config['defocus_gradient_strength'] = parse_float(row.get('defocus_gradient_strength'), 0.0)

        # 非对称光学模糊
        config['enable_asymmetric_blur'] = parse_bool(row.get('enable_asymmetric_blur', 'False'))
        config['blur_sigma_x'] = parse_float(row.get('blur_sigma_x'), 0.8)
        config['blur_sigma_y'] = parse_float(row.get('blur_sigma_y'), 1.5)
        config['blur_theta'] = parse_float(row.get('blur_theta'), 0.0)
        config['blur_spatial_variation'] = parse_bool(row.get('blur_spatial_variation', 'False'))
        config['blur_gradient_direction'] = str(row.get('blur_gradient_direction', 'X')).strip()
        config['blur_gradient_strength'] = parse_float(row.get('blur_gradient_strength'), 0.5)

        # 照明不均匀
        config['enable_vignetting'] = parse_bool(row.get('enable_vignetting', 'False'))
        config['vignette_strength'] = parse_float(row.get('vignette_strength'), 0.15)
        config['vignette_center_x'] = parse_float(row.get('vignette_center_x'), 0.0)
        config['vignette_center_y'] = parse_float(row.get('vignette_center_y'), 0.0)

        # CCD噪声
        config['enable_sensor_noise'] = parse_bool(row.get('enable_sensor_noise', 'False'))
        config['photon_gain'] = parse_float(row.get('photon_gain'), 1.0)
        config['read_noise_std'] = parse_float(row.get('read_noise_std'), 5.0)

        return config

    @staticmethod
    def _build_image_filename(index, config):
        """根据核心参数构建图片文件名。"""
        sx = config.get('shift_x', 0)
        sy = config.get('shift_y', 0)
        parts = [f"row_{index:03d}", f"sx{sx:.2f}", f"sy{sy:.2f}"]

        if config.get('enable_base_psf', True):
            psf_s = config.get('base_psf_sigma', 0.6)
            parts.append(f"psf{psf_s:.2f}")

        degradation_tags = []
        if config.get('enable_asymmetric_blur', False):
            bsx = config.get('blur_sigma_x', 0)
            bsy = config.get('blur_sigma_y', 0)
            degradation_tags.append(f"blur{bsx:.1f}x{bsy:.1f}")
        if config.get('enable_layer_defocus', False):
            degradation_tags.append("defocus")
        if config.get('enable_sensor_noise', False):
            rn = config.get('read_noise_std', 0)
            degradation_tags.append(f"noise{rn:.1f}")
        if config.get('enable_vignetting', False):
            degradation_tags.append("vign")
        if config.get('enable_layer_contrast', False):
            oc = config.get('outer_contrast', 100)
            ic = config.get('inner_contrast', 40)
            degradation_tags.append(f"ctr{oc}-{ic}")

        if degradation_tags:
            parts.extend(degradation_tags)

        return "_".join(parts) + ".png"

    @staticmethod
    def save_test_csv(results, summary, save_path, threshold=0.1):
        """将测试结果导出为CSV文件。"""
        import csv

        total_count = len(results)
        valid_results = [r for r in results if "error" not in r
                         or not isinstance(r.get("error"), str)]
        exceed_count = 0
        for r in valid_results:
            abs_ex = abs(r.get('error_dx', 0))
            abs_ey = abs(r.get('error_dy', 0))
            if abs_ex > threshold or abs_ey > threshold:
                exceed_count += 1
        pass_count = len(valid_results) - exceed_count
        pass_rate = (pass_count / len(valid_results) * 100) if valid_results else 0

        with open(save_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "文件名", "真实dx", "真实dy", "预测dx", "预测dy",
                "误差dx", "误差dy"
            ])
            for r in results:
                if "error" in r and isinstance(r.get("error"), str):
                    writer.writerow([
                        r.get("filename", "?"), "错误", r["error"],
                        "", "", "", ""
                    ])
                else:
                    writer.writerow([
                        r.get("filename", "?"),
                        f"{r.get('true_dx', 0):.6f}",
                        f"{r.get('true_dy', 0):.6f}",
                        f"{r.get('pred_dx', 0):.6f}",
                        f"{r.get('pred_dy', 0):.6f}",
                        f"{r.get('error_dx', 0):.6f}",
                        f"{r.get('error_dy', 0):.6f}",
                    ])

            writer.writerow([])
            writer.writerow(["统计项", "数值"])
            writer.writerow(["总测试条数", total_count])
            writer.writerow(["成功条数", len(valid_results)])
            writer.writerow(["失败条数", total_count - len(valid_results)])
            writer.writerow(["误差阈值", f"{threshold:.4f}"])
            writer.writerow(["超出阈值条数", exceed_count])
            writer.writerow(["通过率", f"{pass_rate:.2f}%"])
            writer.writerow(["MAE_X", f"{summary.get('MAE_X', 0):.6f}"])
            writer.writerow(["MAE_Y", f"{summary.get('MAE_Y', 0):.6f}"])
            writer.writerow(["RMSE_X", f"{summary.get('RMSE_X', 0):.6f}"])
            writer.writerow(["RMSE_Y", f"{summary.get('RMSE_Y', 0):.6f}"])
            writer.writerow(["MAX_X", f"{summary.get('MAX_X', 0):.6f}"])
            writer.writerow(["MAX_Y", f"{summary.get('MAX_Y', 0):.6f}"])

        return save_path