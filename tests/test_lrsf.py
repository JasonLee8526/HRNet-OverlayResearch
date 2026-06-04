"""
tests/test_lrsf.py
验证 OverlayHRNet._compute_coordinates_lrsf 在完美高斯热图上的定位精度。

运行方式（在项目根目录下）：
    python tests/test_lrsf.py

验收标准：误差 < 0.05 像素。
"""

import sys
import os

# 确保能找到项目根目录下的模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from HRNetV2 import hrnet8
from OverlayHRNet import OverlayHRNet


def test_lrsf_perfect_gaussian():
    H = 32
    y_center, x_center = 16.3, 15.5   # 期望的亚像素峰值（patch 局部坐标）
    sigma = 2.0
    tl_x, tl_y = 8, 8                 # patch 左上角在全图中的坐标

    # 构造完美高斯热图（logit 形式，LRSF 内部会先 softplus）
    y, x = torch.meshgrid(
        torch.arange(H).float(),
        torch.arange(H).float(),
        indexing="ij",
    )
    gauss = torch.exp(-((x - x_center) ** 2 + (y - y_center) ** 2) / (2 * sigma ** 2))
    heatmap_logit = torch.log(gauss + 1e-6)
    heatmap = heatmap_logit.unsqueeze(0).unsqueeze(0)  # [1, 1, 32, 32]

    # indexX: [batch, 32, K]  indexY: [batch, K, 32]
    indexX = torch.arange(tl_x, tl_x + H).float().unsqueeze(0).unsqueeze(2)  # [1, 32, 1]
    indexY = torch.arange(tl_y, tl_y + H).float().unsqueeze(0).unsqueeze(0)  # [1, 1, 32]

    backbone = hrnet8(pretrained=False)
    model = OverlayHRNet(backbone, return_lrsf=False)
    model.eval()

    with torch.no_grad():
        coords_x, coords_y = model._compute_coordinates_lrsf(heatmap, indexX, indexY)

    pred_x = coords_x[0, 0, 0].item()
    pred_y = coords_y[0, 0, 0].item()
    exp_x  = tl_x + x_center   # 23.5
    exp_y  = tl_y + y_center   # 24.3

    err_x = abs(pred_x - exp_x)
    err_y = abs(pred_y - exp_y)

    print(f"LRSF 预测: ({pred_x:.4f}, {pred_y:.4f})")
    print(f"期望值:   ({exp_x:.4f}, {exp_y:.4f})")
    print(f"误差:     ({err_x:.4f}, {err_y:.4f})")

    if err_x < 0.05 and err_y < 0.05:
        print("✓ PASS — 误差 < 0.05 像素")
        return True
    else:
        print("✗ FAIL — 误差超标，请检查 _compute_coordinates_lrsf 实现")
        return False


def test_lrsf_batch():
    """验证 batch 和多 keypoint 维度下 LRSF 输出形状正确。"""
    H = 32
    batch, K = 3, 8

    heatmap = torch.randn(batch, K, H, H)
    indexX = torch.arange(0, H).float().unsqueeze(0).unsqueeze(2).expand(batch, H, K)
    indexY = torch.arange(0, H).float().unsqueeze(0).unsqueeze(0).expand(batch, K, H)

    backbone = hrnet8(pretrained=False)
    model = OverlayHRNet(backbone, return_lrsf=False)
    model.eval()

    with torch.no_grad():
        coords_x, coords_y = model._compute_coordinates_lrsf(heatmap, indexX, indexY)

    assert coords_x.shape == (batch, K, 1), f"coords_x shape error: {coords_x.shape}"
    assert coords_y.shape == (batch, K, 1), f"coords_y shape error: {coords_y.shape}"
    print(f"✓ PASS — batch={batch} K={K} 输出形状正确: {coords_x.shape}")
    return True


def _make_model(return_lrsf):
    """创建模型并设置 backbone.Istrain=False，避免 DropBlock 属性缺失报错。"""
    backbone = hrnet8(pretrained=False)
    model = OverlayHRNet(backbone, return_lrsf=return_lrsf)
    model.eval()
    model.backbone.__setattr__("Istrain", False)
    return model


def _make_inputs(batch, K, H):
    patches = torch.randn(batch, K, 3, H, H)
    indexX  = torch.arange(0, H).float().unsqueeze(0).unsqueeze(2).expand(batch, H, K)
    indexY  = torch.arange(0, H).float().unsqueeze(0).unsqueeze(0).expand(batch, K, H)
    return patches, indexX, indexY


def test_forward_returns_7():
    """验证 return_lrsf=True 时 forward 返回 7 个值。"""
    model = _make_model(return_lrsf=True)
    patches, indexX, indexY = _make_inputs(batch=2, K=8, H=32)

    with torch.no_grad():
        outputs = model(patches, indexX, indexY)

    assert len(outputs) == 7, f"期望7个返回值，实际得到 {len(outputs)}"
    print(f"✓ PASS — return_lrsf=True 返回 {len(outputs)} 个值")
    return True


def test_forward_returns_5():
    """验证 return_lrsf=False 时 forward 返回 5 个值（向后兼容）。"""
    model = _make_model(return_lrsf=False)
    patches, indexX, indexY = _make_inputs(batch=2, K=8, H=32)

    with torch.no_grad():
        outputs = model(patches, indexX, indexY)

    assert len(outputs) == 5, f"期望5个返回值，实际得到 {len(outputs)}"
    print(f"✓ PASS — return_lrsf=False 返回 {len(outputs)} 个值（向后兼容）")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("  LRSF 单元测试")
    print("=" * 60)

    results = []

    print("\n[1/4] 完美高斯热图定位精度测试")
    results.append(test_lrsf_perfect_gaussian())

    print("\n[2/4] batch + 多 keypoint 输出形状测试")
    results.append(test_lrsf_batch())

    print("\n[3/4] forward return_lrsf=True 返回值数量测试")
    results.append(test_forward_returns_7())

    print("\n[4/4] forward return_lrsf=False 向后兼容测试")
    results.append(test_forward_returns_5())

    print("\n" + "=" * 60)
    passed = sum(results)
    total  = len(results)
    print(f"  结果: {passed}/{total} 通过")
    if passed == total:
        print("  全部通过 ✓")
    else:
        print("  存在失败项，请检查上方输出 ✗")
        sys.exit(1)
