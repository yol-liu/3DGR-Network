"""
data.py — 3D 体素网格坐标工具。

主要功能:
  - 生成与体积尺寸对齐的归一化采样网格 [z, y, x] ∈ [0, 1]^3，
    供 Gaussian voxelize / 网络前向使用。

被调用方:
  - datasets/ct_recon_dataset.py（构造每个样本的 grid）
  - scripts/precompute_projections.py（预计算时附带保存 grid）
  - infer_ct_recon.py（推理时构造 grid）
"""

import torch


def create_grid_3d(c, h, w):
    """
    生成归一化 3D 坐标网格，布局与体积 [D, H, W] = [z, y, x] 一致。

    Args:
        c: Z 方向体素数（深度）
        h: Y 方向体素数（高）
        w: X 方向体素数（宽）

    Returns:
        Tensor [c, h, w, 3]，最后一维为 (z, y, x)，取值范围 [0, 1]。

    调用方:
        CTReconDataset.__getitem__、precompute_one、infer_ct_recon.load_precomputed_or_build
    """
    grid_z, grid_y, grid_x = torch.meshgrid(
        [torch.linspace(0, 1, steps=c),
         torch.linspace(0, 1, steps=h),
         torch.linspace(0, 1, steps=w)],
        indexing='ij',
    )
    grid = torch.stack([grid_z, grid_y, grid_x], dim=-1)
    return grid
