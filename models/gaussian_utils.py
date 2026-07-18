"""
models/gaussian_utils.py — Gaussian 参数激活与逆协方差构造。

主要功能:
  - 对网络输出的 raw Gaussian 参数做 sigmoid / exp / normalize
  - 由 scaling、rotation 构造 3×3 逆协方差，供 CUDA intensity 合成

被调用方:
  - models/gaussian_model.py（voxelize / compute_intensity 路径）
  - train_predictor.py 经 GaussianModel.voxelize 间接使用
"""

import torch
import torch.nn.functional as F
from gs_utils.general_utils import build_rotation


def build_inv_covariance(scaling, rotation):
    """
    由各向异性缩放与四元数旋转构建 3D 逆协方差矩阵 Σ^{-1}。

    Args:
        scaling: [N, 3]，已激活（正值）
        rotation: [N, 4]，单位四元数

    Returns:
        [N, 3, 3] 逆协方差

    调用方:
        GaussianModel.voxelize（经 pack 后的参数路径）
    """
    scaling_inv_squared = 1.0 / (scaling ** 2 + 1e-8)
    s_inv = torch.diag_embed(scaling_inv_squared)
    r = build_rotation(rotation)
    return torch.matmul(r, torch.matmul(s_inv, r.transpose(1, 2)))


def pack_gaussian_tensors(xyz, intensity, scaling, rotation):
    """
    对网络预测的 raw Gaussian 参数施加激活，得到 voxelize 可用张量。

    激活: intensity←sigmoid, scaling←exp, rotation←L2 normalize；xyz 不变。

    调用方:
        GaussianModel.voxelize
    """
    intensity = torch.sigmoid(intensity)
    scaling = torch.exp(scaling)
    rotation = F.normalize(rotation, dim=-1)
    return xyz, intensity, scaling, rotation
