"""Gaussian voxelize 预处理：参数激活与逆协方差。"""

import torch
import torch.nn.functional as F
from gs_utils.general_utils import build_rotation


def build_inv_covariance(scaling, rotation):
    """由 scaling 与 rotation 构建 3D 逆协方差矩阵，供 intensity 合成使用。"""
    scaling_inv_squared = 1.0 / (scaling ** 2 + 1e-8)
    s_inv = torch.diag_embed(scaling_inv_squared)
    r = build_rotation(rotation)
    return torch.matmul(r, torch.matmul(s_inv, r.transpose(1, 2)))


def pack_gaussian_tensors(xyz, intensity, scaling, rotation):
    """对 Gaussian 参数施加激活函数，得到可用于 voxelize 的张量。"""
    intensity = torch.sigmoid(intensity)
    scaling = torch.exp(scaling)
    rotation = F.normalize(rotation, dim=-1)
    return xyz, intensity, scaling, rotation
