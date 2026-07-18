#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
"""
gs_utils/general_utils.py — 3D Gaussian Splatting 通用数学工具（源自 GRAPHDECO/Inria）。

主要功能:
  - sigmoid 反函数、指数学习率调度
  - 四元数 → 旋转矩阵、缩放-旋转合成、对称协方差压平

被调用方:
  - models/gaussian_model.py（inverse_sigmoid / get_expon_lr_func / build_rotation）
  - models/gaussian_utils.py（build_rotation）
"""

import torch
import numpy as np


def inverse_sigmoid(x):
    """
    sigmoid 的反函数：logit(x) = log(x / (1-x))。

    调用方:
        GaussianModel 初始化 intensity / 相关参数时（若使用）
    """
    return torch.log(x/(1-x))


def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    构造连续指数衰减学习率函数（来自 Plenoxels / JaxNeRF 风格）。

    Returns:
        helper(step) -> float 学习率

    调用方:
        GaussianModel.training_setup（xyz 位置学习率调度）
    """

    def helper(step):
        """按全局 step 返回当前学习率。调用方: GaussianModel.update_learning_rate。"""
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper


def strip_lowerdiag(L):
    """
    将下三角/协方差矩阵压成 6 维向量 [L00, L01, L02, L11, L12, L22]。

    调用方:
        strip_symmetric
    """
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty


def strip_symmetric(sym):
    """
    对称协方差 → 6 维紧凑表示。

    调用方:
        经典 3DGS densify 路径；本仓库 LUNA16 predictor 主路径通常不直接调用
    """
    return strip_lowerdiag(sym)


def build_rotation(r):
    """
    单位四元数 [N,4]=(w,x,y,z) → 旋转矩阵 [N,3,3]。

    调用方:
        build_scaling_rotation、gaussian_utils.build_inv_covariance、GaussianModel
    """
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def build_scaling_rotation(s, r):
    """
    由缩放向量与四元数构造 L = R @ diag(s)，用于协方差分解。

    调用方:
        经典 3DGS get_covariance 路径；本仓库主路径多用 build_inv_covariance
    """
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    R = build_rotation(r)

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L
