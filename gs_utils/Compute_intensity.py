"""
gs_utils/Compute_intensity.py — 3D Gaussian → 体素强度场的可微 CUDA 算子封装。

主要功能:
  - 启动时 JIT 编译 discretize_grid.cu 为 compute_intensity_cuda 扩展
  - 提供 autograd.Function，前向/反向调用 CUDA kernel

被调用方:
  - models/gaussian_model.py（GaussianModel.compute_intensity / voxelize）
  - 经 train_predictor.predict_volumes → voxelize 进入训练图
"""

import os
import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load


_cu_dir = os.path.dirname(os.path.abspath(__file__))
# 模块 import 时编译/加载 CUDA 扩展（耗时；勿多进程并发）
compute_intensity_cuda = load(
    name='compute_intensity_cuda',
    sources=[os.path.join(_cu_dir, 'discretize_grid.cu')],
    extra_cflags=['-O3'],
    extra_cuda_cflags=['-O3']
)


class IntensityComputation(Function):
    """
    可微强度合成：将各向异性 3D Gaussian 溅射到规则网格。

    主要静态方法:
      forward: CUDA 前向，写出 intensity_grid
      backward: CUDA 反向，回传中心/强度/逆协方差梯度

    调用方:
      compute_intensity() → IntensityComputation.apply(...)
    """

    @staticmethod
    def forward(ctx, gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid):
        """
        CUDA 前向：累加 Gaussian 对网格点的强度贡献。

        调用方: autograd 在 IntensityComputation.apply 时触发
        """
        ctx.save_for_backward(gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid)

        # Call the forward CUDA function
        intensity_grid = compute_intensity_cuda.compute_intensity(
            gaussian_centers,
            grid_points,
            intensities,
            inv_covariances,
            scalings,
            intensity_grid
        )

        return intensity_grid

    @staticmethod
    def backward(ctx, grad_output):
        """
        CUDA 反向：对 centers / intensities / inv_covariances 求梯度。
        grid_points、scalings 不回传梯度（对应位置返回 None）。

        调用方: loss.backward() 时由 autograd 触发
        """
        gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid = ctx.saved_tensors

        # Call the backward CUDA function
        grad_gaussian_centers, grad_intensities, grad_inv_covariances, grad_intensity_grid = compute_intensity_cuda.compute_intensity_backward(
            grad_output,
            gaussian_centers,
            grid_points,
            intensities,
            inv_covariances,
            scalings,
            intensity_grid
        )

        return grad_gaussian_centers, None, grad_intensities, grad_inv_covariances, None, grad_intensity_grid


def compute_intensity(gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid):
    """
    对外 API：调用 IntensityComputation.apply 完成可微 voxelize。

    调用方:
        GaussianModel.compute_intensity
    """
    return IntensityComputation.apply(gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid)
