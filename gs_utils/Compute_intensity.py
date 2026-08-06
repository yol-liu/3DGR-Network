"""CUDA 加速的 3D Gaussian 强度栅格化。

通过 JIT 编译 ``discretize_grid.cu``，将各 Gaussian 在规则网格上
累加强度，并提供可微分的 ``IntensityComputation`` autograd 函数。
"""

import os
import torch
from torch.autograd import Function
from torch.utils.cpp_extension import load


_cu_dir = os.path.dirname(os.path.abspath(__file__))
compute_intensity_cuda = load(
    name='compute_intensity_cuda',
    sources=[os.path.join(_cu_dir, 'discretize_grid.cu')],
    extra_cflags=['-O3'],
    extra_cuda_cflags=['-O3']
)


class IntensityComputation(Function):
    """将 Gaussian 参数离散化到强度网格的可微分 CUDA 算子。"""

    @staticmethod
    def forward(ctx, gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid):
        """前向：在 ``intensity_grid`` 上累加各 Gaussian 贡献。

        Args:
            gaussian_centers: Gaussian 中心坐标。
            grid_points: 规则网格点坐标。
            intensities: Gaussian 强度。
            inv_covariances: 逆协方差矩阵。
            scalings: 各向异性缩放。
            intensity_grid: 输出/累加强度网格（原地更新）。

        Returns:
            torch.Tensor: 更新后的强度网格。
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
        """反向：对中心、强度、逆协方差与强度网格求梯度。

        Args:
            grad_output: 强度网格上的上游梯度。

        Returns:
            tuple: 与 ``forward`` 参数对应的梯度；``grid_points`` 与
                ``scalings`` 无梯度，返回 ``None``。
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
    """将 Gaussian 强度离散化到网格（``IntensityComputation.apply`` 封装）。

    Args:
        gaussian_centers: Gaussian 中心坐标。
        grid_points: 规则网格点坐标。
        intensities: Gaussian 强度。
        inv_covariances: 逆协方差矩阵。
        scalings: 各向异性缩放。
        intensity_grid: 输出强度网格。

    Returns:
        torch.Tensor: 累加后的强度网格。
    """
    return IntensityComputation.apply(gaussian_centers, grid_points, intensities, inv_covariances, scalings, intensity_grid)
