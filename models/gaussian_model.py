"""
3D Gaussian 体素模型：参数管理、密化/剪枝与可微体素化。

主要功能：
  - 存储/激活 xyz、强度、尺度、旋转等 Gaussian 参数
  - 从 FBP 梯度采样初始化 Gaussian 点云（传统 3DGR 路径）
  - 在 3D 网格上累加 Gaussian 强度（grid_sample / voxelize）
  - 训练期 densify/prune 与优化器状态管理

被调用方：
  - train_predictor.py（GaussianModel.voxelize 将预测参数体素化为重建体）
  - infer_ct_recon.py（GaussianModel.voxelize 推理重建）
"""
import torch
import numpy as np
from gs_utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from plyfile import PlyData, PlyElement
# from simple_knn._C import distCUDA2
from gs_utils.general_utils import strip_symmetric, build_scaling_rotation, build_rotation
import time
import torch.nn.functional as F

import sys

from gs_utils.Compute_intensity import compute_intensity
from models.gaussian_utils import build_inv_covariance, pack_gaussian_tensors


class GaussianModel:
    """
    3D Gaussian 场景表示，用于 CT 体素重建。

    主要属性（nn.Parameter）:
      - _xyz: 归一化中心坐标 [N, 3]
      - _scaling: log 尺度 [N, 3]
      - _rotation: 四元数旋转 [N, 4]
      - _intensity: logit 强度 [N, 1]
      - optimizer: Adam 优化器（传统训练路径）
      - spatial_lr_scale: 位置学习率空间缩放

    主要方法:
      - create_from_fbp: 从 FBP 梯度采样初始化
      - voxelize: 静态可微体素化（网络训练/推理主路径）
      - grid_sample / compute_intensity: 在网格上累加 Gaussian 贡献
      - densify_and_prune 系列: 训练期自适应增删点

    被调用方:
      - train_predictor._voxelize_pred → GaussianModel.voxelize
      - infer_ct_recon.main → GaussianModel.voxelize
    """

    def setup_functions(self):
        """注册激活函数与协方差构建函数。调用方: __init__。"""
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)

            return actual_covariance

        self._scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.intensity_activation = torch.sigmoid
        self.inverse_intensity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize
    

    def __init__(self):
        """初始化空 Gaussian 集合与激活函数。调用方: 按需实例化（voxelize 为静态方法，可不实例化）。"""
        self._xyz = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._intensity = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        """
        序列化模型状态（参数 + 优化器 + spatial_lr_scale）。

        调用方: 传统 3DGR 训练 checkpoint 保存（若启用）
        """
        return (
            self._xyz,
            self._scaling,
            self._rotation,
            self._intensity,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        """
        从 capture 恢复模型并重建优化器。

        调用方: 传统 3DGR 训练 checkpoint 加载（若启用）
        """
        (
        self._xyz, 
        self._scaling,
        self._rotation,
        self._intensity,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        """激活后的尺度 exp(_scaling)。调用方: 协方差/密化/剪枝逻辑。"""
        return self._scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        """归一化后的旋转四元数。调用方: 协方差/体素化。"""
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        """Gaussian 中心坐标。调用方: grid_sample、密化。"""
        return self._xyz
    
    @property
    def get_intensity(self):
        """sigmoid 激活后的强度。调用方: grid_sample、剪枝。"""
        return self.intensity_activation(self._intensity)
    
    @property
    def get_covariance(self, scaling_modifier=1):
        """由尺度与旋转构建协方差矩阵。调用方: 传统渲染/分析路径。"""
        return self.covariance_activation(self.get_scaling, scaling_modifier, self.get_rotation)

    @property
    def get_inv_covariance(self, scaling_modifier=1):
        """逆协方差，供 intensity 累加 CUDA 核使用。调用方: grid_sample、compute_intensity。"""
        scaling = self.get_scaling
        rotation = self.get_rotation
        scaling_inv_squared = 1.0 / (scaling * scaling_modifier) ** 2
        S_inv_squared = torch.diag_embed(scaling_inv_squared)
        R = build_rotation(rotation)
        R_transpose = R.transpose(1, 2)
        covariance_inv = torch.matmul(R, torch.matmul(S_inv_squared, R_transpose))
        return covariance_inv

    def create_from_fbp(self, fbp_image, air_threshold=0.05, ini_intensity=0.04, ini_sigma=0.01, spatial_lr_scale=1, num_samples=150000, 
                                start = 0.15,
                                ):
        """
        从 FBP 体梯度幅值 Top-K 采样初始化 Gaussian 点云（传统 3DGR 初始化）。

        Args:
            fbp_image: [B, D, H, W, 1] 归一化 FBP
            num_samples: 采样 Gaussian 数量

        调用方: 传统 per-scene 3DGR 优化流程（非 Network 预测器主路径）
        """
        self.spatial_lr_scale = spatial_lr_scale
        bs, D, H, W, _ = fbp_image.shape 
        start = int(start * D * H * W)

        fbp_image[fbp_image < air_threshold] = 0
        fbp_image = fbp_image.permute(0, 4, 1, 2, 3) # [bs, 1, z, x, y]
        # [bs, 1, z, x, y]
        grad_x = torch.abs(fbp_image[:, :, 1:-1, 1:-1, 1:-1] - fbp_image[:, :, 1:-1, 1:-1, 2:])
        grad_y = torch.abs(fbp_image[:, :, 1:-1, 1:-1, 1:-1] - fbp_image[:, :, 1:-1, 2:, 1:-1])
        grad_z = torch.abs(fbp_image[:, :, 1:-1, 1:-1, 1:-1] - fbp_image[:, :, 2:, 1:-1, 1:-1])
  
        grad_x_padded = F.pad(grad_x, (1, 1, 1, 1, 1, 1), "constant", 0)
        grad_y_padded = F.pad(grad_y, (1, 1, 1, 1, 1, 1), "constant", 0)
        grad_z_padded = F.pad(grad_z, (1, 1, 1, 1, 1, 1), "constant", 0)

        grad_norm = torch.sqrt(grad_x_padded ** 2 + grad_y_padded ** 2 + grad_z_padded ** 2)
        grad_norm = grad_norm.reshape(-1)

        _, indices = torch.topk(grad_norm, start + num_samples)
        indices = indices[start:]
        coords = torch.stack(torch.meshgrid(torch.arange(D), torch.arange(H), torch.arange(W)), dim=-1).reshape(-1, 3).cuda()

        sampled_coords = coords[indices]

        grid = torch.zeros((D, H, W), dtype=torch.int32, device="cuda")
        # Increase the count in the grid at the location of each sampled point
        indices_3d = sampled_coords.long()
        grid[indices_3d[:, 0], indices_3d[:, 1], indices_3d[:, 2]] += 1
        # Apply a 3D convolution to count neighbours
        kernel_size = 5  # Define the size of the neighbourhood
        padding = kernel_size // 2
        conv_kernel = torch.ones((1, 1, kernel_size, kernel_size, kernel_size), device="cuda", dtype=torch.float32)
        neighbours_count = F.conv3d(grid.unsqueeze(0).unsqueeze(0).float(), conv_kernel, padding=padding).squeeze()
        # Retrieve the number of neighbours for each sampled point
        num_neighbours = neighbours_count[indices_3d[:, 0], indices_3d[:, 1], indices_3d[:, 2]]
        # Adjust scaling based on the number of neighbours
        scaling = ini_sigma / num_neighbours.float()
    
        fbp_image[fbp_image<air_threshold] = 0
        intensities = ini_intensity * fbp_image.reshape(-1)[indices] + 0.001
     
        sampled_coords = sampled_coords.float()

        sampled_coords = sampled_coords / torch.tensor([D, H, W], dtype=torch.float, device="cuda")

        intensities = inverse_sigmoid(intensities).unsqueeze(1)
        scaling = torch.log(scaling).unsqueeze(1).repeat(1, 3)
        rotation = torch.zeros((num_samples, 4), device="cuda")
        rotation[:, 0] = 1

        self._xyz = nn.Parameter(sampled_coords.requires_grad_(True))
        self._intensity = nn.Parameter(intensities.requires_grad_(True))
        self._scaling = nn.Parameter(scaling.requires_grad_(True))
        self._rotation = nn.Parameter(rotation.requires_grad_(True))
    
    
    def training_setup(self, training_args):
        """
        配置 Adam 优化器与各参数组学习率调度。

        调用方: restore、传统 3DGR 训练入口
        """
        self.percent_dense = training_args.percent_dense

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._intensity], 'lr': training_args.intensity_lr, "name": "intensity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)


    def update_learning_rate(self, iteration):
        """
        按迭代步更新 xyz 位置学习率（指数衰减调度）。

        调用方: 传统 3DGR 训练循环
        """
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        """
        构建 PLY 导出属性名列表。

        调用方: PLY 保存流程（若启用）
        """
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        l.append('intensity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l


    def replace_tensor_to_optimizer(self, tensor, name):
        """
        替换优化器中某参数组张量并重置 Adam 动量。

        调用方: 参数替换/密化内部逻辑
        """
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        """按 mask 剪枝优化器参数与动量状态。调用方: prune_points。"""
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        """
        删除 mask 为 True 的 Gaussian 点并同步优化器。

        调用方: densify_and_split、densify_and_prune
        """
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._intensity = optimizable_tensors["intensity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]



    def cat_tensors_to_optimizer(self, tensors_dict):
        """
        向优化器各参数组追加新 Gaussian 并扩展 Adam 状态。

        调用方: densification_postfix
        """
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_intensities, new_scaling, new_rotation):
        """
        密化后追加新点并更新内部参数引用。

        调用方: densify_and_split、densify_and_clone
        """
        d = {"xyz": new_xyz,
        "intensity": new_intensities,
        "scaling": new_scaling,
        "rotation": new_rotation
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._intensity = optimizable_tensors["intensity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]


    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        """
        对大尺度高梯度点分裂为 N 个子 Gaussian 并剪除原点。

        调用方: densify_and_prune（传统 3DGR 训练）
        """
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        new_xyz = samples + self.get_xyz[selected_pts_mask].repeat(N, 1)

        new_intensities = self._intensity[selected_pts_mask].repeat(N,1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)

        self.densification_postfix(new_xyz, new_intensities, new_scaling, new_rotation)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        """
        对小尺度高梯度点克隆副本（强度减半）。

        调用方: densify_and_prune（传统 3DGR 训练）
        """
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)

        new_xyz = self._xyz[selected_pts_mask]
        
        original_intensity = self.intensity_activation(self._intensity[selected_pts_mask]) / 2
        original_intensity = self.inverse_intensity_activation(original_intensity)
        new_intensity = original_intensity 
        self._intensity[selected_pts_mask] = original_intensity 

        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(new_xyz, new_intensity, new_scaling, new_rotation)

    def densify_and_prune(self, max_grad, min_intensity, sigma_extent):
        """
        一轮密化（clone + split）后按强度/尺度阈值剪枝。

        调用方: 传统 3DGR 训练循环
        """
        grads = torch.norm(self._xyz.grad, dim=-1, keepdim=True)

        self.densify_and_clone(grads, max_grad, sigma_extent)
        self.densify_and_split(grads, max_grad, sigma_extent)
    
        prune_mask = (
                    (self.get_intensity < min_intensity).squeeze() 
                    | (torch.min(self.get_scaling, dim=1).values < 0.003)
                )
        
        print("Pruning {} points".format(prune_mask.sum()))
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    
    def grid_sample(self, grid):
        """
        在指定 3D 网格上累加当前 Gaussian 的强度场。

        Args:
            grid: [batchsize, z, y, x, 3] 归一化采样坐标

        调用方: 传统 3DGR 前向渲染/重建
        """
        # grid: [batchsize, z, y, x, 3]
        grid_shape = grid.shape
        #intensity_grid = torch.empty(grid_shape, device="cuda")
        # expand dimensions for broadcasting
        grid_expanded = grid.unsqueeze(-2)  # [batchsize, z, y, x, 1, 3]
        intensity_grid = self.compute_intensity(self._xyz, grid_expanded, self.get_intensity, self.get_inv_covariance, self.get_scaling)
  
        return intensity_grid

    def compute_intensity(self, gaussian_centers, grid_point, intensity, inv_covariance, scaling):
        """
        调用 CUDA 核在 grid_point 处累加各 Gaussian 强度贡献。

        Args:
            grid_point: [1, z, y, x, 1, 3]

        调用方: grid_sample、voxelize
        """
        # grid_point: [1, z, y, x, 1, 3]
        z, y, x = grid_point.shape[1:4]
        # Initialize intensity_grid outside the loop
        intensity_grid = torch.zeros(1, z, y, x, 1, device='cuda', requires_grad=True)

        intensity_grid = compute_intensity(
            gaussian_centers.contiguous(),
            grid_point.contiguous(),
            intensity.contiguous(),
            inv_covariance.contiguous(),
            scaling.contiguous(),
            intensity_grid.contiguous(),
        )
        
        return intensity_grid


    @staticmethod
    def voxelize(xyz, intensity, scaling, rotation, grid):
        """
        可微体素化：将预测/给定的 Gaussian 参数累加到 3D 网格（无需 nn.Parameter）。

        Args:
            xyz: [N, 3] 归一化坐标
            intensity, scaling, rotation: 激活前或激活后张量 [N, C]
            grid: [1, z, y, x, 3] 体素中心坐标
        Returns:
            volume: [1, z, y, x, 1] 重建体

        调用方:
          - train_predictor._voxelize_pred / predict_volumes
          - infer_ct_recon.main
        """
        xyz, intensity, scaling, rotation = pack_gaussian_tensors(xyz, intensity, scaling, rotation)
        inv_cov = build_inv_covariance(scaling, rotation)
        grid_expanded = grid.unsqueeze(-2)

        z, y, x = grid_expanded.shape[1:4]
        intensity_grid = torch.zeros(1, z, y, x, 1, device=xyz.device, dtype=xyz.dtype)

        intensity_grid = compute_intensity(
            xyz.contiguous(),
            grid_expanded.contiguous(),
            intensity.contiguous(),
            inv_cov.contiguous(),
            scaling.contiguous(),
            intensity_grid.contiguous(),
        )
        return intensity_grid
