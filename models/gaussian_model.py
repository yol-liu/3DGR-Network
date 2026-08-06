"""3D 高斯场景表示：FBP/网络初始化、训练期致密化剪枝、体素栅格采样与强度合成。"""

import torch
import torch.nn.functional as F
from torch import nn

from gs_utils.Compute_intensity import compute_intensity
from gs_utils.general_utils import (
    build_rotation,
    build_scaling_rotation,
    get_expon_lr_func,
    inverse_sigmoid,
)


def build_inv_covariance(scaling, rotation):
    """由 scaling 与 rotation 构建 3D 逆协方差矩阵，供 intensity 合成使用。

    Args:
        scaling: 激活后的各向异性尺度 ``[N, 3]``。
        rotation: 单位四元数 ``[N, 4]``。

    Returns:
        Tensor: 逆协方差 ``[N, 3, 3]``。
    """
    scaling_inv_squared = 1.0 / (scaling ** 2 + 1e-8)
    s_inv = torch.diag_embed(scaling_inv_squared)
    r = build_rotation(rotation)
    return torch.matmul(r, torch.matmul(s_inv, r.transpose(1, 2)))


def pack_gaussian_tensors(xyz, intensity, scaling, rotation):
    """对 Gaussian 参数施加激活函数，得到可用于 voxelize 的张量。

    Args:
        xyz: 归一化中心坐标 ``[N, 3]``（原样返回）。
        intensity: 强度 logit ``[N, 1]``，经 sigmoid 激活。
        scaling: 尺度 log ``[N, 3]``，经 exp 激活。
        rotation: 四元数 ``[N, 4]``，经 L2 归一化。

    Returns:
        tuple: ``(xyz, intensity, scaling, rotation)`` 激活后的四元组。
    """
    intensity = torch.sigmoid(intensity)
    scaling = torch.exp(scaling)
    rotation = F.normalize(rotation, dim=-1)
    return xyz, intensity, scaling, rotation


class GaussianModel:
    """3D 高斯参数化体素重建模型。

    维护可学习的中心位置、强度、尺度与旋转，支持从 FBP 梯度采样或网络预测初始化，
    训练过程中通过 clone/split 致密化与低强度/过小尺度剪枝，并在规则网格上合成体素强度。
    """

    def setup_functions(self):
        """注册 scaling、intensity、rotation 的激活函数及协方差构建闭包。"""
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
        """初始化空高斯集合与优化器占位，并调用 ``setup_functions``。"""
        self._xyz = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._intensity = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        """捕获当前模型状态，供 checkpoint 序列化。

        Returns:
            tuple: ``(_xyz, _scaling, _rotation, _intensity, optimizer.state_dict(), spatial_lr_scale)``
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
        """从 ``capture`` 返回值恢复参数并重建优化器。

        Args:
            model_args: ``capture()`` 返回的元组。
            training_args: 训练超参对象，用于 ``training_setup``。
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
        """激活后的各向异性尺度 ``[N, 3]``（``exp(_scaling)``）。"""
        return self._scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        """单位四元数旋转 ``[N, 4]``（对 ``_rotation`` 做 L2 归一化）。"""
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        """高斯中心归一化坐标 ``[N, 3]``，顺序 ``[z, y, x]``，取值约 ``[0, 1]``。"""
        return self._xyz
    
    @property
    def get_intensity(self):
        """激活后的强度 ``[N, 1]``（``sigmoid(_intensity)``）。"""
        return self.intensity_activation(self._intensity)
    
    @property
    def get_covariance(self, scaling_modifier=1):
        """由尺度与旋转构建的协方差矩阵 ``[N, 3, 3]``。

        Args:
            scaling_modifier: 尺度全局缩放因子，默认 1。
        """
        return self.covariance_activation(self.get_scaling, scaling_modifier, self.get_rotation)

    @property
    def get_inv_covariance(self, scaling_modifier=1):
        """由尺度与旋转解析得到的逆协方差 ``[N, 3, 3]``，供强度 CUDA 核使用。

        Args:
            scaling_modifier: 尺度全局缩放因子，默认 1。
        """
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
        """从 FBP 体梯度显著区域采样初始化高斯点。

        在 FBP 梯度幅值 Top-K 体素处放置高斯，强度与邻域密度自适应初始尺度，
        旋转初始化为单位四元数。

        Args:
            fbp_image: FBP 重建 ``[B, D, H, W, 1]``（仅使用 batch 0 逻辑）。
            air_threshold: 空气 HU 阈值，低于此值的体素置零。
            ini_intensity: 强度初值缩放系数。
            ini_sigma: 基础尺度（随邻域点数反比调整）。
            spatial_lr_scale: 位置学习率空间缩放。
            num_samples: 采样高斯数量。
            start: 跳过梯度 Top 的前若干比例体素（避免边界噪声）。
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
        """配置 Adam 优化器与各参数组学习率调度。

        Args:
            training_args: 含 ``percent_dense``、各 ``*_lr`` 及位置 LR 调度参数的对象。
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
        """按迭代步更新 xyz 参数组指数衰减学习率。

        Args:
            iteration: 当前训练步数。

        Returns:
            float | None: 更新后的 xyz 学习率；若无 xyz 组则 ``None``。
        """
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        """构建 PLY 导出用的顶点属性名列表。

        Returns:
            list[str]: 含坐标、法线占位、强度、尺度与旋转分量名称。
        """
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        l.append('intensity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l


    def replace_tensor_to_optimizer(self, tensor, name):
        """替换指定参数组张量并重置 Adam 一阶/二阶动量。

        Args:
            tensor: 新的参数张量。
            name: 参数组名称（``xyz`` / ``intensity`` / ``scaling`` / ``rotation``）。

        Returns:
            dict: 名称到更新后 ``nn.Parameter`` 的映射。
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
        """按布尔掩码裁剪各参数组及其优化器状态。

        Args:
            mask: 保留点为 ``True`` 的一维布尔张量 ``[N]``。

        Returns:
            dict: 裁剪后各参数组名称到 ``nn.Parameter`` 的映射。
        """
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
        """删除 ``mask`` 为 ``True`` 的高斯点并同步优化器。

        Args:
            mask: 待删除点为 ``True`` 的布尔掩码 ``[N]``。
        """
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._intensity = optimizable_tensors["intensity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]



    def cat_tensors_to_optimizer(self, tensors_dict):
        """将新高斯参数拼接到各优化器参数组末尾并重置扩展部分的动量。

        Args:
            tensors_dict: 键为参数组名、值为待拼接张量的字典。

        Returns:
            dict: 拼接后各参数组名称到 ``nn.Parameter`` 的映射。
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
        """致密化后将新高斯追加到模型并更新内部参数引用。

        Args:
            new_xyz: 新高斯中心 ``[M, 3]``（未激活坐标）。
            new_intensities: 新强度 logit ``[M, 1]``。
            new_scaling: 新尺度 log ``[M, 3]``。
            new_rotation: 新旋转四元数 ``[M, 4]``。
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
        """对大尺度高梯度点进行高斯分裂：采样偏移子点并缩小父点尺度。

        Args:
            grads: 位置梯度范数 ``[N, 1]`` 或兼容形状。
            grad_threshold: 触发分裂的梯度阈值。
            scene_extent: 场景尺度，与 ``percent_dense`` 联合判定大尺度。
            N: 每个选中点分裂出的子点数量，默认 2。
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
        """对小尺度高梯度点进行克隆：复制参数并将原点半强度。

        Args:
            grads: 位置梯度 ``[N, 3]`` 或兼容形状。
            grad_threshold: 触发克隆的梯度范数阈值。
            scene_extent: 场景尺度，与 ``percent_dense`` 联合判定小尺度。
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
        """执行 clone + split 致密化，并剪枝低强度或过小尺度的高斯。

        Args:
            max_grad: 致密化梯度阈值。
            min_intensity: 强度下限，低于此值的点被删除。
            sigma_extent: 场景尺度，传入 clone/split 判定。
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
        """在规则体素网格上合成所有高斯的叠加强度。

        Args:
            grid: 采样网格归一化坐标 ``[B, z, y, x, 3]``。

        Returns:
            Tensor: 合成强度体 ``[B, z, y, x, 1]``（经 ``compute_intensity`` CUDA 核）。
        """
        # grid: [batchsize, z, y, x, 3]
        grid_shape = grid.shape
        #intensity_grid = torch.empty(grid_shape, device="cuda")
        # expand dimensions for broadcasting
        grid_expanded = grid.unsqueeze(-2)  # [batchsize, z, y, x, 1, 3]
        intensity_grid = self.compute_intensity(self._xyz, grid_expanded, self.get_intensity, self.get_inv_covariance, self.get_scaling)
  
        return intensity_grid

    def compute_intensity(self, gaussian_centers, grid_point, intensity, inv_covariance, scaling):
        """调用 CUDA 核在网格点上累加各高斯贡献强度（可微）。

        Args:
            gaussian_centers: 高斯中心 ``[N, 3]``。
            grid_point: 网格点 ``[1, z, y, x, 1, 3]``。
            intensity: 激活强度 ``[N, 1]``。
            inv_covariance: 逆协方差 ``[N, 3, 3]``。
            scaling: 激活尺度 ``[N, 3]``。

        Returns:
            Tensor: 强度栅格 ``[1, z, y, x, 1]``。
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
        """可微体素化：将网络输出的高斯参数栅格化为强度体（无 ``nn.Parameter``）。

        Args:
            xyz: 归一化中心坐标 ``[N, 3]``。
            intensity: 强度 logit ``[N, 1]``（内部 sigmoid 激活）。
            scaling: 尺度 log ``[N, 3]``（内部 exp 激活）。
            rotation: 四元数 ``[N, 4]``（内部 L2 归一化）。
            grid: 采样网格 ``[1, z, y, x, 3]``。

        Returns:
            Tensor: 合成体 ``[1, z, y, x, 1]``。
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
    def create_from_network(self, pred_dict, spatial_lr_scale=1, trainable=True):
        """从网络预测字典初始化高斯参数。

        Args:
            pred_dict: 含 ``xyz``、``intensity``、``scaling``、``rotation`` 键的字典。
            spatial_lr_scale: 位置学习率空间缩放。
            trainable: 为 ``True`` 时包装为 ``nn.Parameter`` 以参与优化。
        """
        self.spatial_lr_scale = spatial_lr_scale
        xyz = pred_dict['xyz']
        intensity = pred_dict['intensity']
        scaling = pred_dict['scaling']
        rotation = pred_dict['rotation']

        if trainable:
            self._xyz = nn.Parameter(xyz.requires_grad_(True))
            self._intensity = nn.Parameter(intensity.requires_grad_(True))
            self._scaling = nn.Parameter(scaling.requires_grad_(True))
            self._rotation = nn.Parameter(rotation.requires_grad_(True))
        else:
            self._xyz = xyz
            self._intensity = intensity
            self._scaling = scaling
            self._rotation = rotation



