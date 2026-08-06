"""锥束 CT 几何投影与 FBP 重建工具。

基于 ODL/ASTRA 构建 3D 锥束前向投影、反投影与滤波反投影（FBP）算子，
并提供视角子采样、训练投影器构建及稀疏视角 FBP 缓存等辅助功能。
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import odl
from odl.contrib import torch as odl_torch


def conebeam_start_angle(num_proj):
    """计算锥束半周扫描的默认起始角。

    Default half-turn start angle used by ConeBeam3DProjector.

    Args:
        num_proj: 投影视角总数。

    Returns:
        起始角（弧度）。
    """
    n = float(num_proj)
    return np.pi / (n * 2.0) * (n - 1.0)


def conebeam_view_angles(num_proj, start_angle=None):
    """生成 ``num_proj`` 个稠密视角的采样角（分区中点）。

    Angle sampling points for a dense scan with ``num_proj`` views.
    Matches ODL ``uniform_partition(start, start+pi, num_proj)`` cell midpoints.

    Args:
        num_proj: 视角数量。
        start_angle: 可选起始角；为 None 时使用 ``conebeam_start_angle``。

    Returns:
        长度为 ``num_proj`` 的角度数组（弧度，float64）。
    """
    n = int(num_proj)
    if start_angle is None:
        start_angle = conebeam_start_angle(n)
    return start_angle + (np.arange(n, dtype=np.float64) + 0.5) * (np.pi / n)


def subsample_view_indices(n_full, n_sub, view_indices=None):
    """从稠密 sinogram 中均匀抽取 ``n_sub`` 个视角索引。

    Uniform linspace indices from a dense sinogram into ``n_sub`` views.

    Args:
        n_full: 稠密 sinogram 的视角总数。
        n_sub: 目标子采样视角数。
        view_indices: 可选，显式指定的 1D 索引数组；提供时直接返回。

    Returns:
        视角索引数组（int）。

    Raises:
        ValueError: ``view_indices`` 非 1D，或 ``n_sub`` 非正。
    """
    n_full = int(n_full)
    n_sub = int(n_sub)
    if view_indices is not None:
        idx = np.asarray(view_indices, dtype=int)
        if idx.ndim != 1:
            raise ValueError(f'view_indices must be 1D, got shape {idx.shape}')
        return idx
    if n_sub >= n_full:
        return np.arange(n_full, dtype=int)
    if n_sub <= 0:
        raise ValueError(f'n_sub must be positive, got {n_sub}')
    return np.linspace(0, n_full - 1, n_sub, dtype=int)


class Initialization_ConeBeam:
    """锥束 CT 几何参数初始化容器。

    根据体素尺寸、投影尺寸与视角数计算重建空间、探测器及源-探测器距离等参数。
    """

    def __init__(self, image_size, num_proj, start_angle, proj_size, raw_reso=0.7, angles=None):
        """初始化锥束几何参数字典。

        Args:
            image_size: 体素尺寸 ``[z, y, x]``，假定每层 ``y == x``。
            num_proj: 投影视角数。
            start_angle: 均匀分区起始角（``angles`` 为 None 时使用）。
            proj_size: 探测器像素尺寸 ``[h, w]``。
            raw_reso: 基准体素分辨率（mm），默认 0.7。
            angles: 可选显式视角角数组，提供时覆盖均匀分区。
        """
        self.param = {}
        
        self.image_size = image_size
        self.num_proj = num_proj
        self.proj_size = proj_size
        self.raw_reso = raw_reso
        
        self.reso = 512. / image_size[1] * raw_reso

        ## Imaging object (reconstruction objective) with object center as origin
        self.param['nx'] = image_size[2]
        self.param['ny'] = image_size[1]
        self.param['nz'] = image_size[0]
        self.param['sx'] = self.param['nx']*self.reso
        self.param['sy'] = self.param['ny']*self.reso
        self.param['sz'] = self.param['nz']*self.reso

        ## Projection view angles (ray directions)
        if angles is not None:
            angles = np.asarray(angles, dtype=np.float64).reshape(-1)
            if len(angles) != int(num_proj):
                raise ValueError(f'angles length {len(angles)} != num_proj {num_proj}')
            self.param['angles'] = angles
            self.param['start_angle'] = float(angles[0])
            self.param['end_angle'] = float(angles[-1])
        else:
            self.param['angles'] = None
            self.param['start_angle'] = start_angle
            self.param['end_angle'] = start_angle + np.pi
        self.param['nProj'] = num_proj

        ## Detector
        self.param['sh'] = self.param['sx']*(1500/1000)
        self.param['sw'] = np.sqrt(self.param['sx']**2+self.param['sy']**2)*(1500/1000)
        self.param['nh'] = proj_size[0] # shape of sinogram is proj_size*proj_size
        self.param['nw'] = proj_size[1]
        self.param['dde'] = 500*self.reso # distance between origin and detector center (assume in x axis)
        self.param['dso'] = 1000*self.reso # distance between origin and source (assume in x axis)

def build_conebeam_gemotry(param):
    """根据 ``Initialization_ConeBeam`` 构建 ODL 锥束几何与算子。

    Args:
        param: ``Initialization_ConeBeam`` 实例。

    Returns:
        三元组 ``(reco_space, ray_trafo, FBPOper)``：
        重建空间、RayTransform 前向算子、Ram-Lak FBP 算子。
    """
    # Reconstruction space:
    reco_space = odl.uniform_discr(min_pt=[-param.param['sx'] / 2.0, -param.param['sy'] / 2.0, -param.param['sz'] / 2.0],
                                    max_pt=[param.param['sx'] / 2.0, param.param['sy'] / 2.0, param.param['sz'] / 2.0], 
                                    shape=[param.param['nx'], param.param['ny'], param.param['nz']],
                                    dtype='float32')
    
    if param.param.get('angles') is not None:
        angle_partition = odl.nonuniform_partition(param.param['angles'])
    else:
        angle_partition = odl.uniform_partition(min_pt=param.param['start_angle'], 
                                                max_pt=param.param['end_angle'],
                                                shape=param.param['nProj'])

    detector_partition = odl.uniform_partition(min_pt=[-(param.param['sh'] / 2.0), -(param.param['sw'] / 2.0)], 
                                                 max_pt=[(param.param['sh'] / 2.0), (param.param['sw'] / 2.0)],
                                                 shape=[param.param['nh'], param.param['nw']])

    # Cone-beam geometry for 3D-2D projection
    geometry = odl.tomo.ConeBeamGeometry(apart=angle_partition, # partition of the angle interval
                                          dpart=detector_partition, # partition of the detector parameter interval
                                          src_radius=param.param['dso'], # radius of the source circle
                                          det_radius=param.param['dde'], # radius of the detector circle 
                                          axis=[0, 0, 1]) # rotation axis is z-axis: (0, 0, 1)
    
    ray_trafo = odl.tomo.RayTransform(vol_space=reco_space, # domain of forward projector
                                     geometry=geometry, # geometry of the transform
                                     impl='astra_cuda') # implementation back-end for the transform: ASTRA toolbox, using CUDA, 2D or 3D
    
    FBPOper = odl.tomo.fbp_op(ray_trafo=ray_trafo, 
                             filter_type='Ram-Lak',
                             frequency_scaling=1.0)
    
    # Reconstruction space for imaging object, RayTransform operator, Filtered back-projection operator
    return reco_space, ray_trafo, FBPOper


class Projection_ConeBeam(nn.Module):
    """锥束前向投影与伴随（反投影）的 PyTorch 封装模块。"""

    def __init__(self, param):
        """构建 ODL RayTransform 并包装为 ``OperatorModule``。

        Args:
            param: ``Initialization_ConeBeam`` 实例。
        """
        super(Projection_ConeBeam, self).__init__()
        self.param = param
        self.reso = param.reso
        
        # RayTransform operator
        reco_space, ray_trafo, FBPOper = build_conebeam_gemotry(self.param)
        #
        self.reco_space = reco_space
        self.ray_trafo = ray_trafo
        # Wrap pytorch module
        self.trafo = odl_torch.OperatorModule(ray_trafo)
        
        self.back_projector = odl_torch.OperatorModule(ray_trafo.adjoint)

    def forward(self, x):
        """前向锥束投影。

        Args:
            x: 输入体数据张量。

        Returns:
            投影 sinogram，按 ``reso`` 归一化。
        """
        x = self.trafo(x)
        x = x / self.reso
        return x
    
    def back_projection(self, x):
        """伴随算子反投影（无滤波）。

        Args:
            x: sinogram 张量。

        Returns:
            反投影体数据。
        """
        x = self.back_projector(x)
        return x


class FBP_ConeBeam(nn.Module):
    """锥束滤波反投影（FBP）重建的 PyTorch 封装模块。"""

    def __init__(self, param):
        """构建 ODL FBP 算子并包装为 ``OperatorModule``。

        Args:
            param: ``Initialization_ConeBeam`` 实例。
        """
        super(FBP_ConeBeam, self).__init__()
        self.param = param
        self.reso = param.reso
        
        reco_space, ray_trafo, FBPOper = build_conebeam_gemotry(self.param)
        
        self.fbp = odl_torch.OperatorModule(FBPOper)

    def forward(self, x):
        """对 sinogram 执行 FBP 重建。

        Args:
            x: sinogram 张量。

        Returns:
            重建体数据。
        """
        x = self.fbp(x)
        return x

    def filter_function(self, x):
        """对 sinogram 施加滤波（若 ``self.filter`` 存在）。

        Args:
            x: sinogram 张量。

        Returns:
            滤波后的 sinogram。
        """
        x_filter = self.filter(x)
        return x_filter


class ConeBeam3DProjector():
    """3D 锥束 CT 前向投影与 FBP 反投影的高层封装。"""

    def __init__(self, image_size, proj_size, num_proj, angles=None):
        """初始化几何参数并构建前向/FBP 算子。

        Args:
            image_size: 体素尺寸 ``[z, y, x]``。
            proj_size: 探测器尺寸 ``[h, w]``。
            num_proj: 投影视角数。
            angles: 可选显式视角角；为 None 时使用默认半周均匀采样。
        """
        self.image_size = image_size
        self.proj_size = proj_size
        self.num_proj = int(num_proj)
        if angles is not None:
            self.angles = np.asarray(angles, dtype=np.float64).reshape(-1)
            if len(self.angles) != self.num_proj:
                raise ValueError(
                    f'angles length {len(self.angles)} != num_proj {self.num_proj}'
                )
            self.start_angle = float(self.angles[0])
        else:
            self.angles = None
            self.start_angle = conebeam_start_angle(self.num_proj)

        self.raw_reso = 0.7

        # Initialize required parameters for image, view, detector
        geo_param = Initialization_ConeBeam(image_size=self.image_size, 
                                            num_proj=self.num_proj, 
                                            start_angle=self.start_angle,
                                            proj_size=self.proj_size,
                                            raw_reso=self.raw_reso,
                                            angles=self.angles)
        # Forward projection function
        self.forward_projector = Projection_ConeBeam(geo_param)

        # Filtered back-projection
        self.fbp = FBP_ConeBeam(geo_param)

    def forward_project(self, volume):
        """对 3D 体数据执行锥束前向投影。

        Args:
            volume: 输入张量，形状 ``(B, C, img_x, img_y, img_z)``。

        Returns:
            投影 sinogram 张量。
        """
        proj_data = self.forward_projector(volume)

        return proj_data

    def backward_project(self, projs):
        """对 sinogram 执行 FBP 反投影重建。

        Args:
            projs: sinogram 张量，形状 ``(B, num_proj, proj_size_h, proj_size_w)``。

        Returns:
            重建体数据张量。
        """
        volume = self.fbp(projs)

        return volume

    def to(self, device):
        """将前向/反投影算子移至指定 device。

        Args:
            device: 目标 PyTorch 设备。

        Returns:
            self，支持链式调用。
        """
        self.forward_projector = self.forward_projector.to(device)
        self.fbp = self.fbp.to(device)
        return self


def resolve_train_view_indices(n_full, n_train, view_indices=None):
    """将训练视角映射到稠密预计算 sinogram 的最近邻索引。

    Map training views onto dense precompute indices (nearest native angles).

    Args:
        n_full: 预计算稠密视角总数。
        n_train: 训练用视角数。
        view_indices: 可选显式索引；为 None 时按最近角匹配或均匀 linspace。

    Returns:
        长度为 ``n_train``（或更短）的视角索引数组。
    """
    n_full = int(n_full)
    n_train = int(n_train)
    if view_indices is not None:
        return np.asarray(view_indices, dtype=int).reshape(-1)
    if n_train >= n_full:
        return np.arange(n_full, dtype=int)
    train_ang = conebeam_view_angles(n_train)
    dense_ang = conebeam_view_angles(n_full)
    idx = np.array(
        [int(np.argmin(np.abs(dense_ang - a))) for a in train_ang],
        dtype=int,
    )
    if len(np.unique(idx)) < n_train:
        idx = subsample_view_indices(n_full, n_train)
    return idx


def build_projector_for_train(image_size, proj_size, precompute_num_proj, train_num_proj, view_indices=None):
    """构建用于训练的 ASTRA 稳定均匀锥束投影器。

    Build an ASTRA-stable *uniform* training projector with ``train_num_proj`` views.
    Avoids ``odl.nonuniform_partition`` (ASTRA cone-beam FBP is unreliable / OOM-prone
    under training memory pressure). Dense sinogram rows are selected by nearest
    angle to the native sparse uniform geometry.

    Args:
        image_size: 体素尺寸 ``[z, y, x]``。
        proj_size: 探测器尺寸 ``[h, w]``。
        precompute_num_proj: 预计算稠密视角数。
        train_num_proj: 训练子采样视角数。
        view_indices: 可选显式视角索引。

    Returns:
        二元组 ``(projector, idx)``：``ConeBeam3DProjector`` 实例与视角索引数组。
    """
    n_full = int(precompute_num_proj)
    n_train = int(train_num_proj)
    idx = resolve_train_view_indices(n_full, n_train, view_indices=view_indices)
    if n_train >= n_full:
        n_train = n_full
    projector = ConeBeam3DProjector(image_size, proj_size, n_train)
    return projector, idx


@torch.no_grad()
def recompute_normalized_fbp(sinogram, projector):
    """对子采样 sinogram 执行 FBP 并逐样本 min-max 归一化。

    Subsampled sinogram [B, n, H, W] -> min-max normalized FBP [B, 1, z, y, x].

    Args:
        sinogram: sinogram 张量，形状 ``[B, n, H, W]``。
        projector: ``ConeBeam3DProjector`` 实例。

    Returns:
        归一化 FBP 体数据，形状 ``[B, 1, z, y, x]``。
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fbp_xyz = projector.backward_project(sinogram)  # [B, x, y, z]
    fbp = fbp_xyz.permute(0, 3, 2, 1).unsqueeze(1)  # [B, 1, z, y, x]
    parts = []
    for b in range(fbp.shape[0]):
        t = fbp[b:b + 1]
        vmin = t.amin()
        vmax = t.amax()
        parts.append((t - vmin) / (vmax - vmin + 1e-8))
    out = torch.cat(parts, dim=0)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


class SparseFbpCache:
    """按 patient_id 缓存 CPU 上重算的稀疏视角 FBP 结果。

    CPU cache of recomputed sparse-view FBPs keyed by patient_id.
    """

    def __init__(self):
        """初始化空缓存字典。"""
        self._store = {}

    def get_batch(self, patient_ids, device):
        """批量读取缓存的 FBP；任一 ID 缺失则返回 None。

        Args:
            patient_ids: 病例 ID 序列。
            device: 目标 PyTorch 设备。

        Returns:
            形状 ``[B, 1, z, y, x]`` 的张量，或 ``None``。
        """
        keys = [str(pid) for pid in patient_ids]
        if not keys or any(k not in self._store for k in keys):
            return None
        return torch.stack(
            [self._store[k].to(device, non_blocking=True) for k in keys],
            dim=0,
        )

    def put_batch(self, patient_ids, fbp_batch):
        """将一批 FBP 结果写入 CPU 缓存。

        Args:
            patient_ids: 病例 ID 序列。
            fbp_batch: FBP 张量批次。
        """
        for pid, fbp in zip(patient_ids, fbp_batch):
            self._store[str(pid)] = fbp.detach().to('cpu')


def prepare_sparse_views(sinogram, fbp, projector, config, patient_ids=None, fbp_cache=None):
    """若缓存 sinogram 视角数多于训练 ``num_views``，则子采样并重建 FBP。

    If cache sinogram is denser than training ``num_views``, subsample views and
    rebuild FBP with the training projector (CPU-cached per case when possible).

    Args:
        sinogram: sinogram 张量，形状 ``[B, N, H, W]``。
        fbp: 预计算 FBP 张量（视角数匹配时直接返回）。
        projector: 训练用 ``ConeBeam3DProjector``。
        config: 配置字典，需含 ``num_views`` 或 ``num_proj``。
        patient_ids: 可选病例 ID，用于 FBP 缓存查找。
        fbp_cache: 可选 ``SparseFbpCache`` 实例。

    Returns:
        二元组 ``(sino_sub, fbp_sub)``：子采样 sinogram 与对应 FBP。

    Raises:
        ValueError: sinogram 维度不符，或缓存视角数少于训练视角数。
    """
    n_train = int(config.get('num_views', config.get('num_proj')))
    if sinogram.dim() != 4:
        raise ValueError(f'Expected sinogram [B, N, H, W], got {tuple(sinogram.shape)}')
    n_full = int(sinogram.shape[1])
    if n_full == n_train:
        return sinogram, fbp
    if n_full < n_train:
        raise ValueError(
            f'Cache sinogram has {n_full} views but training num_views={n_train}. '
            f'Precompute with num_proj >= training num_views.'
        )
    idx = config.get('view_indices')
    if idx is None:
        idx = resolve_train_view_indices(n_full, n_train).tolist()
        config['view_indices'] = idx
    idx_t = torch.as_tensor(idx, device=sinogram.device, dtype=torch.long)
    sino_sub = sinogram.index_select(1, idx_t)

    if fbp_cache is not None and patient_ids is not None:
        cached = fbp_cache.get_batch(patient_ids, sinogram.device)
        if cached is not None:
            return sino_sub, cached

    fbp_sub = recompute_normalized_fbp(sino_sub, projector)
    if fbp_cache is not None and patient_ids is not None:
        fbp_cache.put_batch(patient_ids, fbp_sub)
    return sino_sub, fbp_sub
