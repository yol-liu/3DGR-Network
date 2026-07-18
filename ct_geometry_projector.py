"""
ct_geometry_projector.py — 锥束 CT 正/反投影（ODL + ASTRA CUDA）。

主要功能:
  - 按体素尺寸与投影几何初始化 ConeBeamGeometry
  - 前向投影（RayTransform）与 FBP 反投影
  - 对外封装 ConeBeam3DProjector，供训练损失与预计算使用

被调用方:
  - train_predictor.py（投影一致性损失 / FBP）
  - scripts/precompute_projections.py（生成 sinogram 与 FBP）
  - infer_ct_recon.py（可选现场投影）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import odl
from odl.contrib import torch as odl_torch


class Initialization_ConeBeam:
    """
    锥束几何参数容器。

    作用:
      根据 image_size / num_proj / proj_size 计算重建空间尺寸、角度范围、
      探测器尺寸与源-物距/物-探距等，写入 self.param。

    主要属性:
      image_size, num_proj, proj_size, raw_reso, reso, param (dict)

    主要方法:
      __init__: 填充几何参数字典

    调用方:
      ConeBeam3DProjector.__init__
    """

    def __init__(self, image_size, num_proj, start_angle, proj_size, raw_reso=0.7):
        """
        Args:
            image_size: [z, y, x]，假定每层 y=x
            num_proj: 投影视角数
            start_angle: 起始角度（弧度）
            proj_size: [h, w] 探测器尺寸
            raw_reso: 原始体素分辨率基准（mm 量级缩放用）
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
    """
    用 Initialization_ConeBeam 参数构建 ODL 重建空间、RayTransform 与 FBP 算子。

    Returns:
        (reco_space, ray_trafo, FBPOper)

    调用方:
        Projection_ConeBeam.__init__、FBP_ConeBeam.__init__
    """
    # Reconstruction space:
    reco_space = odl.uniform_discr(min_pt=[-param.param['sx'] / 2.0, -param.param['sy'] / 2.0, -param.param['sz'] / 2.0],
                                    max_pt=[param.param['sx'] / 2.0, param.param['sy'] / 2.0, param.param['sz'] / 2.0],
                                    shape=[param.param['nx'], param.param['ny'], param.param['nz']],
                                    dtype='float32')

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
    """
    可微锥束前向投影模块（ODL RayTransform 的 torch 封装）。

    主要属性:
      param, reso, reco_space, ray_trafo, trafo, back_projector

    主要方法:
      forward: 体 → 投影
      back_projection: 伴随反投影（非 FBP）

    调用方:
      ConeBeam3DProjector.forward_project
    """

    def __init__(self, param):
        """用几何参数构建 RayTransform 与伴随算子的 OperatorModule。"""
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
        """
        前向投影；输出除以 reso 做尺度校正。

        调用方: ConeBeam3DProjector.forward_project → nn.Module.__call__
        """
        x = self.trafo(x)
        x = x / self.reso
        return x

    def back_projection(self, x):
        """
        使用 RayTransform 伴随做简单反投影（非滤波 FBP）。

        调用方: 可选调试；主路径 FBP 走 FBP_ConeBeam
        """
        x = self.back_projector(x)
        return x


class FBP_ConeBeam(nn.Module):
    """
    锥束滤波反投影（FBP）模块。

    主要属性:
      param, reso, fbp (OperatorModule)

    主要方法:
      forward: sinogram → 重建体
      filter_function: 遗留接口（依赖未初始化的 self.filter，一般不用）

    调用方:
      ConeBeam3DProjector.backward_project
    """

    def __init__(self, param):
        """构建 FBP 算子的 torch 封装。"""
        super(FBP_ConeBeam, self).__init__()
        self.param = param
        self.reso = param.reso

        reco_space, ray_trafo, FBPOper = build_conebeam_gemotry(self.param)

        self.fbp = odl_torch.OperatorModule(FBPOper)

    def forward(self, x):
        """
        对投影做 FBP 重建。

        调用方: ConeBeam3DProjector.backward_project
        """
        x = self.fbp(x)
        return x

    def filter_function(self, x):
        """遗留滤波接口；当前类未定义 self.filter，勿在生产路径调用。"""
        x_filter = self.filter(x)
        return x_filter


class ConeBeam3DProjector():
    """
    训练/预计算使用的锥束投影器门面类。

    作用:
      组合 Initialization_ConeBeam + Projection_ConeBeam + FBP_ConeBeam，
      提供 forward_project / backward_project / to(device)。

    主要属性:
      image_size, proj_size, num_proj, start_angle, raw_reso,
      forward_projector, fbp

    主要方法:
      forward_project, backward_project, to

    调用方:
      train_predictor.main、precompute_projections.precompute_one、infer（按需）
    """

    def __init__(self, image_size, proj_size, num_proj):
        """按体素尺寸、探测器尺寸与视角数初始化正/反投影器。"""
        self.image_size = image_size
        self.proj_size = proj_size
        self.num_proj = num_proj
        self.start_angle = np.pi / float(self.num_proj * 2.0) * (self.num_proj - 1.0)
        #self.start_angle = np.pi / 2

        self.raw_reso = 0.7

        # Initialize required parameters for image, view, detector
        geo_param = Initialization_ConeBeam(image_size=self.image_size,
                                            num_proj=self.num_proj,
                                            start_angle=self.start_angle,
                                            proj_size=self.proj_size,
                                            raw_reso=self.raw_reso)
        # Forward projection function
        self.forward_projector = Projection_ConeBeam(geo_param)

        # Filtered back-projection
        self.fbp = FBP_ConeBeam(geo_param)

    def forward_project(self, volume):
        """
        体素 → 投影 sinogram。

        Args:
            volume: (B, C, img_x, img_y, img_z) 或与 ODL 约定一致的布局

        调用方:
            train_predictor.compute_losses、precompute_projections.precompute_one
        """
        proj_data = self.forward_projector(volume)

        return proj_data

    def backward_project(self, projs):
        """
        投影 → FBP 重建体。

        Args:
            projs: (B, num_proj, proj_size_h, proj_size_w)

        调用方:
            precompute_projections.precompute_one（写 .pt 的 fbp）
        """
        volume = self.fbp(projs)

        return volume

    def to(self, device):
        """
        将前向/FBP 算子移至指定 device。

        调用方:
            train_predictor.main
        """
        self.forward_projector = self.forward_projector.to(device)
        self.fbp = self.fbp.to(device)
        return self


def conebeam_start_angle(num_proj):
    """与 ConeBeam3DProjector 一致的半圈扫描起始角。"""
    n = float(num_proj)
    return np.pi / (n * 2.0) * (n - 1.0)


def conebeam_view_angles(num_proj, start_angle=None):
    """
    稠密扫描的均匀角度中点（对齐 ODL uniform_partition 的 cell midpoints）。

    调用方: resolve_train_view_indices
    """
    n = int(num_proj)
    if start_angle is None:
        start_angle = conebeam_start_angle(n)
    return start_angle + (np.arange(n, dtype=np.float64) + 0.5) * (np.pi / n)


def subsample_view_indices(n_full, n_sub, view_indices=None):
    """从稠密 sinogram 用 linspace 均匀取 n_sub 个视角下标。"""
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


def resolve_train_view_indices(n_full, n_train, view_indices=None):
    """
    将训练视角映射到稠密 precompute 下标：取原生稀疏均匀几何最近邻角度。

    若最近邻去重后不足 n_train，回退到 linspace 均匀采样。

    调用方: build_projector_for_train、prepare_sparse_views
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
    """
    构建训练用均匀稀疏投影器（视角数 = train_num_proj = num_views）。

    稠密 sinogram 按最近邻角度选取行；避免 nonuniform_partition 的 FBP 不稳定。

    Returns:
        (projector, view_indices ndarray)

    调用方: train_predictor.main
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
    """子采样 sinogram [B,n,H,W] → min-max 归一化 FBP [B,1,z,y,x]。"""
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
    """按 patient_id 缓存重算后的稀疏视角 FBP（存 CPU）。"""

    def __init__(self):
        self._store = {}

    def get_batch(self, patient_ids, device):
        keys = [str(pid) for pid in patient_ids]
        if not keys or any(k not in self._store for k in keys):
            return None
        return torch.stack(
            [self._store[k].to(device, non_blocking=True) for k in keys],
            dim=0,
        )

    def put_batch(self, patient_ids, fbp_batch):
        for pid, fbp in zip(patient_ids, fbp_batch):
            self._store[str(pid)] = fbp.detach().to('cpu')


def prepare_sparse_views(sinogram, fbp, projector, config, patient_ids=None, fbp_cache=None):
    """
    若缓存 sinogram 视角多于训练 num_views：均匀/最近邻子采样并重算 FBP。

    调用方: train_one_epoch / validate / save_reference_val_images / log_pure_init_baseline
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
            f'Precompute with configs/*.yaml num_proj >= training num_views.'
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
