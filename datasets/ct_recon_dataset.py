"""
CT 重建训练/推理数据集与批处理工具。

主要功能：
  - 加载 scripts/precompute_projections.py 预计算的 .pt 样本
  - 提供 sinogram / FBP / GT 体 / 3D 网格等张量工具函数
  - PyTorch Dataset 与 collate 函数供 DataLoader 使用

被调用方：
  - train_predictor.py（CTReconDataset、collate_ct_batch）
  - infer_ct_recon.py（load_and_preprocess_volume 等工具函数）
  - scripts/precompute_projections.py（load_and_preprocess_volume 等）
"""
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from data import create_grid_3d
from datasets.luna16_io import load_preprocessed_npz


def load_and_preprocess_volume(npz_path, img_size):
    """
    从 npz 加载体数据，返回 torch [1, z, y, x, 1]。

    支持 LUNA16 ct_volume 与 AAPM aapm_3d_ct 两种格式。

    调用方:
      - scripts/precompute_projections.precompute_one
      - infer_ct_recon.load_precomputed_or_build（无预计算 .pt 时在线构建）
    """
    return load_preprocessed_npz(npz_path, img_size=img_size)


def load_raw_sinogram(sinogram, stored_scale=0.0):
    """
    还原未归一化的 sinogram；兼容旧版预计算将 sinogram/scale 存储的做法。

    调用方:
      - CTReconDataset.__getitem__
      - infer_ct_recon.load_precomputed_or_build、main
    """
    scale = float(stored_scale)
    if scale > 0 and sinogram.max() <= 1.01:
        return sinogram * scale
    return sinogram


def tensor_value_range(tensor):
    """
    返回张量的标量 (min, max)，用于 min-max 归一化前记录范围。

    调用方: scripts/precompute_projections.precompute_one、infer_ct_recon.load_precomputed_or_build
    """
    t = tensor.detach().float()
    return float(t.min()), float(t.max())


def normalize_tensor_minmax(tensor, vmin, vmax, eps=1e-8):
    """
    用给定 min/max 将张量线性映射到 [0, 1]。

    调用方: scripts/precompute_projections.precompute_one、infer_ct_recon.load_precomputed_or_build
    """
    return (tensor - vmin) / (vmax - vmin + eps)


def _normalize_fbp_shape(fbp):
    """
    统一 FBP 张量形状为 [1, z, y, x]，供网络输入。

    调用方: CTReconDataset.__getitem__
    """
    fbp = fbp.float()
    if fbp.dim() == 5 and fbp.shape[0] == 1:
        fbp = fbp.squeeze(0)
    return fbp


class CTReconDataset(Dataset):
    """
    多病例 CT 重建数据集，供 3DGR-Network 训练与验证使用。

    主要属性:
      - precomputed_dir: 预计算 .pt 文件目录
      - files: 当前 split 对应的 .pt 路径列表

    主要方法:
      - __getitem__: 返回 sinogram、fbp、gt_volume、grid、patient_id
      - __len__: 样本数量

    期望 .pt 格式（由 scripts/precompute_projections.py 生成）:
      {case_id}.pt → sinogram, fbp, gt_volume, grid, patient_id
      体布局 [z, y, x]；grid 末维 [z, y, x]
      可选范围元数据: sinogram_min/max, fbp_min/max, gt_volume_min/max
      fbp 在 fbp_normalized=True 时已 min-max 归一化到 [0, 1]

    被调用方: train_predictor.main（train/val DataLoader）
    """

    def __init__(self, precomputed_dir, split='train', split_lists=None):
        """
        Args:
            precomputed_dir: 预计算 .pt 目录
            split: 'train' / 'val' / 'test'
            split_lists: manifest 中的 splits 字典，按 case id 过滤文件
        """
        self.precomputed_dir = precomputed_dir
        if split_lists is not None:
            ids = split_lists.get(split, [])
            self.files = [os.path.join(precomputed_dir, f'{pid}.pt') for pid in ids]
        else:
            self.files = sorted(glob.glob(os.path.join(precomputed_dir, '*.pt')))
        self.files = [f for f in self.files if os.path.isfile(f)]
        if len(self.files) == 0:
            raise FileNotFoundError(
                f'No .pt files in {precomputed_dir} for split={split}. '
                f'Run scripts/precompute_projections.py first.'
            )

    def __len__(self):
        """返回当前 split 样本数。调用方: DataLoader。"""
        return len(self.files)

    def __getitem__(self, idx):
        """
        加载单个预计算样本。

        Returns:
            dict: sinogram, fbp, gt_volume, grid, patient_id

        调用方: train_predictor DataLoader 迭代
        """
        try:
            data = torch.load(self.files[idx], map_location='cpu', weights_only=False)
        except TypeError:
            data = torch.load(self.files[idx], map_location='cpu')
        return {
            'sinogram': load_raw_sinogram(
                data['sinogram'].float(),
                float(data.get('sinogram_scale', 0.0)),
            ),
            'fbp': _normalize_fbp_shape(data['fbp']),
            'gt_volume': data['gt_volume'].float(),
            'grid': data['grid'].float(),
            'patient_id': data.get('patient_id', os.path.basename(self.files[idx])),
        }


def collate_ct_batch(batch):
    """
    将 CTReconDataset 样本列表堆叠为 batch 张量。

    Returns:
        sinogram, fbp, gt_volume, grid, patient_ids

    调用方: train_predictor.main（DataLoader collate_fn）
    """
    sinogram = torch.stack([b['sinogram'] for b in batch], dim=0)
    fbp = torch.stack([b['fbp'] for b in batch], dim=0)
    gt_volume = torch.stack([b['gt_volume'] for b in batch], dim=0)
    grid = torch.stack([b['grid'] for b in batch], dim=0)
    patient_ids = [b['patient_id'] for b in batch]
    return sinogram, fbp, gt_volume, grid, patient_ids
