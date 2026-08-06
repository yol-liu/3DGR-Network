"""CT 重建多病例 Dataset 与相关张量工具。

从预计算的 ``.pt`` 文件加载正弦图、FBP、GT 体数据与坐标网格，
供 3DGR-Network 训练与评估使用。
"""

import os
import glob

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def load_preprocessed_npz(npz_path, img_size=None):
    """加载预处理 npz，转为 PyTorch 体张量 ``[1, z, y, x, 1]``。

    支持 ``ct_volume``（LUNA16）与旧版 ``aapm_3d_ct`` 键名。

    Args:
        npz_path: npz 文件路径。
        img_size: 可选目标尺寸 ``[z, y, x]``；不一致时三线性插值。

    Returns:
        torch.Tensor: 形状 ``[1, z, y, x, 1]`` 的 float 张量。
    """
    data = np.load(npz_path)
    if 'ct_volume' in data:
        image = data['ct_volume'].astype(np.float32)
    elif 'aapm_3d_ct' in data:
        image = data['aapm_3d_ct'].astype(np.float32)
        if img_size is None:
            raise ValueError('img_size required for aapm_3d_ct npz')
        center_idx = int(image.shape[0] / 2)
        num_slice = int(img_size[0] / 2)
        image = image[center_idx - num_slice:center_idx + num_slice]
        if image.shape[1] != image.shape[2]:
            pad = int((image.shape[1] - image.shape[2]) / 2)
            zpad = np.zeros([image.shape[0], image.shape[1], pad], dtype=np.float32)
            image = np.concatenate([zpad, image, zpad], axis=-1)
        t = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        t = F.interpolate(
            t, size=(img_size[1], img_size[2]), mode='bilinear', align_corners=False,
        )
        image = (t / (t.max() + 1e-8)).squeeze(0).numpy()
    else:
        raise KeyError(f'No ct_volume/aapm_3d_ct in {npz_path}')

    if img_size is not None and tuple(image.shape) != tuple(img_size):
        t = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        d, h, w = img_size
        t = F.interpolate(t, size=(d, h, w), mode='trilinear', align_corners=False)
        image = t.squeeze(0).squeeze(0).numpy()

    return torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)


def load_and_preprocess_volume(npz_path, img_size):
    """加载 npz 体数据并转为 PyTorch 张量。

    Args:
        npz_path: npz 文件路径。
        img_size: 目标体素尺寸 ``[z, y, x]``。

    Returns:
        torch.Tensor: 形状 ``[1, z, y, x, 1]`` 的体数据。
        支持 LUNA16 ``ct_volume`` 与 AAPM ``aapm_3d_ct`` 两种键名。
    """
    return load_preprocessed_npz(npz_path, img_size=img_size)


def load_raw_sinogram(sinogram, stored_scale=0.0):
    """返回未归一化的原始正弦图。

    若预计算阶段将正弦图除以 ``scale`` 后存入 ``[0, 1]``，则在此还原。

    Args:
        sinogram: 正弦图张量。
        stored_scale: 预存缩放因子；为 0 表示无需还原。

    Returns:
        torch.Tensor: 原始量纲的正弦图。
    """
    scale = float(stored_scale)
    if scale > 0 and sinogram.max() <= 1.01:
        return sinogram * scale
    return sinogram


def tensor_value_range(tensor):
    """计算张量在归一化前的标量最小/最大值。

    Args:
        tensor: 输入张量。

    Returns:
        tuple[float, float]: ``(min, max)``。
    """
    t = tensor.detach().float()
    return float(t.min()), float(t.max())


def normalize_tensor_minmax(tensor, vmin, vmax, eps=1e-8):
    """按给定 min/max 将张量线性映射到 ``[0, 1]``。

    Args:
        tensor: 输入张量。
        vmin: 最小值。
        vmax: 最大值。
        eps: 防止除零的小常数。

    Returns:
        torch.Tensor: 归一化后的张量。
    """
    return (tensor - vmin) / (vmax - vmin + eps)


def _normalize_fbp_shape(fbp):
    """统一 FBP 张量形状为 ``[1, z, y, x]``，供网络输入使用。

    Args:
        fbp: 形状为 ``[1, 1, z, y, x]`` 或 ``[1, z, y, x]`` 的张量。

    Returns:
        torch.Tensor: 形状 ``[1, z, y, x]`` 的 float 张量。
    """
    fbp = fbp.float()
    if fbp.dim() == 5 and fbp.shape[0] == 1:
        fbp = fbp.squeeze(0)
    return fbp


def create_grid_3d(d, h, w):
    """生成归一化体素中心坐标网格 ``[D, H, W, 3]``，顺序 ``[z, y, x]``。

    Args:
        d, h, w: 体素尺寸。

    Returns:
        torch.Tensor: float32 坐标网格，取值 ``[0, 1]``。
    """
    zz = torch.linspace(0.0, 1.0, int(d))
    yy = torch.linspace(0.0, 1.0, int(h))
    xx = torch.linspace(0.0, 1.0, int(w))
    z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
    return torch.stack([z, y, x], dim=-1)


def resolve_voxel_grid(data, gt_volume, grid_cache=None):
    """从 ``.pt`` 取 ``grid``；缺失时按 ``img_size`` 或 ``gt_volume`` 形状生成。

    Args:
        data: 预计算字典。
        gt_volume: GT 体 ``[z, y, x, 1]`` 或 ``[z, y, x]``。
        grid_cache: 可选 ``{(d,h,w): grid}`` 缓存，避免重复生成。

    Returns:
        torch.Tensor: ``[z, y, x, 3]`` float 网格。
    """
    grid = data.get('grid')
    if torch.is_tensor(grid):
        return grid.float()

    if data.get('img_size') is not None:
        size = tuple(int(x) for x in data['img_size'])
    else:
        size = (
            int(gt_volume.shape[0]),
            int(gt_volume.shape[1]),
            int(gt_volume.shape[2]),
        )

    if grid_cache is not None and size in grid_cache:
        return grid_cache[size]
    grid = create_grid_3d(*size)
    if grid_cache is not None:
        grid_cache[size] = grid
    return grid


class CTReconDataset(Dataset):
    """多病例 CT 重建 Dataset，用于 3DGR-Network 训练。

    期望 ``precomputed_dir`` 下存在预计算的 ``{case_id}.pt``，字段包括：
    ``sinogram``、``fbp``、``gt_volume``、``patient_id``；``grid`` 可选，
    缺失时按 ``img_size`` / ``gt_volume.shape`` 现场生成。
    体数据布局为 ``[z, y, x]``；网格最后一维为 ``[z, y, x]`` 坐标。
    可选范围元数据：``sinogram_min/max``、``fbp_min/max``、``gt_volume_min/max``。
    当 ``fbp_normalized=True`` 时，FBP 以 min-max 归一化至 ``[0, 1]`` 存储。
    """

    def __init__(self, precomputed_dir, split='train', split_lists=None):
        """初始化 Dataset。

        Args:
            precomputed_dir: 预计算 ``.pt`` 文件目录。
            split: 划分名称，如 ``'train'`` / ``'val'`` / ``'test'``。
            split_lists: 可选，``{split: [patient_id, ...]}`` 字典；
                为 ``None`` 时加载目录下全部 ``*.pt``。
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
                f'No .pt files in {precomputed_dir} for split={split}.'
            )
        self._grid_cache = {}

    def __len__(self):
        """返回样本数量。"""
        return len(self.files)

    def __getitem__(self, idx):
        """加载单个病例样本。

        Args:
            idx: 样本索引。

        Returns:
            dict: 包含 ``sinogram``、``fbp``、``gt_volume``、``grid``、
                ``patient_id`` 的字典。
        """
        try:
            data = torch.load(self.files[idx], map_location='cpu', weights_only=False)
        except TypeError:
            data = torch.load(self.files[idx], map_location='cpu')
        gt_volume = data['gt_volume'].float()
        return {
            'sinogram': load_raw_sinogram(
                data['sinogram'].float(),
                float(data.get('sinogram_scale', 0.0)),
            ),
            'fbp': _normalize_fbp_shape(data['fbp']),
            'gt_volume': gt_volume,
            'grid': resolve_voxel_grid(data, gt_volume, self._grid_cache),
            'patient_id': data.get('patient_id', os.path.basename(self.files[idx])),
        }


def collate_ct_batch(batch):
    """将 ``CTReconDataset`` 样本列表拼成 batch。

    Args:
        batch: ``__getitem__`` 返回的字典列表。

    Returns:
        tuple: ``(sinogram, fbp, gt_volume, grid, patient_ids)``。
    """
    sinogram = torch.stack([b['sinogram'] for b in batch], dim=0)
    fbp = torch.stack([b['fbp'] for b in batch], dim=0)
    gt_volume = torch.stack([b['gt_volume'] for b in batch], dim=0)
    grid = torch.stack([b['grid'] for b in batch], dim=0)
    patient_ids = [b['patient_id'] for b in batch]
    return sinogram, fbp, gt_volume, grid, patient_ids
