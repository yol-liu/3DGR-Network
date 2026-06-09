import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from data import create_grid_3d
from datasets.luna16_io import load_preprocessed_npz


def load_and_preprocess_volume(npz_path, img_size):
    """Load npz volume -> torch [1, D, H, W, 1]. Supports LUNA16 ct_volume and AAPM aapm_3d_ct."""
    return load_preprocessed_npz(npz_path, img_size=img_size)


def load_raw_sinogram(sinogram, stored_scale=0.0):
    """Return raw (unnormalized) sinogram; undo legacy precompute that stored sinogram/scale."""
    scale = float(stored_scale)
    if scale > 0 and sinogram.max() <= 1.01:
        return sinogram * scale
    return sinogram


class CTReconDataset(Dataset):
    """
    Multi-patient CT dataset for 3DGR-Network training.

    Expects precomputed .pt files from scripts/precompute_projections.py:
        {case_id}.pt -> sinogram, fbp, gt_volume, grid, patient_id
    """

    def __init__(self, precomputed_dir, split='train', split_lists=None):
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
        return len(self.files)

    def __getitem__(self, idx):
        try:
            data = torch.load(self.files[idx], map_location='cpu', weights_only=False)
        except TypeError:
            data = torch.load(self.files[idx], map_location='cpu')
        return {
            'sinogram': load_raw_sinogram(
                data['sinogram'].float(),
                float(data.get('sinogram_scale', 0.0)),
            ),
            'fbp': data['fbp'].float(),
            'gt_volume': data['gt_volume'].float(),
            'grid': data['grid'].float(),
            'patient_id': data.get('patient_id', os.path.basename(self.files[idx])),
        }


def collate_ct_batch(batch):
    sinogram = torch.stack([b['sinogram'] for b in batch], dim=0)
    fbp = torch.stack([b['fbp'] for b in batch], dim=0)
    gt_volume = torch.stack([b['gt_volume'] for b in batch], dim=0)
    grid = torch.stack([b['grid'] for b in batch], dim=0)
    patient_ids = [b['patient_id'] for b in batch]
    return sinogram, fbp, gt_volume, grid, patient_ids
