"""
离线预计算 CT 投影数据：sinogram / FBP / GT / grid。

主要功能：
  - 从 npz 体数据经 ConeBeam3DProjector 生成 sinogram 与 FBP
  - 记录 min/max 范围，FBP min-max 归一化
  - 保存 {case_id}.pt 供 CTReconDataset 与训练使用

被调用方：
  - 命令行: python scripts/precompute_projections.py --config configs/predictor_luna16.yaml
  - 下游: train_predictor.py（CTReconDataset 读取 .pt）

Usage:
  python scripts/precompute_projections.py --config configs/predictor_luna16.yaml
  python scripts/precompute_projections.py --config configs/predictor_luna16.yaml --max_cases 8 --force
"""
import os
import sys
import argparse

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils import get_config
from data import create_grid_3d
from ct_geometry_projector import ConeBeam3DProjector
from datasets.ct_recon_dataset import (
    load_and_preprocess_volume,
    normalize_tensor_minmax,
    tensor_value_range,
)


def volume_to_projector(volume):
    """
    将体数据 [B, z, y, x, 1] 转为 ConeBeam3DProjector 所需的 ODL 布局 [B, x, y, z]。

    调用方: precompute_one
    """
    return volume.squeeze(-1).permute(0, 3, 2, 1)


def load_config(config_path):
    """
    从 YAML 加载配置字典。

    调用方: main
    """
    with open(config_path, 'r') as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def resolve_cases(config, split_filter=None):
    """
    从 manifest 或 data_root 解析待预计算病例列表。

    Args:
        split_filter: 逗号分隔的 split 名（如 'train,val'），None 表示全部

    调用方: main
    """
    if config.get('manifest_path') and os.path.isfile(config['manifest_path']):
        with open(config['manifest_path'], 'r') as f:
            manifest = yaml.load(f, Loader=yaml.FullLoader)
        if 'splits' in manifest and split_filter:
            ids = set()
            for sp in split_filter.split(','):
                ids.update(manifest['splits'].get(sp.strip(), []))
            cases = [c for c in manifest.get('cases', []) if c['id'] in ids]
        else:
            cases = manifest.get('cases', [])
        if not cases and manifest.get('data_root'):
            for fn in sorted(os.listdir(manifest['data_root'])):
                if fn.endswith('.npz'):
                    cases.append({'id': os.path.splitext(fn)[0], 'path': os.path.join(manifest['data_root'], fn)})
        return cases

    cases = config.get('cases', [])
    if not cases:
        data_root = config.get('data_root', os.path.join(ROOT, 'data'))
        for fn in sorted(os.listdir(data_root)):
            if fn.endswith('.npz'):
                cases.append({'id': os.path.splitext(fn)[0], 'path': os.path.join(data_root, fn)})
    return cases


def precompute_one(npz_path, case_id, config, out_dir, device='cuda'):
    """
    对单个 npz 病例执行正/反投影并保存 .pt 包。

    保存字段: sinogram, fbp（归一化）, gt_volume, grid, patient_id 及 min/max 元数据。

    调用方: main 批量循环
    """
    img_size = tuple(config['img_size'])
    volume = load_and_preprocess_volume(npz_path, img_size).to(device)

    projector = ConeBeam3DProjector(img_size, config['proj_size'], config['num_proj'])
    sinogram_raw = projector.forward_project(volume_to_projector(volume))
    fbp_raw = projector.backward_project(sinogram_raw)
    fbp_vol = fbp_raw.permute(0, 3, 2, 1).unsqueeze(1)

    gt_volume = volume.squeeze(0)
    sinogram = sinogram_raw.squeeze(0)

    gt_min, gt_max = tensor_value_range(gt_volume)
    sinogram_min, sinogram_max = tensor_value_range(sinogram)
    fbp_min, fbp_max = tensor_value_range(fbp_vol)

    fbp_norm = normalize_tensor_minmax(fbp_vol, fbp_min, fbp_max)

    grid = create_grid_3d(*img_size).unsqueeze(0)

    pack = {
        'sinogram': sinogram.cpu(),
        'sinogram_min': sinogram_min,
        'sinogram_max': sinogram_max,
        'fbp': fbp_norm.squeeze(0).cpu(),
        'fbp_min': fbp_min,
        'fbp_max': fbp_max,
        'fbp_normalized': True,
        'gt_volume': gt_volume.cpu(),
        'gt_volume_min': gt_min,
        'gt_volume_max': gt_max,
        'grid': grid.squeeze(0).cpu(),
        'axis_order': ['z', 'y', 'x'],
        'patient_id': case_id,
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{case_id}.pt')
    torch.save(pack, out_path)
    print(f'Saved {out_path} | sinogram {pack["sinogram"].shape} | fbp {pack["fbp"].shape}')
    return out_path


def main():
    """
    批量预计算投影数据的主入口。

    命令行: python scripts/precompute_projections.py --config configs/predictor_luna16.yaml
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join(ROOT, 'configs/predictor.yaml'))
    parser.add_argument('--split', type=str, default=None, help='train,val,test or comma-separated')
    parser.add_argument('--precomputed_dir', type=str, default=None, help='override config precomputed_dir')
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--force', action='store_true', help='overwrite existing .pt files')
    parser.add_argument('--max_cases', type=int, default=None, help='only precompute first N cases')
    args = parser.parse_args()
    if args.force:
        args.skip_existing = False

    config = load_config(args.config)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = args.precomputed_dir or config['precomputed_dir']

    cases = resolve_cases(config, split_filter=args.split)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    print(f'Precomputing {len(cases)} cases -> {out_dir}')

    for case in cases:
        npz_path = case['path'] if 'path' in case else os.path.join(config['data_root'], f"{case['id']}.npz")
        case_id = case.get('id', os.path.splitext(os.path.basename(npz_path))[0])
        out_path = os.path.join(out_dir, f'{case_id}.pt')
        if args.skip_existing and os.path.isfile(out_path):
            print(f'Skip existing {out_path}')
            continue
        if not os.path.isfile(npz_path):
            print(f'Missing npz: {npz_path}')
            continue
        try:
            precompute_one(npz_path, case_id, config, out_dir, device=device)
        except Exception as e:
            print(f'Failed {case_id}: {e}')


if __name__ == '__main__':
    main()
