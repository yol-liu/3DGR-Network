"""
Offline precompute sinogram / FBP / GT for each CT volume.

Usage:
  python scripts/precompute_projections.py --config configs/predictor_luna16.yaml
  python scripts/precompute_projections.py --config configs/predictor_luna16.yaml --split train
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
from datasets.ct_recon_dataset import load_and_preprocess_volume


def volume_to_projector(volume):
    """[B, z, x, y, 1] -> [B, x, y, z] for ConeBeam3DProjector (ODL layout)."""
    return volume.transpose(1, 4).squeeze(1)


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def resolve_cases(config, split_filter=None):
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
    img_size = tuple(config['img_size'])
    volume = load_and_preprocess_volume(npz_path, img_size).to(device)

    projector = ConeBeam3DProjector(img_size, config['proj_size'], config['num_proj'])
    sinogram_raw = projector.forward_project(volume_to_projector(volume))
    sinogram = sinogram_raw
    fbp = projector.backward_project(sinogram_raw)
    fbp = fbp.unsqueeze(1).transpose(1, 4)

    grid = create_grid_3d(*img_size).unsqueeze(0)

    pack = {
        'sinogram': sinogram.squeeze(0).cpu(),
        'fbp': fbp.squeeze(0).permute(3, 0, 1, 2).cpu(),
        'gt_volume': volume.squeeze(0).cpu(),
        'grid': grid.squeeze(0).cpu(),
        'patient_id': case_id,
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{case_id}.pt')
    torch.save(pack, out_path)
    print(f'Saved {out_path} | sinogram {pack["sinogram"].shape} | fbp {pack["fbp"].shape}')
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=os.path.join(ROOT, 'configs/predictor.yaml'))
    parser.add_argument('--split', type=str, default=None, help='train,val,test or comma-separated')
    parser.add_argument('--precomputed_dir', type=str, default=None, help='override config precomputed_dir')
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--force', action='store_true', help='overwrite existing .pt files')
    args = parser.parse_args()
    if args.force:
        args.skip_existing = False

    config = load_config(args.config)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = args.precomputed_dir or config['precomputed_dir']

    cases = resolve_cases(config, split_filter=args.split)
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
