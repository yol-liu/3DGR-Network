"""
Prepare LUNA16 for 3DGR-Network.

Steps:
  1. Read .mhd/.raw from /data/LUNA16/subset*
  2. Extract center 100 slices, resize XY to 128x128, normalize HU
  3. Save {case_id}.npz under data/luna16_npz/
  4. Write data/luna16_manifest.yaml (subset0-7 train, subset8 val, subset9 test)

Usage:
  python scripts/prepare_luna16.py
  python scripts/prepare_luna16.py --luna_root /data/LUNA16 --max_cases 2  # debug
  python scripts/precompute_projections.py --config configs/predictor_luna16.yaml
"""
import os
import sys
import argparse
from tqdm import tqdm
import yaml
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from datasets.luna16_io import (
    list_luna16_cases,
    load_mhd_volume,
    preprocess_luna16_volume,
    subset_split_name,
)


def assign_split(subset_name):
    idx = subset_split_name(subset_name)
    if idx <= 7:
        return 'train'
    if idx == 8:
        return 'val'
    if idx == 9:
        return 'test'
    raise ValueError(subset_name)


def compute_proj_size(img_size, ref_size=(512, 512), ref_proj=(769, 2304)):
    """Scale detector size proportionally to XY resolution."""
    scale = img_size[1] / ref_size[0]
    return [max(32, int(ref_proj[0] * scale)), max(32, int(ref_proj[1] * scale))]


def convert_one(case, out_dir, img_size, num_slices, hu_min, hu_max, skip_existing):
    out_path = os.path.join(out_dir, f"{case['id']}.npz")
    if skip_existing and os.path.isfile(out_path):
        return out_path, None

    volume, meta = load_mhd_volume(case['mhd_path'])
    processed = preprocess_luna16_volume(
        volume, img_size, num_slices=num_slices, hu_min=hu_min, hu_max=hu_max,
    )

    np.savez_compressed(
        out_path,
        ct_volume=processed.astype(np.float32),
        axis_order=np.array(['z', 'y', 'x']),
        subset=case['subset'],
        case_id=case['id'],
        source_mhd=case['mhd_path'],
        original_shape=np.array(volume.shape, dtype=np.int32),
        dim_size=meta.get('DimSize', ''),
        element_spacing=meta.get('ElementSpacing', ''),
    )
    return out_path, processed.shape


def main():
    parser = argparse.ArgumentParser(description='Prepare LUNA16 npz + manifest for 3DGR-Network')
    parser.add_argument('--luna_root', type=str, default='/data/LUNA16')
    parser.add_argument('--output_dir', type=str, default=os.path.join(ROOT, 'data/luna16_npz'))
    parser.add_argument('--manifest_path', type=str, default=os.path.join(ROOT, 'data/luna16_manifest.yaml'))
    parser.add_argument('--img_size', type=int, nargs=3, default=[100, 128, 128],
                        help='Volume shape [z, y, x]')
    parser.add_argument('--num_slices', type=int, default=100, help='Center slices to extract before resize')
    parser.add_argument('--hu_min', type=float, default=-1000.0)
    parser.add_argument('--hu_max', type=float, default=400.0)
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--max_cases', type=int, default=None, help='Debug: limit number of cases')
    args = parser.parse_args()

    img_size = list(args.img_size)
    os.makedirs(args.output_dir, exist_ok=True)

    all_cases = list_luna16_cases(args.luna_root)
    if args.max_cases is not None:
        all_cases = all_cases[:args.max_cases]

    splits = {'train': [], 'val': [], 'test': []}
    case_entries = []
    failed = []

    print(f'Found {len(all_cases)} LUNA16 cases under {args.luna_root}')
    for case in tqdm(all_cases, desc='Converting mhd->npz'):
        split = assign_split(case['subset'])
        try:
            out_path, shape = convert_one(
                case, args.output_dir, img_size, args.num_slices,
                args.hu_min, args.hu_max, args.skip_existing,
            )
            splits[split].append(case['id'])
            case_entries.append({
                'id': case['id'],
                'path': out_path,
                'subset': case['subset'],
                'split': split,
            })
            if shape is not None:
                tqdm.write(f"OK {case['id']} | {case['subset']} -> {shape}")
        except Exception as e:
            failed.append((case['id'], str(e)))
            tqdm.write(f'FAIL {case["id"]}: {e}')

    proj_size = compute_proj_size(img_size)
    manifest = {
        'experiment': 'luna16_network',
        'luna_root': args.luna_root,
        'data_root': args.output_dir,
        'precomputed_dir': os.path.join(ROOT, 'data/luna16_precomputed'),
        'img_size': img_size,
        'num_slices': args.num_slices,
        'hu_window': [args.hu_min, args.hu_max],
        'num_proj': 20,
        'proj_size': proj_size,
        'splits': splits,
        'cases': case_entries,
        'failed': [{'id': i, 'error': err} for i, err in failed],
    }

    with open(args.manifest_path, 'w') as f:
        yaml.dump(manifest, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    print('\n=== Summary ===')
    print(f'npz dir:       {args.output_dir}')
    print(f'manifest:      {args.manifest_path}')
    print(f'train/val/test: {len(splits["train"])}/{len(splits["val"])}/{len(splits["test"])}')
    print(f'failed:        {len(failed)}')
    print(f'proj_size:     {proj_size}')
    print('\nNext step:')
    print(f'  python scripts/precompute_projections.py --config configs/predictor_luna16.yaml')


if __name__ == '__main__':
    main()
