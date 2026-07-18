"""
单病例 CT 重建推理脚本。

主要功能：
  - 加载训练好的 CTGaussianPredictor checkpoint
  - 从预计算 .pt 或原始 npz 获取 sinogram / FBP / GT / grid
  - Gaussian 体素化重建，计算 PSNR/SSIM 并保存体与切片图

被调用方：
  - 命令行: python infer_ct_recon.py --checkpoint ... --input ...
"""
import os
import argparse

import torch
import numpy as np

from utils import get_config, save_image_3d
from data import create_grid_3d
from ct_geometry_projector import ConeBeam3DProjector
from models.gaussian_predictor import CTGaussianPredictor, gaussian_grid_for_output_level
from models.gaussian_model import GaussianModel
from models.recon_utils import compute_psnr_ssim, normalize_volume, volume_to_projector_input, fbp_to_volume_zyx
from datasets.ct_recon_dataset import (
    load_and_preprocess_volume,
    load_raw_sinogram,
    normalize_tensor_minmax,
    tensor_value_range,
)


def load_precomputed_or_build(npz_path, config, device):
    """
    优先加载预计算 .pt；不存在则从 npz 在线投影生成 sinogram/FBP/grid。

    Returns:
        sinogram, fbp, gt_volume, grid（均已去掉 batch 维或适配推理）

    调用方: main（输入为 npz 时）
    """
    case_id = os.path.splitext(os.path.basename(npz_path))[0]
    pt_path = os.path.join(config['precomputed_dir'], f'{case_id}.pt')
    if os.path.isfile(pt_path):
        data = torch.load(pt_path, map_location=device)
        sinogram = load_raw_sinogram(
            data['sinogram'].float(),
            float(data.get('sinogram_scale', 0.0)),
        )
        return sinogram, data['fbp'], data['gt_volume'], data['grid']

    img_size = tuple(config['img_size'])
    volume = load_and_preprocess_volume(npz_path, img_size).to(device)
    projector = ConeBeam3DProjector(img_size, config['proj_size'], config['num_proj'])
    sinogram = projector.forward_project(volume_to_projector_input(volume))
    fbp_raw = projector.backward_project(sinogram)
    fbp_vol = fbp_to_volume_zyx(fbp_raw)
    fbp_min, fbp_max = tensor_value_range(fbp_vol)
    fbp_norm = normalize_tensor_minmax(fbp_vol, fbp_min, fbp_max)
    grid = create_grid_3d(*img_size).unsqueeze(0).to(device)
    return sinogram.squeeze(0), fbp_norm.squeeze(0), volume.squeeze(0), grid.squeeze(0)


def main():
    """
    推理主流程：加载模型 → 读取输入 → 预测 Gaussian → 体素化 → 评估并保存。

    命令行入口: python infer_ct_recon.py --checkpoint ... --input ...
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/predictor.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True, help='npz path or precomputed .pt')
    parser.add_argument('--output_path', type=str, default='.')
    opts = parser.parse_args()

    config = get_config(opts.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    img_size = tuple(config['img_size'])

    ckpt = torch.load(opts.checkpoint, map_location=device)
    unet_output_level = config.get('unet_output_level', 'enc1')
    gaussian_grid = config.get('gaussian_grid_size')
    if gaussian_grid is None:
        gaussian_grid = list(gaussian_grid_for_output_level(img_size, unet_output_level))

    predictor = CTGaussianPredictor(
        ini_sigma=config.get('ini_sigma', 0.01),
        ini_intensity=config.get('ini_intensity', 0.04),
        gaussian_grid_size=tuple(gaussian_grid),
        unet_dec_channels=int(config.get('unet_dec_channels', 256)),
        unet_output_level=unet_output_level,
    ).to(device)
    predictor.load_state_dict(ckpt['predictor'])
    predictor.eval()

    projector = ConeBeam3DProjector(img_size, config['proj_size'], config['num_proj'])

    if opts.input.endswith('.pt'):
        data = torch.load(opts.input, map_location=device)
        sinogram = load_raw_sinogram(
            data['sinogram'].float(),
            float(data.get('sinogram_scale', 0.0)),
        )
        fbp, gt, grid = data['fbp'], data['gt_volume'], data['grid']
    else:
        sinogram, fbp, gt, grid = load_precomputed_or_build(opts.input, config, device)

    fbp_b = fbp.unsqueeze(0).to(device)
    grid_b = grid.unsqueeze(0).to(device)
    gt_b = gt.unsqueeze(0).to(device)
    if gt_b.dim() == 4:
        gt_b = gt_b.unsqueeze(-1)

    with torch.no_grad():
        pred_list = predictor(fbp_b, img_size)
    pred = {k: v.detach().clone() for k, v in pred_list[0].items()}

    out_dir = os.path.join(opts.output_path, 'outputs', 'network', 'inference')
    os.makedirs(out_dir, exist_ok=True)

    volume = normalize_volume(GaussianModel.voxelize(
        pred['xyz'], pred['intensity'], pred['scaling'], pred['rotation'], grid_b,
    ))

    psnr, ssim = compute_psnr_ssim(volume, gt_b.to(device))
    print(f'Inference PSNR {psnr:.2f} dB | SSIM {ssim:.4f}')

    slice_idx = list(range(0, img_size[0], max(1, img_size[0] // config.get('display_image_num', 8))))
    save_image_3d(volume, slice_idx, os.path.join(out_dir, f'recon_psnr{psnr:.2f}_ssim{ssim:.4f}.png'))

    vol_np = volume.squeeze().cpu().numpy()
    np.save(os.path.join(out_dir, 'volume.npy'), vol_np)
    print(f'Saved volume to {out_dir}')


if __name__ == '__main__':
    main()
