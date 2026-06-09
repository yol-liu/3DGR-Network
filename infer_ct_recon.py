import os

import argparse



import torch

import numpy as np



from utils import get_config, save_image_3d

from data import create_grid_3d

from ct_geometry_projector import ConeBeam3DProjector

from models.gaussian_predictor import CTGaussianPredictor

from models.gaussian_model import GaussianModel

from models.gaussian_refiner import refine_gaussians, normalize_volume

from models.ct_recon_pipeline import compute_psnr_ssim, volume_to_projector_input

from datasets.ct_recon_dataset import load_and_preprocess_volume, load_raw_sinogram


def load_precomputed_or_build(npz_path, config, device):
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
    fbp = projector.backward_project(sinogram).unsqueeze(1).transpose(1, 4)
    grid = create_grid_3d(*img_size).unsqueeze(0).to(device)
    return sinogram.squeeze(0), fbp.squeeze(0).permute(3, 0, 1, 2), volume.squeeze(0), grid.squeeze(0)





def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--config', type=str, default='configs/predictor.yaml')

    parser.add_argument('--checkpoint', type=str, required=True)

    parser.add_argument('--input', type=str, required=True, help='npz path or precomputed .pt')

    parser.add_argument('--output_path', type=str, default='.')

    parser.add_argument('--refine', action='store_true')

    opts = parser.parse_args()



    config = get_config(opts.config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    img_size = tuple(config['img_size'])



    ckpt = torch.load(opts.checkpoint, map_location=device)

    predictor = CTGaussianPredictor(

        num_gaussians=config['num_gaussian'],

        start_ratio=config.get('start', 0.15),

        air_threshold=config.get('air_threshold', 0.05),

        ini_sigma=config.get('ini_sigma', 0.15),

        base_ch=config.get('unet_base_ch', 16),

        xyz_offset_scale=config.get('xyz_offset_scale', 0.15),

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



    if opts.refine:

        refine_config = dict(config)

        refine_config['gaussian_train_steps'] = config.get('refine_iters', 500)

        volume, stats = refine_gaussians(

            pred,

            grid.to(device),

            sinogram.to(device),

            projector,

            refine_config,

            detach_init=False,

        )

        print(f'Refine done | gaussians {stats["num_gaussians"]} | inner_loss {stats["inner_loss"]:.6f}')

    else:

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

