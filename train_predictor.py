import os
import argparse
import shutil
import yaml

import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

from utils import get_config, prepare_sub_folder, save_image_3d
from ct_geometry_projector import ConeBeam3DProjector
from datasets.ct_recon_dataset import CTReconDataset, collate_ct_batch
from models.gaussian_predictor import CTGaussianPredictor
from models.ct_recon_pipeline import CTReconPipeline, compute_psnr_ssim

try:
    import wandb
except ImportError:
    wandb = None


def merge_manifest(config):
    manifest_path = config.get('manifest_path')
    if not manifest_path or not os.path.isfile(manifest_path):
        return config
    with open(manifest_path, 'r') as f:
        manifest = yaml.load(f, Loader=yaml.FullLoader)
    if manifest.get('splits'):
        config['splits'] = manifest['splits']
    for key in ('data_root', 'precomputed_dir', 'img_size', 'proj_size', 'num_proj', 'network', 'experiment'):
        if manifest.get(key) is not None:
            config[key] = manifest[key]
    return config


def train_one_epoch(pipeline, loader, optimizer, config, device, epoch):
    pipeline.train()
    total_loss = 0.0
    n_batches = 0
    accum_steps = max(
        config['batch_size'] // config.get('micro_batch_size', config['batch_size']),
        1,
    )
    optimizer.zero_grad(set_to_none=True)

    for sinogram, fbp, gt, grid, _ in loader:
        sinogram = sinogram.to(device)
        fbp = fbp.to(device)
        gt = gt.to(device)
        grid = grid.to(device)

        init_volumes, pred_list = pipeline.predict_volumes(fbp, grid, tuple(config['img_size']))
        loss, loss_dict = pipeline.compute_losses(
            init_volumes, init_volumes, sinogram, gt, config,
        )
        (loss / accum_steps).backward()

        refined_volumes, refine_stats = pipeline.refine_predictions(
            [{k: v.detach() for k, v in p.items()} for p in pred_list],
            grid, sinogram, config,
        )
        with torch.no_grad():
            _, refined_metrics = pipeline.compute_losses(
                init_volumes, refined_volumes, sinogram, gt, config,
            )
        loss_dict.update({
            'loss_refined': refined_metrics['loss_refined'],
            'loss_proj_refined': refined_metrics['loss_proj_refined'],
            'loss_vol_refined': refined_metrics['loss_vol_refined'],
        })

        n_batches += 1
        if n_batches % accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        num_gs = sum(s['num_gaussians'] for s in refine_stats) / max(len(refine_stats), 1)
        print(
            f'Epoch {epoch} batch {n_batches} | loss {loss.item():.4f} | '
            f'gaussians {num_gs:.0f} | {loss_dict}'
        )

    if n_batches % accum_steps != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return total_loss / max(n_batches, 1)


def _val_slice_indices(config):
    depth = config['img_size'][0]
    n = max(int(config.get('display_image_num', 10)), 1)
    step = max(depth // n, 1)
    return list(range(0, depth, step))[:n]


def _fbp_to_volume(fbp):
    """[B, 1, D, H, W] -> [B, D, H, W, 1] for save_image_3d / metrics."""
    return fbp.permute(0, 2, 3, 4, 1)


@torch.no_grad()
def save_reference_val_images(loader, config, device, image_directory):
    """Save GT and FBP slice montages once (before training)."""
    slice_idx = _val_slice_indices(config)
    max_save = int(config.get('display_image_num', 10))
    saved = 0
    os.makedirs(image_directory, exist_ok=True)

    for _, fbp, gt, _, pid in loader:
        fbp = fbp.to(device)
        gt = gt.to(device)
        gt_b = gt.unsqueeze(-1) if gt.dim() == 4 else gt
        fbp_vol = _fbp_to_volume(fbp)
        for b in range(gt_b.shape[0]):
            if saved >= max_save:
                return
            case_id = str(pid[b]).replace('/', '_')
            gt_path = os.path.join(image_directory, f'{case_id}_gt.png')
            fbp_path = os.path.join(image_directory, f'{case_id}_fbp.png')
            if os.path.isfile(gt_path) and os.path.isfile(fbp_path):
                saved += 1
                continue
            psnr, ssim = compute_psnr_ssim(fbp_vol[b:b + 1], gt_b[b:b + 1])
            save_image_3d(gt_b[b:b + 1], slice_idx, gt_path)
            save_image_3d(fbp_vol[b:b + 1], slice_idx, fbp_path)
            print(f'Ref {pid[b]} | FBP PSNR {psnr:.2f} dB | SSIM {ssim:.4f}')
            saved += 1


@torch.no_grad()
def validate(pipeline, loader, config, device, epoch, image_directory):
    pipeline.eval()
    psnrs, ssims = [], []
    slice_idx = _val_slice_indices(config)
    max_save = int(config.get('display_image_num', 10))
    saved = 0

    val_config = dict(config)
    val_config['gaussian_train_steps'] = config.get(
        'val_gaussian_steps', config.get('gaussian_train_steps', 0),
    )

    for sinogram, fbp, gt, grid, pid in loader:
        sinogram = sinogram.to(device)
        fbp = fbp.to(device)
        gt = gt.to(device)
        grid = grid.to(device)

        init_volumes, pred_list = pipeline.predict_volumes(fbp, grid, tuple(config['img_size']))
        # Inner Gaussian refine needs autograd; @torch.no_grad() disables it globally.
        with torch.enable_grad():
            refined_volumes, _ = pipeline.refine_predictions(
                [{k: v.detach() for k, v in p.items()} for p in pred_list],
                grid, sinogram, val_config,
            )
        volumes = [v.detach() for v in refined_volumes]
        for b, vol in enumerate(volumes):
            gt_b = gt[b:b + 1]
            if gt_b.dim() == 4:
                gt_b = gt_b.unsqueeze(-1)
            psnr, ssim = compute_psnr_ssim(vol, gt_b)
            psnrs.append(psnr)
            ssims.append(ssim)
            print(f'Val {pid[b]} | PSNR {psnr:.2f} dB | SSIM {ssim:.4f}')
            if saved < max_save:
                case_id = str(pid[b]).replace('/', '_')
                save_image_3d(
                    vol,
                    slice_idx,
                    os.path.join(
                        image_directory,
                        f'epoch{epoch:03d}_{case_id}_recon_psnr{psnr:.2f}_ssim{ssim:.4f}.png',
                    ),
                )
                saved += 1

    return sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/predictor.yaml')
    parser.add_argument('--output_path', type=str, default='.')
    opts = parser.parse_args()

    config = merge_manifest(get_config(opts.config))
    cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    output_dir = os.path.join(
        opts.output_path, 'outputs', config.get('network', 'network'), config.get('experiment', 'default'),
    )
    ckpt_dir, image_directory = prepare_sub_folder(output_dir)
    shutil.copy(opts.config, os.path.join(output_dir, 'config.yaml'))

    if wandb is not None and config.get('use_wandb', False):
        wandb.init(project=config.get('wandb_project', '3DGR-Network'), config=config)

    img_size = tuple(config['img_size'])
    projector = ConeBeam3DProjector(img_size, config['proj_size'], config['num_proj'])

    predictor = CTGaussianPredictor(
        num_gaussians=config['num_gaussian'],
        start_ratio=config.get('start', 0.15),
        air_threshold=config.get('air_threshold', 0.05),
        ini_sigma=config.get('ini_sigma', 0.15),
        base_ch=config.get('unet_base_ch', 16),
        xyz_offset_scale=config.get('xyz_offset_scale', 0.15),
    ).to(device)

    pipeline = CTReconPipeline(predictor, projector).to(device)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=config['lr'], weight_decay=config.get('weight_decay', 0))

    train_set = CTReconDataset(config['precomputed_dir'], split='train', split_lists=config.get('splits'))
    val_set = CTReconDataset(config['precomputed_dir'], split='val', split_lists=config.get('splits'))

    train_loader = DataLoader(
        train_set,
        batch_size=config.get('micro_batch_size', config['batch_size']),
        shuffle=True,
        num_workers=config.get('num_workers', 0),
        collate_fn=collate_ct_batch,
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False,
        num_workers=0, collate_fn=collate_ct_batch,
    )

    save_reference_val_images(val_loader, config, device, image_directory)

    best_ssim = 0.0
    for epoch in range(1, config['num_epochs'] + 1):
        train_loss = train_one_epoch(pipeline, train_loader, optimizer, config, device, epoch)
        val_psnr, val_ssim = validate(
            pipeline, val_loader, config, device, epoch, image_directory,
        )
        print(f'Epoch {epoch} | train_loss {train_loss:.4f} | val PSNR {val_psnr:.2f} | val SSIM {val_ssim:.4f}')

        ckpt = {
            'epoch': epoch,
            'predictor': predictor.state_dict(),
            'optimizer': optimizer.state_dict(),
            'val_psnr': val_psnr,
            'val_ssim': val_ssim,
            'config': config,
        }
        torch.save(ckpt, os.path.join(ckpt_dir, 'latest.pth'))
        if val_ssim >= best_ssim:
            best_ssim = val_ssim
            torch.save(ckpt, os.path.join(ckpt_dir, 'best.pth'))
            print(f'New best SSIM {best_ssim:.4f}')

        if wandb is not None and config.get('use_wandb', False):
            wandb.log({'epoch': epoch, 'train_loss': train_loss, 'val_psnr': val_psnr, 'val_ssim': val_ssim})


if __name__ == '__main__':
    main()
