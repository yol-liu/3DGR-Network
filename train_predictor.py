"""
3DGR-Network 预测器训练入口。

主要功能：
  - 加载预计算 CT 数据（sinogram / FBP / GT / grid）
  - 训练 CTGaussianPredictor：FBP → Gaussian 参数 → 体素化 → 投影/体素/TV 联合损失
  - 验证 PSNR/SSIM，保存 checkpoint 与可视化（切片、Gaussian 点云）

被调用方：
  - 命令行直接运行: python train_predictor.py --config configs/predictor_luna16.yaml
"""
import os
import argparse
import shutil
import yaml

import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import get_config, prepare_sub_folder, save_image_3d
from ct_geometry_projector import (
    SparseFbpCache,
    build_projector_for_train,
    prepare_sparse_views,
)
from datasets.ct_recon_dataset import CTReconDataset, collate_ct_batch
from models.gaussian_model import GaussianModel
from models.gaussian_predictor import CTGaussianPredictor, gaussian_grid_for_output_level
from models.recon_utils import (
    compute_psnr_ssim,
    ensure_volume_channels,
    get_loss_weights,
    tv_regularization,
    volume_supervision_loss,
    volume_to_projector_input,
)

try:
    import wandb
except ImportError:
    wandb = None


def merge_manifest(config):
    """
    将 luna16_manifest.yaml 中的 splits、路径与尺寸合并进训练 config。

    视角语义:
      - configs/*.yaml ``num_proj`` → precompute 稠密视角数（保留 / precompute_num_proj）
      - data/*_manifest.yaml ``num_views`` → 训练子采样视角数（config['num_views']）
        （兼容：manifest 旧键 ``num_proj`` 视为 num_views）

    调用方: main
    """
    config['precompute_num_proj'] = int(config['num_proj'])
    config.setdefault('num_views', int(config['num_proj']))
    manifest_path = config.get('manifest_path')
    if not manifest_path or not os.path.isfile(manifest_path):
        return config
    with open(manifest_path, 'r') as f:
        manifest = yaml.load(f, Loader=yaml.FullLoader)
    if manifest.get('splits'):
        config['splits'] = manifest['splits']
    for key in ('data_root', 'precomputed_dir', 'img_size', 'proj_size'):
        if manifest.get(key) is not None:
            config[key] = manifest[key]
    # 训练视角数：优先 num_views，不覆盖 yaml 的 num_proj
    if manifest.get('num_views') is not None:
        config['num_views'] = int(manifest['num_views'])
    elif manifest.get('num_proj') is not None:
        config['num_views'] = int(manifest['num_proj'])
    for key in ('network', 'experiment'):
        if manifest.get(key) is not None and not config.get(key):
            config[key] = manifest[key]
    return config


def _voxelize_pred(pred, grid):
    """
    将单样本 Gaussian 预测体素化为 [1,z,y,x,1] 体。

    调用方: predict_volumes
    """
    g = grid.unsqueeze(0) if grid.dim() == 4 else grid
    return GaussianModel.voxelize(
        pred['xyz'], pred['intensity'], pred['scaling'], pred['rotation'], g,
    )


def predict_volumes(predictor, fbp, grid, img_size):
    """
    批量预测 Gaussian 并体素化为重建体列表。

    Returns:
        volumes: list[Tensor] 各样本重建体
        pred_list: list[dict] 原始 Gaussian 参数

    调用方: train_one_epoch、validate、log_pure_init_baseline
    """
    pred_list = predictor(fbp, img_size)
    volumes = []
    for b, pred in enumerate(pred_list):
        g = grid[b] if grid.shape[0] > 1 else grid[0]
        volumes.append(_voxelize_pred(pred, g))
    return volumes, pred_list


def compute_losses(volumes, sinograms, gt_volumes, projector, config):
    """
    计算联合损失：投影域 MSE + 体素 L1 监督 + TV 正则。

    Returns:
        total: 加权总损失（可反传）
        loss_dict: 各项损失与指标字典

    调用方: train_one_epoch
    """
    weights = get_loss_weights(config)
    proj_weight = weights['proj_weight']
    tv_weight = weights['tv_weight']
    vol_weight = weights['vol_weight']
    normalize_proj = config.get('normalize_proj_loss', True)
    loss_proj = 0.0
    loss_proj_raw = 0.0
    loss_vol = 0.0
    loss_tv = 0.0

    for b, vol in enumerate(volumes):
        proj_pred = projector.forward_project(volume_to_projector_input(vol))
        target = sinograms[b:b + 1]
        if target.dim() == 3:
            target = target.unsqueeze(0)

        mse_raw = F.mse_loss(proj_pred, target)
        loss_proj_raw = loss_proj_raw + mse_raw

        if normalize_proj:
            target_scale = target.max().detach().clamp(min=1e-6)
            pred_scale = proj_pred.max().detach().clamp(min=1e-6)
            loss_proj = loss_proj + F.mse_loss(
                proj_pred / pred_scale, target / target_scale,
            )
        else:
            loss_proj = loss_proj + mse_raw

        gt_b = gt_volumes[b:b + 1]
        loss_vol = loss_vol + volume_supervision_loss(vol, gt_b, config)
        loss_tv = loss_tv + tv_regularization(vol)

    n = max(len(volumes), 1)
    loss_proj = loss_proj / n
    loss_proj_raw = loss_proj_raw / n
    loss_vol = loss_vol / n
    loss_tv = loss_tv / n
    proj_rmse = torch.sqrt(loss_proj_raw + 1e-10).item()
    proj_psnr = (-10 * torch.log10(loss_proj_raw + 1e-10)).item()
    total = proj_weight * loss_proj + vol_weight * loss_vol + tv_weight * loss_tv
    loss_dict = {
        'loss': total.item(),
        'loss_proj': loss_proj.item(),
        'loss_proj_raw': loss_proj_raw.item(),
        'loss_vol': loss_vol.item(),
        'proj_rmse': proj_rmse,
        'proj_psnr': proj_psnr,
        'loss_tv': loss_tv.item(),
        'proj_weight': proj_weight,
        'tv_weight': tv_weight,
        'vol_weight': vol_weight,
    }
    return total, loss_dict


def train_one_epoch(predictor, projector, loader, optimizer, config, device, epoch, gaussian_vis_dir=None, vis_saver=None, fbp_cache=None):
    """
    训练一个 epoch：稀疏视角准备 → 前向 → 体素化 → 损失反传 → 可选可视化。

    调用方: main 训练循环
    """
    predictor.train()
    total_loss = 0.0
    n_batches = 0
    use_wandb = wandb is not None and config.get('use_wandb', False)
    log_every = max(int(config.get('wandb_log_every', 1)), 1)
    vis_gaussians = config.get('vis_gaussians', True)
    vis_gaussian_max_points = int(config.get('vis_gaussian_max_points', 8192))
    accum_steps = max(
        config['batch_size'] // config.get('micro_batch_size', config['batch_size']),
        1,
    )
    optimizer.zero_grad(set_to_none=True)

    if vis_gaussians and gaussian_vis_dir is not None:
        os.makedirs(gaussian_vis_dir, exist_ok=True)
        if vis_saver is not None:
            vis_saver.reset_epoch(epoch)

    for sinogram, fbp, gt, grid, pid in loader:
        sinogram = sinogram.to(device)
        fbp = fbp.to(device)
        gt = gt.to(device)
        grid = grid.to(device)
        sinogram, fbp = prepare_sparse_views(
            sinogram, fbp, projector, config,
            patient_ids=pid, fbp_cache=fbp_cache,
        )

        init_volumes, pred_list = predict_volumes(predictor, fbp, grid, tuple(config['img_size']))
        param_metrics = predictor.last_forward_metrics

        loss, loss_dict = compute_losses(init_volumes, sinogram, gt, projector, config)
        (loss / accum_steps).backward()

        n_batches += 1
        if n_batches % accum_steps == 0:
            grad_clip = float(config.get('grad_clip_norm', 0))
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        num_gs = predictor.num_gaussians if hasattr(predictor, 'num_gaussians') else config['num_gaussian']
        print(
            f'Epoch {epoch} batch {n_batches} | loss {loss.item():.4f} | '
            f'proj_rmse {loss_dict["proj_rmse"]:.2f} | proj_psnr {loss_dict["proj_psnr"]:.2f} dB | '
            f'gaussians {num_gs} | {loss_dict}'
        )

        gaussian_vis_points = None
        if vis_gaussians and gaussian_vis_dir is not None and vis_saver is not None:
            from models.gaussian_vis import make_wandb_pointcloud
            with torch.no_grad():
                for b, pred in enumerate(pred_list):
                    case_id = str(pid[b]).replace('/', '_')
                    stem = f'epoch{epoch:03d}_batch{n_batches:04d}_{case_id}'
                    data_path = os.path.join(gaussian_vis_dir, f'{stem}.npz')
                    html_path = os.path.join(gaussian_vis_dir, f'{stem}.html')
                    points = vis_saver.save(
                        pred,
                        tuple(config['img_size']),
                        data_path,
                        html_path=html_path,
                        title=f'Epoch {epoch} batch {n_batches} | {case_id}',
                        max_points=vis_gaussian_max_points,
                    )
                    if points is not None and b == 0:
                        gaussian_vis_points = points
                    if not vis_saver.can_save():
                        break

        if use_wandb and n_batches % log_every == 0:
            global_step = (epoch - 1) * len(loader) + n_batches
            log_payload = {
                'train/loss': loss.item(),
                'train/num_gaussians': num_gs,
                **{f'train/{k}': v for k, v in param_metrics.items()},
                **{f'train/{k}': v for k, v in loss_dict.items()},
                'epoch': epoch,
            }
            if vis_gaussians and gaussian_vis_points is not None:
                log_payload['train/gaussian_vis'] = make_wandb_pointcloud(gaussian_vis_points)
            wandb.log(log_payload, step=global_step)

    if n_batches % accum_steps != 0:
        grad_clip = float(config.get('grad_clip_norm', 0))
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return total_loss / max(n_batches, 1)


def _val_slice_indices(config):
    """计算验证/可视化用的 Z 轴切片索引。调用方: save_reference_val_images、validate。"""
    depth = config['img_size'][0]
    n = max(int(config.get('display_image_num', 10)), 1)
    step = max(depth // n, 1)
    return list(range(0, depth, step))[:n]


def _fbp_to_volume(fbp):
    """
    将 FBP [B,1,z,y,x] 转为 [B,z,y,x,1]，供 save_image_3d 与指标计算。

    调用方: save_reference_val_images、log_pure_init_baseline
    """
    if fbp.dim() == 6 and fbp.shape[1] == 1:
        fbp = fbp.squeeze(1)
    return fbp.permute(0, 2, 3, 4, 1)


@torch.no_grad()
def save_reference_val_images(loader, projector, config, device, image_directory, fbp_cache=None):
    """
    训练开始前一次性保存 GT 与（稀疏视角重算）FBP 切片拼图。

    调用方: main
    """
    slice_idx = _val_slice_indices(config)
    max_save = int(config.get('display_image_num', 10))
    saved = 0
    os.makedirs(image_directory, exist_ok=True)

    for sinogram, fbp, gt, _, pid in loader:
        sinogram = sinogram.to(device)
        fbp = fbp.to(device)
        gt = gt.to(device)
        sinogram, fbp = prepare_sparse_views(
            sinogram, fbp, projector, config,
            patient_ids=pid, fbp_cache=fbp_cache,
        )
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
            psnr, ssim = compute_psnr_ssim(fbp_vol[b:b + 1], gt_b[b:b + 1], config)
            save_image_3d(gt_b[b:b + 1], slice_idx, gt_path)
            save_image_3d(fbp_vol[b:b + 1], slice_idx, fbp_path)
            print(f'Ref {pid[b]} | FBP PSNR {psnr:.2f} dB | SSIM {ssim:.4f}')
            saved += 1


@torch.no_grad()
def log_pure_init_baseline(predictor, projector, loader, config, device, fbp_cache=None):
    """
    记录未训练预测器的体素化 SSIM 基线（vs GT 与 vs 稀疏 FBP）。

    调用方: main（训练循环开始前）
    """
    predictor.eval()
    gt_ssims, fbp_ssims = [], []
    loss_weights = get_loss_weights(config)
    print(
        f'Init baseline | loss weights proj={loss_weights["proj_weight"]} '
        f'vol={loss_weights["vol_weight"]} tv={loss_weights["lambda_tv"]}'
    )

    for sinogram, fbp, gt, grid, pid in loader:
        sinogram = sinogram.to(device)
        fbp = fbp.to(device)
        gt = gt.to(device)
        grid = grid.to(device)
        sinogram, fbp = prepare_sparse_views(
            sinogram, fbp, projector, config,
            patient_ids=pid, fbp_cache=fbp_cache,
        )
        init_volumes, _ = predict_volumes(predictor, fbp, grid, tuple(config['img_size']))
        fbp_vol = _fbp_to_volume(fbp)
        for b, vol in enumerate(init_volumes):
            gt_b = ensure_volume_channels(gt[b:b + 1])
            _, ssim_gt = compute_psnr_ssim(vol, gt_b, config)
            _, ssim_fbp = compute_psnr_ssim(vol, fbp_vol[b:b + 1], config)
            gt_ssims.append(ssim_gt)
            fbp_ssims.append(ssim_fbp)
            print(
                f'Init {pid[b]} | voxelize SSIM vs GT {ssim_gt:.4f} | vs FBP {ssim_fbp:.4f}'
            )

    if gt_ssims:
        print(
            f'Init mean SSIM vs GT {sum(gt_ssims) / len(gt_ssims):.4f} | '
            f'vs FBP {sum(fbp_ssims) / len(fbp_ssims):.4f}'
        )


@torch.no_grad()
def validate(predictor, projector, loader, config, device, epoch, image_directory, fbp_cache=None):
    """
    验证集评估 PSNR/SSIM 并保存重建切片图（使用稀疏视角 FBP）。

    Returns:
        (mean_psnr, mean_ssim)

    调用方: main 每个 epoch 结束后
    """
    predictor.eval()
    psnrs, ssims = [], []
    slice_idx = _val_slice_indices(config)
    max_save = int(config.get('display_image_num', 10))
    saved = 0

    for sinogram, fbp, gt, grid, pid in loader:
        sinogram = sinogram.to(device)
        fbp = fbp.to(device)
        gt = gt.to(device)
        grid = grid.to(device)
        sinogram, fbp = prepare_sparse_views(
            sinogram, fbp, projector, config,
            patient_ids=pid, fbp_cache=fbp_cache,
        )

        init_volumes, _ = predict_volumes(predictor, fbp, grid, tuple(config['img_size']))
        for b, vol in enumerate(init_volumes):
            gt_b = ensure_volume_channels(gt[b:b + 1])
            psnr, ssim = compute_psnr_ssim(vol, gt_b, config)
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
    """
    训练主流程：加载 config → 构建模型/数据 → epoch 循环训练与验证 → 保存 checkpoint。

    命令行入口: python train_predictor.py --config configs/predictor_luna16.yaml
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/predictor_luna16.yaml')
    parser.add_argument('--output_path', type=str, default='.')
    opts = parser.parse_args()

    config = merge_manifest(get_config(opts.config))
    cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    output_dir = os.path.join(
        opts.output_path, 'outputs', config.get('network', 'network'), config.get('experiment', 'default'),
    )
    ckpt_dir, image_directory = prepare_sub_folder(output_dir)
    gaussian_vis_dir = os.path.join(output_dir, 'gaussian_vis')
    shutil.copy(opts.config, os.path.join(output_dir, 'config.yaml'))

    from models.gaussian_vis import EpochGaussianVisSaver
    vis_saver = EpochGaussianVisSaver(
        max_per_epoch=int(config.get('vis_gaussian_max_per_epoch', 10)),
    )

    if wandb is not None and config.get('use_wandb', False):
        wandb.init(project=config.get('wandb_project', '3DGR-Network'), config=config)

    img_size = tuple(config['img_size'])
    n_full = int(config.get('precompute_num_proj', config['num_proj']))
    n_train = int(config.get('num_views', config['num_proj']))
    projector, view_idx = build_projector_for_train(
        img_size, config['proj_size'], n_full, n_train,
        view_indices=config.get('view_indices'),
    )
    projector = projector.to(device)
    config['num_views'] = n_train
    config['view_indices'] = view_idx.tolist()
    print(
        f'Views | precompute(num_proj)={n_full} train(num_views)={n_train} '
        f'subsample_idx={config["view_indices"]}'
    )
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
    config['num_gaussian'] = predictor.num_gaussians

    optimizer = torch.optim.Adam(predictor.parameters(), lr=config['lr'], weight_decay=config.get('weight_decay', 0))
    scheduler = None
    if config.get('cosine_lr', True):
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['num_epochs'],
            eta_min=float(config.get('lr_min', 1e-6)),
        )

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

    fbp_cache = SparseFbpCache()
    save_reference_val_images(
        val_loader, projector, config, device, image_directory, fbp_cache=fbp_cache,
    )
    log_pure_init_baseline(
        predictor, projector, val_loader, config, device, fbp_cache=fbp_cache,
    )

    best_ssim = 0.0
    for epoch in range(1, config['num_epochs'] + 1):
        train_loss = train_one_epoch(
            predictor, projector, train_loader, optimizer, config, device, epoch,
            gaussian_vis_dir, vis_saver, fbp_cache=fbp_cache,
        )
        val_psnr, val_ssim = validate(
            predictor, projector, val_loader, config, device, epoch, image_directory,
            fbp_cache=fbp_cache,
        )
        current_lr = optimizer.param_groups[0]['lr']
        print(
            f'Epoch {epoch} | train_loss {train_loss:.4f} | val PSNR {val_psnr:.2f} | '
            f'val SSIM {val_ssim:.4f} | lr {current_lr:.2e}'
        )

        if scheduler is not None:
            scheduler.step()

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
            epoch_step = epoch * len(train_loader)
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_psnr': val_psnr,
                'val_ssim': val_ssim,
                'lr': current_lr,
            }, step=epoch_step)


if __name__ == '__main__':
    main()
