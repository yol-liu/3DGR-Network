import torch
import torch.nn.functional as F

from models.gaussian_model import GaussianModel
from models.gaussian_refiner import refine_gaussians, normalize_volume


def tv_regularization(volume):
    if volume.dim() == 5 and volume.shape[0] == 1:
        v = volume
    else:
        v = volume.unsqueeze(0) if volume.dim() == 4 else volume
    return (
        torch.mean(torch.abs(v[:, 1:, :, :, :] - v[:, :-1, :, :, :]))
        + torch.mean(torch.abs(v[:, :, 1:, :, :] - v[:, :, :-1, :, :]))
        + torch.mean(torch.abs(v[:, :, :, 1:, :] - v[:, :, :, :-1, :]))
    )


def volume_to_projector_input(volume):
    return volume.transpose(1, 4).squeeze(1)


def _voxelize_pred(pred, grid):
    g = grid.unsqueeze(0) if grid.dim() == 4 else grid
    return GaussianModel.voxelize(
        pred['xyz'], pred['intensity'], pred['scaling'], pred['rotation'], g,
    )


def _loss_on_volumes(volumes, sinograms, gt_volumes, projector, config):
    lambda_proj = config.get('lambda_proj', 1.0)
    lambda_vol = config.get('lambda_vol', 0.5)
    lambda_tv = config.get('lambda_tv', 0.01)

    loss_proj = 0.0
    loss_vol = 0.0
    loss_tv = 0.0

    for b, vol in enumerate(volumes):
        vol_norm = normalize_volume(vol)
        reproj = projector.forward_project(volume_to_projector_input(vol_norm).squeeze(1))
        loss_proj = loss_proj + F.mse_loss(reproj, sinograms[b:b + 1])

        gt_b = gt_volumes[b:b + 1]
        if gt_b.dim() == 4:
            gt_b = gt_b.unsqueeze(-1)

        loss_vol = loss_vol + F.l1_loss(vol_norm, gt_b)
        loss_tv = loss_tv + tv_regularization(vol_norm)

    n = max(len(volumes), 1)
    total = (
        lambda_proj * loss_proj / n
        + lambda_vol * loss_vol / n
        + lambda_tv * loss_tv / n
    )
    return total, {
        'loss_proj': (loss_proj / n).item(),
        'loss_vol': (loss_vol / n).item(),
        'loss_tv': (loss_tv / n).item(),
    }


class CTReconPipeline(torch.nn.Module):
    """FBP -> Predictor -> voxelize; optional per-sample Gaussian refine + densify."""

    def __init__(self, predictor, projector):
        super().__init__()
        self.predictor = predictor
        self.projector = projector

    def predict_volumes(self, fbp, grid, img_size):
        pred_list = self.predictor(fbp, img_size)
        init_volumes = []
        for b, pred in enumerate(pred_list):
            g = grid[b] if grid.shape[0] > 1 else grid[0]
            init_volumes.append(_voxelize_pred(pred, g))
        return init_volumes, pred_list

    def refine_predictions(self, pred_list, grid, sinograms, config):
        refined_volumes = []
        refine_stats = []
        gaussian_steps = int(config.get('gaussian_train_steps', 0))

        for b, pred in enumerate(pred_list):
            g = grid[b] if grid.shape[0] > 1 else grid[0]
            if gaussian_steps > 0 and sinograms is not None:
                vol, stats = refine_gaussians(
                    pred,
                    g,
                    sinograms[b],
                    self.projector,
                    config,
                    detach_init=False,
                )
                refined_volumes.append(vol)
                refine_stats.append(stats)
            else:
                refined_volumes.append(_voxelize_pred(pred, g))
                refine_stats.append({'num_gaussians': pred['xyz'].shape[0], 'inner_loss': 0.0})

        return refined_volumes, refine_stats

    def compute_losses(self, init_volumes, refined_volumes, sinograms, gt_volumes, config):
        lambda_init = config.get('lambda_init', 0.5)

        init_loss, init_dict = _loss_on_volumes(
            init_volumes, sinograms, gt_volumes, self.projector, config,
        )
        with torch.no_grad():
            refined_loss, refined_dict = _loss_on_volumes(
                refined_volumes, sinograms, gt_volumes, self.projector, config,
            )

        total = lambda_init * init_loss
        loss_dict = {
            'loss_init': init_loss.item(),
            'loss_refined': refined_loss.item(),
            'loss_proj_init': init_dict['loss_proj'],
            'loss_vol_init': init_dict['loss_vol'],
            'loss_proj_refined': refined_dict['loss_proj'],
            'loss_vol_refined': refined_dict['loss_vol'],
            'loss_tv': refined_dict['loss_tv'],
        }
        return total, loss_dict


def compute_psnr_ssim(volume, gt):
    from skimage.metrics import structural_similarity as compare_ssim
    vol_norm = normalize_volume(volume)
    mse = torch.mean((vol_norm - gt) ** 2)
    psnr = (-10 * torch.log10(mse + 1e-10)).item()
    pred = vol_norm.squeeze().detach().cpu().numpy()
    tgt = gt.squeeze().detach().cpu().numpy()
    dr = max(float(tgt.max() - tgt.min()), 1e-8)
    ssims = [compare_ssim(pred[i], tgt[i], data_range=dr) for i in range(pred.shape[0])]
    return psnr, float(sum(ssims) / len(ssims))
