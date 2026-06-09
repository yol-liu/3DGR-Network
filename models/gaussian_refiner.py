"""Per-sample Gaussian refinement with densification (3DGR-CT style)."""

import torch
import torch.nn.functional as F

from models.gaussian_model import GaussianModel


def normalize_volume(volume):
    """Scale voxels to [0, 1] (same convention as original 3DGR-CT: image / max(image))."""
    if volume.dim() == 5:
        reduce_dims = (1, 2, 3, 4)
    elif volume.dim() == 4:
        reduce_dims = (0, 1, 2, 3)
    else:
        return volume
    vmax = volume.amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
    return volume / vmax


class GaussianOptimizationParams:
    def __init__(self, config):
        self.position_lr_init = config.get('position_lr_init', 0.002)
        self.position_lr_final = config.get('position_lr_final', 2e-6)
        self.position_lr_delay_mult = config.get('position_lr_delay_mult', 0.01)
        self.position_lr_max_steps = config.get('position_lr_max_steps', 30_000)
        self.intensity_lr = config.get('intensity_lr', 0.05)
        self.scaling_lr = config.get('scaling_lr', 0.005)
        self.rotation_lr = config.get('rotation_lr', 0.001)
        self.percent_dense = config.get('percent_dense', 0.01)


def tv_regularization(volume):
    return (
        torch.mean(torch.abs(volume[:, 1:, :, :, :] - volume[:, :-1, :, :, :]))
        + torch.mean(torch.abs(volume[:, :, 1:, :, :] - volume[:, :, :-1, :, :]))
        + torch.mean(torch.abs(volume[:, :, :, 1:, :] - volume[:, :, :, :-1, :]))
    )


def volume_to_projector_input(volume):
    return volume.transpose(1, 4).squeeze(1)


def refine_gaussians(
    pred_dict,
    grid,
    sinogram,
    projector,
    config,
    detach_init=False,
):
    """
    Initialize Gaussians from network predictions, then optimize with optional densification.

    Returns:
        volume: [1, D, H, W, 1]
        stats: dict with num_gaussians, final inner loss
    """
    init_pred = {k: v.detach() if detach_init else v for k, v in pred_dict.items()}
    gaussians = GaussianModel()
    gaussians.create_from_network(init_pred, trainable=True)
    gaussians.training_setup(GaussianOptimizationParams(config))

    num_steps = int(config.get('gaussian_train_steps', 0))
    if num_steps <= 0:
        grid_in = grid.unsqueeze(0) if grid.dim() == 4 else grid
        vol = normalize_volume(gaussians.grid_sample(grid_in))
        return vol, {'num_gaussians': gaussians.get_xyz.shape[0], 'inner_loss': 0.0}

    if grid.dim() == 4:
        grid_b = grid.unsqueeze(0)
    else:
        grid_b = grid

    if sinogram.dim() == 3:
        sinogram = sinogram.unsqueeze(0)

    tv_weight = config.get('tv_weight', 0.0)
    do_density = config.get('do_density_control', False)
    densify_from = config.get('densify_from_iter', 0)
    densify_until = config.get('densify_until_iter', num_steps)
    densify_interval = config.get('densification_interval', 5)
    max_gaussians = config.get('max_gaussians', 100_000)

    inner_loss = 0.0
    for step in range(num_steps):
        gaussians.update_learning_rate(step)
        volume = normalize_volume(gaussians.grid_sample(grid_b))
        reproj = projector.forward_project(volume_to_projector_input(volume).squeeze(1))
        loss = F.mse_loss(reproj, sinogram)
        if tv_weight > 0:
            loss = loss + tv_weight * tv_regularization(volume)
        if not loss.requires_grad:
            break
        loss.backward()
        if (
            do_density
            and step >= densify_from
            and step < densify_until
            and step > 0
            and step % densify_interval == 0
            and gaussians.get_xyz.shape[0] < max_gaussians
        ):
            with torch.no_grad():
                gaussians.densify_and_prune(
                    config.get('max_grad', 1e-5),
                    config.get('min_intensity', 0.0001),
                    sigma_extent=config.get('sigma_extent', 2),
                )
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        inner_loss = loss.item()

    volume = normalize_volume(gaussians.grid_sample(grid_b))
    return volume, {
        'num_gaussians': gaussians.get_xyz.shape[0],
        'inner_loss': inner_loss,
    }
