import torch
import torch.nn.functional as F
from gs_utils.general_utils import build_rotation, inverse_sigmoid


def compute_fbp_gradient_indices(fbp_volume, num_samples, start_ratio=0.15, air_threshold=0.05):
    """
    Select voxel indices with largest FBP gradient magnitude.

    Args:
        fbp_volume: [B, 1, D, H, W] or [B, D, H, W, 1]
    Returns:
        indices: [B, num_samples] flat indices per batch item
        coords:  [B, num_samples, 3] integer voxel coordinates (z, x, y)
    """
    if fbp_volume.dim() == 5 and fbp_volume.shape[-1] == 1:
        fbp = fbp_volume.permute(0, 4, 1, 2, 3)
    else:
        fbp = fbp_volume

    B, _, D, H, W = fbp.shape
    start = int(start_ratio * D * H * W)
    device = fbp.device

    grad_x = torch.abs(fbp[:, :, 1:-1, 1:-1, 1:-1] - fbp[:, :, 1:-1, 1:-1, 2:])
    grad_y = torch.abs(fbp[:, :, 1:-1, 1:-1, 1:-1] - fbp[:, :, 1:-1, 2:, 1:-1])
    grad_z = torch.abs(fbp[:, :, 1:-1, 1:-1, 1:-1] - fbp[:, :, 2:, 1:-1, 1:-1])

    grad_x = F.pad(grad_x, (1, 1, 1, 1, 1, 1), value=0.0)
    grad_y = F.pad(grad_y, (1, 1, 1, 1, 1, 1), value=0.0)
    grad_z = F.pad(grad_z, (1, 1, 1, 1, 1, 1), value=0.0)
    grad_norm = torch.sqrt(grad_x ** 2 + grad_y ** 2 + grad_z ** 2).reshape(B, -1)

    _, topk_idx = torch.topk(grad_norm, start + num_samples, dim=1)
    indices = topk_idx[:, start:]

    zz, xx, yy = torch.meshgrid(
        torch.arange(D, device=device),
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing='ij',
    )
    coords_all = torch.stack([zz, xx, yy], dim=-1).reshape(-1, 3)
    coords = coords_all[indices]
    return indices, coords


def gather_voxel_features(volume, indices):
    """Gather [B, C, D, H, W] at flat indices -> [B, N, C]."""
    B, C, D, H, W = volume.shape
    flat = volume.reshape(B, C, -1)
    idx = indices.unsqueeze(1).expand(-1, C, -1)
    return torch.gather(flat, 2, idx).transpose(1, 2)


def build_inv_covariance(scaling, rotation):
    scaling_inv_squared = 1.0 / (scaling ** 2 + 1e-8)
    s_inv = torch.diag_embed(scaling_inv_squared)
    r = build_rotation(rotation)
    return torch.matmul(r, torch.matmul(s_inv, r.transpose(1, 2)))


def pack_gaussian_tensors(xyz, intensity, scaling, rotation):
    """Apply activations and return tensors ready for voxelization."""
    intensity = torch.sigmoid(intensity)
    scaling = torch.exp(scaling)
    rotation = F.normalize(rotation, dim=-1)
    return xyz, intensity, scaling, rotation
