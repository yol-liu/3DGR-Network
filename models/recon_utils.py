"""体素级重建工具：归一化、TV 正则、投影布局与评估指标。"""

import torch
import torch.nn.functional as F


def normalize_volume(volume):
    """将体素值按最大值缩放到 [0, 1]（volume / max(volume)）。"""
    max_val = volume.max()
    if max_val <= 0:
        return volume
    return volume / max_val


def ensure_volume_channels(volume):
    """[B, z, y, x] -> [B, z, y, x, 1]。"""
    if volume.dim() == 4:
        return volume.unsqueeze(-1)
    return volume


def prepare_volume_for_comparison(volume, config=None):
    """
    将预测体与 GT 对齐到同一数值域。

    GT 为 HU 窗 [0, 1]；默认对预测体 clamp 至 [0, 1]（不做 per-volume max 归一化）。
    可通过 config['volume_compare_mode']='max' 恢复旧行为。
    """
    mode = 'clamp'
    if config is not None:
        mode = config.get('volume_compare_mode', 'clamp')
    if mode == 'max':
        return normalize_volume(volume)
    return volume.clamp(0.0, 1.0)


def tv_regularization(volume):
    """计算 3D 全变分（Total Variation）正则项，用于平滑重建体。"""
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
    """将体素 [B, z, y, x, 1] 转为 ODL/ASTRA 布局 [B, x, y, z]。"""
    return volume.squeeze(-1).permute(0, 3, 2, 1)


def fbp_to_volume_zyx(fbp_raw):
    """将 FBP 输出 [B, x, y, z] 转为存储/网络格式 [B, 1, z, y, x]。"""
    return fbp_raw.permute(0, 3, 2, 1).unsqueeze(1)


def get_loss_weights(config):
    """从配置中读取损失权重。"""
    tv = config.get('tv_weight', config.get('lambda_tv', 0.1))
    vol = config.get('vol_weight', config.get('lambda_vol', 0.0))
    return {
        'tv_weight': float(tv),
        'lambda_tv': float(tv),
        'vol_weight': float(vol),
        'lambda_vol': float(vol),
    }


def volume_supervision_loss(pred_volume, gt_volume, config=None):
    """体素 L1，pred/GT 使用与评估相同的 prepare_volume_for_comparison。"""
    pred = prepare_volume_for_comparison(pred_volume, config)
    gt = ensure_volume_channels(gt_volume)
    return F.l1_loss(pred, gt)


def compute_psnr_ssim(volume, gt, config=None):
    """
    计算重建体与 GT 的 PSNR 和逐层 SSIM 均值。

    预测体与 GT 使用同一套数值域（默认 clamp 至 HU 窗 [0, 1]）。
    """
    from skimage.metrics import structural_similarity as compare_ssim
    vol = prepare_volume_for_comparison(volume, config)
    tgt = ensure_volume_channels(gt)
    mse = torch.mean((vol - tgt) ** 2)
    psnr = (-10 * torch.log10(mse + 1e-10)).item()
    pred = vol.squeeze().detach().cpu().numpy()
    tgt = tgt.squeeze().detach().cpu().numpy()
    dr = max(float(tgt.max() - tgt.min()), 1e-8)
    ssims = [compare_ssim(pred[i], tgt[i], data_range=dr) for i in range(pred.shape[0])]
    return psnr, float(sum(ssims) / len(ssims))
