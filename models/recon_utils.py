"""
models/recon_utils.py — 体素级重建损失与评估工具。

主要功能:
  - 体积数值域对齐（clamp / max 归一化）
  - TV 正则、投影布局转换、损失权重读取
  - 体素 L1 监督与 PSNR/SSIM 评估

被调用方:
  - train_predictor.py（compute_losses / validate / log_pure_init_baseline）
  - infer_ct_recon.py（compute_psnr_ssim）
"""

import torch
import torch.nn.functional as F


def normalize_volume(volume):
    """
    将体素值按最大值缩放到 [0, 1]（volume / max(volume)）。

    调用方:
        prepare_volume_for_comparison（mode='max' 时）
    """
    max_val = volume.max()
    if max_val <= 0:
        return volume
    return volume / max_val


def ensure_volume_channels(volume):
    """
    统一体积通道维: [B, z, y, x] -> [B, z, y, x, 1]。

    调用方:
        volume_supervision_loss、compute_psnr_ssim、train_predictor 可视化路径
    """
    if volume.dim() == 4:
        return volume.unsqueeze(-1)
    return volume


def prepare_volume_for_comparison(volume, config=None):
    """
    将预测体与 GT 对齐到同一数值域后再比较。

    GT 一般为 HU 窗 [0, 1]；默认对预测 clamp 至 [0, 1]。
    可通过 config['volume_compare_mode']='max' 恢复 per-volume max 归一化。

    调用方:
        volume_supervision_loss、compute_psnr_ssim、train_predictor.compute_losses
    """
    mode = 'clamp'
    if config is not None:
        mode = config.get('volume_compare_mode', 'clamp')
    if mode == 'max':
        return normalize_volume(volume)
    return volume.clamp(0.0, 1.0)


def tv_regularization(volume):
    """
    计算 3D 全变分（TV）正则，鼓励重建体平滑。

    调用方:
        train_predictor.compute_losses
    """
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
    """
    将体素 [B, z, y, x, 1] 转为 ODL/ASTRA 布局 [B, x, y, z]。

    调用方:
        train_predictor.compute_losses（投影一致性损失）
    """
    return volume.squeeze(-1).permute(0, 3, 2, 1)


def fbp_to_volume_zyx(fbp_raw):
    """
    将 FBP 输出 [B, x, y, z] 转为网络/存储格式 [B, 1, z, y, x]。

    调用方:
        预计算/数据管线中布局转换（若需要）；本仓库主路径多在 dataset 中已存好
    """
    return fbp_raw.permute(0, 3, 2, 1).unsqueeze(1)


def get_loss_weights(config):
    """
    从配置读取 proj / vol / tv 损失权重（兼容 lambda_* 旧键名）。

    调用方:
        train_predictor.compute_losses、log_pure_init_baseline
    """
    tv = config.get('tv_weight', config.get('lambda_tv', 0.1))
    vol = config.get('vol_weight', config.get('lambda_vol', 0.0))
    proj = config.get('proj_weight', config.get('lambda_proj', 1.0))
    return {
        'tv_weight': float(tv),
        'lambda_tv': float(tv),
        'vol_weight': float(vol),
        'lambda_vol': float(vol),
        'proj_weight': float(proj),
        'lambda_proj': float(proj),
    }


def volume_supervision_loss(pred_volume, gt_volume, config=None):
    """
    体素 L1 监督损失；pred/GT 经 prepare_volume_for_comparison / ensure_volume_channels。

    调用方:
        train_predictor.compute_losses
    """
    pred = prepare_volume_for_comparison(pred_volume, config)
    gt = ensure_volume_channels(gt_volume)
    return F.l1_loss(pred, gt)


def compute_psnr_ssim(volume, gt, config=None):
    """
    计算重建体相对 GT 的 PSNR 与逐层 SSIM 均值。

    调用方:
        train_predictor.validate / log_pure_init_baseline、infer_ct_recon.main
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
