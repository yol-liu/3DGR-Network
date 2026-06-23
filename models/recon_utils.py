"""体素级重建工具：归一化、TV 正则、投影布局与评估指标。"""

import torch
import torch.nn.functional as F


def normalize_volume(volume):
    """将体素值按最大值缩放到 [0, 1]（volume / max(volume)）。"""
    max_val = volume.max()
    if max_val <= 0:
        return volume
    return volume / max_val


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
    return {
        'tv_weight': float(tv),
        'lambda_tv': float(tv),
    }


def compute_psnr_ssim(volume, gt):
    """
    计算重建体与 GT 的 PSNR 和逐层 SSIM 均值。

    预测体先经 normalize_volume 归一化，再与 GT 比较。
    """
    from skimage.metrics import structural_similarity as compare_ssim
    vol_norm = normalize_volume(volume)
    mse = torch.mean((vol_norm - gt) ** 2)
    psnr = (-10 * torch.log10(mse + 1e-10)).item()
    pred = vol_norm.squeeze().detach().cpu().numpy()
    tgt = gt.squeeze().detach().cpu().numpy()
    dr = max(float(tgt.max() - tgt.min()), 1e-8)
    ssims = [compare_ssim(pred[i], tgt[i], data_range=dr) for i in range(pred.shape[0])]
    return psnr, float(sum(ssims) / len(ssims))
