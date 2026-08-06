"""FBP 体 → 3D UNet → 稠密 Gaussian 参数预测（dec0 enc1 或 dec2 半分辨率）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from gs_utils.general_utils import inverse_sigmoid

GAUSSIAN_PARAM_CHANNELS = 11


class ConvBlock3d(nn.Module):
    """3D 卷积块：Conv3d + GroupNorm + ReLU ×2。"""

    def __init__(self, in_ch, out_ch):
        """构建双卷积 3D 块。

        Args:
            in_ch: 输入通道数。
            out_ch: 输出通道数。
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """前向传播。

        Args:
            x: 输入特征 ``[B, C_in, z, y, x]``。

        Returns:
            Tensor: 输出特征 ``[B, C_out, z, y, x]``。
        """
        return self.block(x)


class FBPUNet3D(nn.Module):
    """
    3D UNet：enc1 全分辨率 → enc2/enc3/bottleneck 下采样 → dec1/dec2/(dec0) 上采样。

    dec2/dec0 通道由 dec_channels 统一控制；可选 dec0 上采样至 enc1 全分辨率。
    """

    def __init__(
        self, in_ch=1, dec_channels=256, output_level='enc1', gradient_checkpointing=False,
    ):
        """构建 3D UNet 编码-解码结构。

        Args:
            in_ch: 输入通道数，默认 1（单通道 FBP）。
            dec_channels: 解码器 dec2/dec0 输出通道数。
            output_level: ``'enc1'`` 全分辨率或 ``'enc2'`` 半分辨率输出。
            gradient_checkpointing: 训练时对卷积块做 checkpoint 以省显存。
        """
        super().__init__()
        if output_level not in ('enc1', 'enc2'):
            raise ValueError(f"output_level must be 'enc1' or 'enc2', got {output_level!r}")
        self.output_level = output_level
        self.dec_channels = dec_channels
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.enc1 = ConvBlock3d(in_ch, 64)
        self.enc2 = ConvBlock3d(64, 128)
        self.enc3 = ConvBlock3d(128, 256)
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock3d(256, 512)
        self.dec1 = ConvBlock3d(512 + 256, 256)
        self.dec2 = ConvBlock3d(256 + 128, dec_channels)
        self.dec0 = ConvBlock3d(dec_channels + 64, dec_channels)

    def _run(self, block, x):
        """训练且开启 checkpoint 时对 block 做梯度检查点。"""
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x):
        """UNet 前向：下采样编码后上采样解码并跳连。

        Args:
            x: FBP 体 ``[B, 1, z, y, x]``。

        Returns:
            Tensor: 解码特征；``output_level='enc1'`` 时为全分辨率，``'enc2'`` 时为半分辨率。
        """
        e1 = self._run(self.enc1, x)
        e2 = self._run(self.enc2, self.pool(e1))
        e3 = self._run(self.enc3, self.pool(e2))
        b = self._run(self.bottleneck, self.pool(e3))

        d1 = F.interpolate(b, size=e3.shape[2:], mode='trilinear', align_corners=True)
        d1 = self._run(self.dec1, torch.cat([d1, e3], dim=1))

        d2 = F.interpolate(d1, size=e2.shape[2:], mode='trilinear', align_corners=True)
        d2 = self._run(self.dec2, torch.cat([d2, e2], dim=1))
        if self.output_level == 'enc2':
            return d2

        d0 = F.interpolate(d2, size=e1.shape[2:], mode='trilinear', align_corners=True)
        d0 = self._run(self.dec0, torch.cat([d0, e1], dim=1))
        return d0


class GaussianParamHead3d(nn.Module):
    """1×1×1 卷积头：UNet 特征 → 11 维 Gaussian 参数。"""

    def __init__(self, in_ch=256, ini_sigma=0.01, ini_intensity=0.04):
        """构建参数预测头并初始化偏置为先验尺度与强度。

        Args:
            in_ch: 输入特征通道数。
            ini_sigma: 初始高斯尺度（写入 scaling 偏置的 log）。
            ini_intensity: 初始强度（写入 intensity 偏置的 inverse_sigmoid）。
        """
        super().__init__()
        self.conv = nn.Conv3d(in_ch, GAUSSIAN_PARAM_CHANNELS, 1)
        self._init_bias(ini_sigma, ini_intensity)

    def _init_bias(self, ini_sigma, ini_intensity):
        """将卷积权重置零，偏置设为合理的初始 Gaussian 参数。

        Args:
            ini_sigma: 初始尺度。
            ini_intensity: 初始强度。
        """
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            self.conv.bias[3] = inverse_sigmoid(torch.tensor(float(ini_intensity)))
            self.conv.bias[4:7] = torch.log(torch.tensor(float(ini_sigma)))
            self.conv.bias[7] = 1.0

    def forward(self, x):
        """将 UNet 特征映射为 11 通道原始 Gaussian 参数。

        Args:
            x: UNet 解码特征 ``[B, C, z, y, x]``。

        Returns:
            Tensor: 原始参数 ``[B, 11, z, y, x]``（xyz 偏移、intensity、scaling、rotation）。
        """
        return self.conv(x)


def gaussian_grid_for_output_level(img_size, output_level='enc1'):
    """根据 UNet 输出尺度推导 Gaussian 网格大小。

    Args:
        img_size: 原始体素尺寸 ``(D, H, W)`` 或可迭代三元组。
        output_level: ``'enc1'`` 保持原尺寸，``'enc2'`` 各轴减半。

    Returns:
        tuple: Gaussian 网格尺寸 ``(D', H', W')``。
    """
    if output_level == 'enc1':
        return tuple(img_size)
    if output_level == 'enc2':
        return tuple(s // 2 for s in img_size)
    raise ValueError(f"unknown output_level: {output_level!r}")


class CTGaussianPredictor(nn.Module):
    """
    FBP [B,1,z,y,x] → UNet → 稠密 Gaussian，各 11 维参数。

    输出 dict：xyz, intensity, scaling, rotation。
    """

    def __init__(
        self,
        ini_sigma=0.01,
        ini_intensity=0.04,
        gaussian_grid_size=(128, 128, 128),
        unet_dec_channels=256,
        unet_output_level='enc1',
        xyz_mode='free',
        xyz_offset_scale=0.5,
        gradient_checkpointing=False,
    ):
        """构建 FBP→UNet→Gaussian 参数预测流水线。

        Args:
            ini_sigma: 高斯初始尺度，传入 ``GaussianParamHead3d``。
            ini_intensity: 高斯初始强度。
            gaussian_grid_size: 稠密 Gaussian 网格 ``(D, H, W)``。
            unet_dec_channels: UNet 解码器通道数。
            unet_output_level: UNet 输出分辨率级别（``enc1`` / ``enc2``）。
            xyz_mode: 位置解码方式。
                - ``free``: ``sigmoid(logit(grid) + raw)``，初值在网格上，可移到体素内任意位置。
                - ``residual``: ``grid + scale * tanh(raw)``，偏移受 ``xyz_offset_scale`` 限制。
            xyz_offset_scale: ``residual`` 模式下的最大偏移幅度（归一化坐标）。
            gradient_checkpointing: 是否对 UNet 启用梯度检查点以省显存。
        """
        super().__init__()
        if xyz_mode not in ('free', 'residual'):
            raise ValueError(f"xyz_mode must be 'free' or 'residual', got {xyz_mode!r}")
        self.gaussian_grid_size = tuple(int(s) for s in gaussian_grid_size)
        self.unet_output_level = unet_output_level
        self.unet_dec_channels = unet_dec_channels
        self.xyz_mode = xyz_mode
        self.xyz_offset_scale = float(xyz_offset_scale)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        # 3× MaxPool3d(2) 要求各轴可被 8 整除（128³ 正好；旧 100×128×128 会截断）
        for axis, s in enumerate(self.gaussian_grid_size):
            if unet_output_level == 'enc1' and s % 8 != 0:
                raise ValueError(
                    f'gaussian_grid_size[{axis}]={s} not divisible by 8 '
                    f'(required for 3-level UNet with output_level=enc1)'
                )
            if unet_output_level == 'enc2' and s % 4 != 0:
                raise ValueError(
                    f'gaussian_grid_size[{axis}]={s} not divisible by 4 '
                    f'(required for output_level=enc2)'
                )
        self.num_gaussians = int(
            self.gaussian_grid_size[0] * self.gaussian_grid_size[1] * self.gaussian_grid_size[2]
        )
        self.ini_sigma = ini_sigma
        self.ini_intensity = ini_intensity
        self.unet = FBPUNet3D(
            in_ch=1,
            dec_channels=unet_dec_channels,
            output_level=unet_output_level,
            gradient_checkpointing=self.gradient_checkpointing,
        )
        self.head = GaussianParamHead3d(
            in_ch=unet_dec_channels,
            ini_sigma=ini_sigma,
            ini_intensity=ini_intensity,
        )
        self.register_buffer('_grid_xyz', self._build_grid_xyz(gaussian_grid_size), persistent=False)
        self.last_forward_metrics = {}

    @staticmethod
    def _build_grid_xyz(grid_size):
        """构建网格中心归一化坐标。

        Args:
            grid_size: 网格尺寸 ``(D, H, W)``。

        Returns:
            Tensor: 坐标 ``[N, 3]``，顺序 ``[z, y, x]``，取值 ``[0, 1]``。
        """
        d, h, w = grid_size
        zz = torch.linspace(0.0, 1.0, d)
        yy = torch.linspace(0.0, 1.0, h)
        xx = torch.linspace(0.0, 1.0, w)
        z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
        return torch.stack([z, y, x], dim=-1).reshape(-1, 3)

    def _decode_xyz(self, raw_xyz, batch_size):
        """将网络位置残差解码为归一化 ``xyz``。

        - ``free``: 在 logit 空间叠加残差，``raw=0`` 时仍落在网格锚点，训练中可移到
          ``(0,1)`` 内任意位置，便于高 intensity 区域聚集。
        - ``residual``: 网格 + 有界偏移，最大位移约 ``xyz_offset_scale``。

        Args:
            raw_xyz: 位置原始输出 ``[B, N, 3]``。
            batch_size: batch 大小。

        Returns:
            Tensor: 归一化坐标 ``[B, N, 3]``。
        """
        grid_xyz = self._grid_xyz.to(raw_xyz.device, dtype=raw_xyz.dtype)
        grid = grid_xyz.unsqueeze(0).expand(batch_size, -1, -1)
        if self.xyz_mode == 'free':
            eps = 1e-4
            grid_c = grid.clamp(eps, 1.0 - eps)
            logit_grid = torch.log(grid_c / (1.0 - grid_c))
            return torch.sigmoid(logit_grid + raw_xyz)
        # residual
        xyz = grid + self.xyz_offset_scale * torch.tanh(raw_xyz)
        return xyz.clamp(0.0, 1.0)

    def _apply_network_output(self, raw, batch_size):
        """将网络原始 11 维输出解析为 Gaussian 参数字典。

        Args:
            raw: 原始参数 ``[B, N, 11]``。
            batch_size: 当前 batch 大小（用于扩展网格坐标）。

        Returns:
            dict: 含 ``xyz``、``intensity``、``scaling``、``rotation`` 键的字典。
        """
        xyz = self._decode_xyz(raw[..., 0:3], batch_size)
        return {
            'xyz': xyz,
            'intensity': raw[..., 3:4],
            'scaling': raw[..., 4:7],
            'rotation': raw[..., 7:11],   # todo 激活函数？？？  Splatter-image / CUDA算子 有无值域约束范围？？ ！！！！
        }

    def forward(self, fbp, img_size=None):
        """FBP 体前向预测稠密 Gaussian 参数。

        Args:
            fbp: 归一化 FBP ``[B, 1, z, y, x]``。
            img_size: 保留兼容，未使用。

        Returns:
            list[dict]: 长度 ``B``，每项含 ``xyz``、``intensity``、``scaling``、``rotation``。
        """
        del img_size
        feat = self.unet(fbp)
        if tuple(feat.shape[2:]) != self.gaussian_grid_size:
            raise RuntimeError(
                f'UNet output {tuple(feat.shape[2:])} != gaussian_grid_size {self.gaussian_grid_size}. '
                f'Check unet_output_level and config gaussian_grid_size.'
            )
        raw = self.head(feat)
        raw = raw.permute(0, 2, 3, 4, 1).reshape(fbp.shape[0], -1, GAUSSIAN_PARAM_CHANNELS)

        outputs = []
        for b in range(fbp.shape[0]):
            out = self._apply_network_output(raw[b:b + 1], 1)
            outputs.append({k: v[0] for k, v in out.items()})

        with torch.no_grad():
            xyz = torch.stack([o['xyz'] for o in outputs], dim=0)
            grid = self._grid_xyz.to(xyz.device, dtype=xyz.dtype)
            xyz_disp = (xyz - grid.unsqueeze(0)).abs().mean().item()
            self.last_forward_metrics = {
                'raw/abs_mean': raw.abs().mean().item(),
                'param/xyz_mean': xyz.mean().item(),
                'param/xyz_disp_mean': xyz_disp,
                'param/intensity_mean': torch.sigmoid(raw[..., 3:4]).mean().item(),
                'param/scaling_mean': torch.exp(raw[..., 4:7]).mean().item(),
                'grid/size': (
                    f'{self.gaussian_grid_size[0]}x'
                    f'{self.gaussian_grid_size[1]}x'
                    f'{self.gaussian_grid_size[2]}'
                ),
                'unet/output_level': self.unet_output_level,
                'xyz/mode': self.xyz_mode,
            }
        return outputs
