"""
FBP 体 → 3D UNet → 稠密 3D Gaussian 参数预测网络。

主要功能：
  - 3D UNet 从归一化 FBP 提取多尺度特征
  - 1×1×1 卷积头输出每体素 11 维 Gaussian 参数（xyz 偏移、强度、尺度、旋转）
  - 支持 enc1 全分辨率或 enc2 半分辨率输出

被调用方：
  - train_predictor.py（训练 CTGaussianPredictor）
  - infer_ct_recon.py（加载 checkpoint 推理）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from gs_utils.general_utils import inverse_sigmoid

# 每个 Gaussian 的参数通道数：xyz(3) + intensity(1) + scaling(3) + rotation(4)
GAUSSIAN_PARAM_CHANNELS = 11


class ConvBlock3d(nn.Module):
    """
    3D 卷积块：Conv3d + GroupNorm + ReLU ×2。

    主要属性:
      - block: nn.Sequential 卷积模块

    被调用方: FBPUNet3D（编码器/解码器各层）
    """

    def __init__(self, in_ch, out_ch):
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
        """前向传播。调用方: FBPUNet3D.forward。"""
        return self.block(x)


class FBPUNet3D(nn.Module):
    """
    3D UNet：enc1 全分辨率 → enc2/enc3/bottleneck 下采样 → dec1/dec2/(dec0) 上采样。

    主要属性:
      - output_level: 'enc1'（全分辨率）或 'enc2'（半分辨率）
      - dec_channels: 解码器输出通道数，默认 256
      - enc1~enc3, bottleneck, dec1~dec2, dec0: 各层 ConvBlock3d

    主要方法:
      - forward: 输入 FBP [B,1,z,y,x]，返回 UNet 特征图

    被调用方: CTGaussianPredictor（self.unet）
    """

    def __init__(self, in_ch=1, dec_channels=256, output_level='enc1'):
        super().__init__()
        if output_level not in ('enc1', 'enc2'):
            raise ValueError(f"output_level must be 'enc1' or 'enc2', got {output_level!r}")
        self.output_level = output_level
        self.dec_channels = dec_channels

        self.enc1 = ConvBlock3d(in_ch, 64)
        self.enc2 = ConvBlock3d(64, 128)
        self.enc3 = ConvBlock3d(128, 256)
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock3d(256, 512)
        self.dec1 = ConvBlock3d(512 + 256, 256)
        self.dec2 = ConvBlock3d(256 + 128, dec_channels)
        self.dec0 = ConvBlock3d(dec_channels + 64, dec_channels)

    def forward(self, x):
        """
        UNet 前向：skip connection 上采样。

        调用方: CTGaussianPredictor.forward
        """
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d1 = F.interpolate(b, size=e3.shape[2:], mode='trilinear', align_corners=True)
        d1 = self.dec1(torch.cat([d1, e3], dim=1))

        d2 = F.interpolate(d1, size=e2.shape[2:], mode='trilinear', align_corners=True)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        if self.output_level == 'enc2':
            return d2

        d0 = F.interpolate(d2, size=e1.shape[2:], mode='trilinear', align_corners=True)
        d0 = self.dec0(torch.cat([d0, e1], dim=1))
        return d0


class GaussianParamHead3d(nn.Module):
    """
    1×1×1 卷积头：UNet 特征 → 11 维 Gaussian 参数字典分量。

    主要属性:
      - conv: 输出 GAUSSIAN_PARAM_CHANNELS 通道的 Conv3d

    被调用方: CTGaussianPredictor（self.head）
    """

    def __init__(self, in_ch=256, ini_sigma=0.01, ini_intensity=0.04):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, GAUSSIAN_PARAM_CHANNELS, 1)
        self._init_bias(ini_sigma, ini_intensity)

    def _init_bias(self, ini_sigma, ini_intensity):
        """偏置初始化：强度/尺度/旋转设为合理初值。调用方: __init__。"""
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            self.conv.bias[3] = inverse_sigmoid(torch.tensor(float(ini_intensity)))
            self.conv.bias[4:7] = torch.log(torch.tensor(float(ini_sigma)))
            self.conv.bias[7] = 1.0

    def forward(self, x):
        """输出 raw 参数 [B, 11, z, y, x]。调用方: CTGaussianPredictor.forward。"""
        return self.conv(x)


def gaussian_grid_for_output_level(img_size, output_level='enc1'):
    """
    根据 UNet 输出尺度推导 Gaussian 网格大小 [z, y, x]。

    enc1 → 与 img_size 相同；enc2 → 各维减半。

    调用方: train_predictor.main、infer_ct_recon.main（配置 gaussian_grid_size）
    """
    if output_level == 'enc1':
        return tuple(img_size)
    if output_level == 'enc2':
        return tuple(s // 2 for s in img_size)
    raise ValueError(f"unknown output_level: {output_level!r}")


class CTGaussianPredictor(nn.Module):
    """
    端到端预测器：FBP [B,1,z,y,x] → 稠密 3D Gaussian 参数。

    主要属性:
      - gaussian_grid_size: Gaussian 网格尺寸 [z, y, x]
      - num_gaussians: 网格体素总数
      - unet: FBPUNet3D 骨干
      - head: GaussianParamHead3d 参数头
      - last_forward_metrics: 最近一次 forward 的统计指标

    主要方法:
      - forward: 返回 list[dict]，每项含 xyz、intensity、scaling、rotation

    被调用方: train_predictor.py、infer_ct_recon.py
    """

    def __init__(
        self,
        ini_sigma=0.01,
        ini_intensity=0.04,
        gaussian_grid_size=(100, 128, 128),
        unet_dec_channels=256,
        unet_output_level='enc1',
    ):
        super().__init__()
        self.gaussian_grid_size = tuple(gaussian_grid_size)
        self.unet_output_level = unet_output_level
        self.unet_dec_channels = unet_dec_channels
        self.num_gaussians = int(
            self.gaussian_grid_size[0] * self.gaussian_grid_size[1] * self.gaussian_grid_size[2]
        )
        self.ini_sigma = ini_sigma
        self.ini_intensity = ini_intensity
        self.unet = FBPUNet3D(
            in_ch=1,
            dec_channels=unet_dec_channels,
            output_level=unet_output_level,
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
        """
        构建网格中心归一化坐标 [N, 3]，顺序 [z, y, x]。

        调用方: CTGaussianPredictor.__init__
        """
        d, h, w = grid_size
        zz = torch.linspace(0.0, 1.0, d)
        yy = torch.linspace(0.0, 1.0, h)
        xx = torch.linspace(0.0, 1.0, w)
        z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
        return torch.stack([z, y, x], dim=-1).reshape(-1, 3)

    def _apply_network_output(self, raw, batch_size):
        """
        将网络 raw 输出解码为 Gaussian 参数字典（xyz 加小偏移并 clamp）。

        调用方: CTGaussianPredictor.forward
        """
        grid_xyz = self._grid_xyz.to(raw.device, dtype=raw.dtype)
        xyz = (grid_xyz.unsqueeze(0).expand(batch_size, -1, -1)
               + 0.02 * torch.tanh(raw[..., 0:3])).clamp(0.0, 1.0)
        return {
            'xyz': xyz,
            'intensity': raw[..., 3:4],
            'scaling': raw[..., 4:7],
            'rotation': raw[..., 7:11],
        }

    def forward(self, fbp, img_size=None):
        """
        前向推理：FBP → UNet → 参数头 → 逐样本 Gaussian dict。

        Args:
            fbp: [B, 1, z, y, x] 归一化 FBP
            img_size: 保留兼容，未使用
        Returns:
            list[dict] 长度 B，每项含 xyz/intensity/scaling/rotation

        调用方:
          - train_predictor.predict_volumes
          - infer_ct_recon.main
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
            self.last_forward_metrics = {
                'raw/abs_mean': raw.abs().mean().item(),
                'param/xyz_mean': xyz.mean().item(),
                'param/intensity_mean': torch.sigmoid(raw[..., 3:4]).mean().item(),
                'param/scaling_mean': torch.exp(raw[..., 4:7]).mean().item(),
                'grid/size': (
                    f'{self.gaussian_grid_size[0]}x'
                    f'{self.gaussian_grid_size[1]}x'
                    f'{self.gaussian_grid_size[2]}'
                ),
                'unet/output_level': self.unet_output_level,
            }
        return outputs
