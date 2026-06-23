"""FBP 体 → 3D UNet → 稠密 Gaussian 参数预测（dec2 尺度 50×64×64）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from gs_utils.general_utils import inverse_sigmoid

GAUSSIAN_PARAM_CHANNELS = 11


class ConvBlock3d(nn.Module):
    """3D 卷积块：Conv3d + GroupNorm + ReLU ×2。"""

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
        return self.block(x)


class FBPUNet3D(nn.Module):
    """
    3D UNet：enc1 全分辨率 → enc2/enc3/bottleneck 下采样 → dec1/dec2 上采样。

    输入 FBP [B, 1, z, y, x]，输出 dec2 特征 [B, 128, z/2, y/2, x/2]。
    """

    def __init__(self, in_ch=1):
        super().__init__()
        self.enc1 = ConvBlock3d(in_ch, 64)
        self.enc2 = ConvBlock3d(64, 128)
        self.enc3 = ConvBlock3d(128, 256)
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock3d(256, 512)
        self.dec1 = ConvBlock3d(512 + 256, 256)
        self.dec2 = ConvBlock3d(256 + 128, 128)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d1 = F.interpolate(b, size=e3.shape[2:], mode='trilinear', align_corners=True)
        d1 = self.dec1(torch.cat([d1, e3], dim=1))

        d2 = F.interpolate(d1, size=e2.shape[2:], mode='trilinear', align_corners=True)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        return d2


class GaussianParamHead3d(nn.Module):
    """1×1×1 卷积头：dec2 特征 → 11 维 Gaussian 参数。"""

    def __init__(self, in_ch=128, ini_sigma=0.01, ini_intensity=0.04):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, GAUSSIAN_PARAM_CHANNELS, 1)
        self._init_bias(ini_sigma, ini_intensity)

    def _init_bias(self, ini_sigma, ini_intensity):
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            self.conv.bias[3] = inverse_sigmoid(torch.tensor(float(ini_intensity)))
            self.conv.bias[4:7] = torch.log(torch.tensor(float(ini_sigma)))
            self.conv.bias[7] = 1.0

    def forward(self, x):
        return self.conv(x)


class CTGaussianPredictor(nn.Module):
    """
    FBP [B,1,z,y,x] → UNet → 50×64×64 个 Gaussian，各 11 维参数。

    输出 dict：xyz, intensity, scaling, rotation（展平为 N=204800）。
    """

    def __init__(self, ini_sigma=0.01, ini_intensity=0.04, gaussian_grid_size=(50, 64, 64)):
        super().__init__()
        self.gaussian_grid_size = tuple(gaussian_grid_size)
        self.num_gaussians = int(self.gaussian_grid_size[0] * self.gaussian_grid_size[1] * self.gaussian_grid_size[2])
        self.ini_sigma = ini_sigma
        self.ini_intensity = ini_intensity
        self.unet = FBPUNet3D(in_ch=1)
        self.head = GaussianParamHead3d(in_ch=128, ini_sigma=ini_sigma, ini_intensity=ini_intensity)
        self.register_buffer('_grid_xyz', self._build_grid_xyz(gaussian_grid_size), persistent=False)
        self.last_forward_metrics = {}

    @staticmethod
    def _build_grid_xyz(grid_size):
        """dec2 网格中心归一化坐标 [N, 3]，顺序 [z, y, x]。"""
        d, h, w = grid_size
        zz = torch.linspace(0.0, 1.0, d)
        yy = torch.linspace(0.0, 1.0, h)
        xx = torch.linspace(0.0, 1.0, w)
        z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
        return torch.stack([z, y, x], dim=-1).reshape(-1, 3)

    def _apply_network_output(self, raw, batch_size):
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
        Args:
            fbp: [B, 1, z, y, x] 归一化 FBP
            img_size: 保留兼容，未使用
        Returns:
            list[dict] 长度 B
        """
        del img_size
        feat = self.unet(fbp)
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
                'grid/size': f'{self.gaussian_grid_size[0]}x{self.gaussian_grid_size[1]}x{self.gaussian_grid_size[2]}',
            }
        return outputs
