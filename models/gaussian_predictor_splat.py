"""Splatter-Image 风格 3D SongUNet：残差块 + 自注意力 → 稠密 11 维 Gaussian。

结构对齐 ``splatter-image/scene/gaussian_predictor.py`` 中的 EDM/SongUNet
（残差 UNetBlock、可选 self-attention），改为 3D 卷积以适配本项目 FBP 体输入。
输出接口与 ``CTGaussianPredictor`` 一致，便于 ``train_predictor`` 切换。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import silu
from torch.utils.checkpoint import checkpoint

from gs_utils.general_utils import inverse_sigmoid
from models.gaussian_predictor import (
    GAUSSIAN_PARAM_CHANNELS,
    GaussianParamHead3d,
)


# ---------------------------------------------------------------------------
# EDM-style layers (3D), adapted from splatter-image / NVlabs EDM
# ---------------------------------------------------------------------------

def weight_init(shape, mode, fan_in, fan_out):
    if mode == 'xavier_uniform':
        return np.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
    if mode == 'xavier_normal':
        return np.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == 'kaiming_uniform':
        return np.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
    if mode == 'kaiming_normal':
        return np.sqrt(1 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')


class Conv3d(nn.Module):
    """3D 卷积，可选上/下采样（与 EDM Conv2d 同逻辑）。"""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel,
        bias=True,
        up=False,
        down=False,
        resample_filter=(1, 1),
        fused_resample=False,
        init_mode='kaiming_normal',
        init_weight=1,
        init_bias=0,
    ):
        assert not (up and down)
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        self.fused_resample = fused_resample
        init_kwargs = dict(
            mode=init_mode,
            fan_in=in_channels * kernel * kernel * kernel,
            fan_out=out_channels * kernel * kernel * kernel,
        )
        self.weight = (
            nn.Parameter(
                weight_init([out_channels, in_channels, kernel, kernel, kernel], **init_kwargs)
                * init_weight
            )
            if kernel
            else None
        )
        self.bias = (
            nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias)
            if kernel and bias
            else None
        )
        f = torch.as_tensor(resample_filter, dtype=torch.float32)
        # 可分离 1D 滤波的三维外积
        f3 = f[:, None, None] * f[None, :, None] * f[None, None, :]
        f3 = f3 / f3.sum()
        self.register_buffer('resample_filter', f3.view(1, 1, *f3.shape) if up or down else None)

    def forward(self, x):
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None
        f = self.resample_filter.to(x.dtype) if self.resample_filter is not None else None
        w_pad = w.shape[-1] // 2 if w is not None else 0
        f_pad = (f.shape[-1] - 1) // 2 if f is not None else 0
        gain = float(f.shape[-1] ** 3) if f is not None else 1.0  # 2D 用 4=2^2；3D 用 8=2^3

        if self.fused_resample and self.up and w is not None:
            x = torch.nn.functional.conv_transpose3d(
                x,
                f.mul(gain).tile([self.in_channels, 1, 1, 1, 1]),
                groups=self.in_channels,
                stride=2,
                padding=max(f_pad - w_pad, 0),
            )
            x = torch.nn.functional.conv3d(x, w, padding=max(w_pad - f_pad, 0))
        elif self.fused_resample and self.down and w is not None:
            x = torch.nn.functional.conv3d(x, w, padding=w_pad + f_pad)
            x = torch.nn.functional.conv3d(
                x, f.tile([self.out_channels, 1, 1, 1, 1]), groups=self.out_channels, stride=2,
            )
        else:
            if self.up:
                x = torch.nn.functional.conv_transpose3d(
                    x,
                    f.mul(gain).tile([self.in_channels, 1, 1, 1, 1]),
                    groups=self.in_channels,
                    stride=2,
                    padding=f_pad,
                )
            if self.down:
                x = torch.nn.functional.conv3d(
                    x, f.tile([self.in_channels, 1, 1, 1, 1]), groups=self.in_channels,
                    stride=2, padding=f_pad,
                )
            if w is not None:
                x = torch.nn.functional.conv3d(x, w, padding=w_pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1, 1))
        return x


class GroupNorm(nn.Module):
    def __init__(self, num_channels, num_groups=32, min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups, num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        return torch.nn.functional.group_norm(
            x,
            num_groups=self.num_groups,
            weight=self.weight.to(x.dtype),
            bias=self.bias.to(x.dtype),
            eps=self.eps,
        )


class AttentionOp(torch.autograd.Function):
    """softmax(Q^T K)，计算用 FP32。"""

    @staticmethod
    def forward(ctx, q, k):
        w = (
            torch.einsum(
                'ncq,nck->nqk',
                q.to(torch.float32),
                (k / np.sqrt(k.shape[1])).to(torch.float32),
            )
            .softmax(dim=2)
            .to(q.dtype)
        )
        ctx.save_for_backward(q, k, w)
        return w

    @staticmethod
    def backward(ctx, dw):
        q, k, w = ctx.saved_tensors
        db = torch._softmax_backward_data(
            grad_output=dw.to(torch.float32),
            output=w.to(torch.float32),
            dim=2,
            input_dtype=torch.float32,
        )
        dq = torch.einsum('nck,nqk->ncq', k.to(torch.float32), db).to(q.dtype) / np.sqrt(k.shape[1])
        dk = torch.einsum('ncq,nqk->nck', q.to(torch.float32), db).to(k.dtype) / np.sqrt(k.shape[1])
        return dq, dk


class UNetBlock3d(nn.Module):
    """残差 UNet 块：Norm-SiLU-Conv ×2，可选 self-attention（对齐 splatter-image）。"""

    def __init__(
        self,
        in_channels,
        out_channels,
        up=False,
        down=False,
        attention=False,
        num_heads=None,
        channels_per_head=64,
        dropout=0.0,
        skip_scale=1.0,
        eps=1e-5,
        resample_filter=(1, 1),
        resample_proj=False,
        init=None,
        init_zero=None,
        init_attn=None,
    ):
        super().__init__()
        init = init or dict(init_mode='xavier_uniform')
        init_zero = init_zero or dict(init_mode='xavier_uniform', init_weight=1e-5)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = (
            0 if not attention
            else (num_heads if num_heads is not None else out_channels // channels_per_head)
        )
        self.dropout = dropout
        self.skip_scale = skip_scale

        self.norm0 = GroupNorm(num_channels=in_channels, eps=eps)
        self.conv0 = Conv3d(
            in_channels=in_channels, out_channels=out_channels, kernel=3,
            up=up, down=down, resample_filter=resample_filter, **init,
        )
        self.norm1 = GroupNorm(num_channels=out_channels, eps=eps)
        self.conv1 = Conv3d(
            in_channels=out_channels, out_channels=out_channels, kernel=3, **init_zero,
        )

        self.skip = None
        if out_channels != in_channels or up or down:
            kernel = 1 if resample_proj or out_channels != in_channels else 0
            self.skip = Conv3d(
                in_channels=in_channels, out_channels=out_channels, kernel=kernel,
                up=up, down=down, resample_filter=resample_filter, **init,
            )

        if self.num_heads:
            attn_init = init_attn if init_attn is not None else init
            self.norm2 = GroupNorm(num_channels=out_channels, eps=eps)
            self.qkv = Conv3d(
                in_channels=out_channels, out_channels=out_channels * 3, kernel=1, **attn_init,
            )
            self.proj = Conv3d(
                in_channels=out_channels, out_channels=out_channels, kernel=1, **init_zero,
            )

    def forward(self, x):
        orig = x
        x = self.conv0(silu(self.norm0(x)))
        x = silu(self.norm1(x))
        x = self.conv1(torch.nn.functional.dropout(x, p=self.dropout, training=self.training))
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.num_heads:
            q, k, v = (
                self.qkv(self.norm2(x))
                .reshape(x.shape[0] * self.num_heads, x.shape[1] // self.num_heads, 3, -1)
                .unbind(2)
            )
            w = AttentionOp.apply(q, k)
            a = torch.einsum('nqk,nck->ncq', w, v)
            x = self.proj(a.reshape(*x.shape)).add_(x)
            x = x * self.skip_scale
        return x


class SongUNet3d(nn.Module):
    """3D SongUNet（DDPM++ / EDM 结构）：多分辨率残差块 + 指定分辨率自注意力。"""

    def __init__(
        self,
        img_resolution,
        in_channels,
        out_channels,
        model_channels=64,
        channel_mult=(1, 2, 2, 2),
        num_blocks=2,
        attn_resolutions=(16,),
        dropout=0.0,
        resample_filter=(1, 1),
        gradient_checkpointing=False,
    ):
        super().__init__()
        self.img_resolution = int(img_resolution)
        self.out_channels = out_channels
        self.gradient_checkpointing = bool(gradient_checkpointing)
        channel_mult = list(channel_mult)
        attn_resolutions = set(int(r) for r in attn_resolutions)

        init = dict(init_mode='xavier_uniform')
        init_zero = dict(init_mode='xavier_uniform', init_weight=1e-5)
        init_attn = dict(init_mode='xavier_uniform', init_weight=np.sqrt(0.2))
        block_kwargs = dict(
            num_heads=1,
            dropout=dropout,
            skip_scale=np.sqrt(0.5),
            eps=1e-6,
            resample_filter=resample_filter,
            resample_proj=True,
            init=init,
            init_zero=init_zero,
            init_attn=init_attn,
        )

        self.enc = nn.ModuleDict()
        cout = in_channels
        for level, mult in enumerate(channel_mult):
            res = self.img_resolution >> level
            if level == 0:
                cin = cout
                cout = model_channels
                self.enc[f'{res}_conv'] = Conv3d(
                    in_channels=cin, out_channels=cout, kernel=3, **init,
                )
            else:
                self.enc[f'{res}_down'] = UNetBlock3d(
                    in_channels=cout, out_channels=cout, down=True, **block_kwargs,
                )
            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = res in attn_resolutions
                self.enc[f'{res}_block{idx}'] = UNetBlock3d(
                    in_channels=cin, out_channels=cout, attention=attn, **block_kwargs,
                )
        skips = [block.out_channels for name, block in self.enc.items()]

        self.dec = nn.ModuleDict()
        for level, mult in reversed(list(enumerate(channel_mult))):
            res = self.img_resolution >> level
            if level == len(channel_mult) - 1:
                self.dec[f'{res}_in0'] = UNetBlock3d(
                    in_channels=cout, out_channels=cout, attention=True, **block_kwargs,
                )
                self.dec[f'{res}_in1'] = UNetBlock3d(
                    in_channels=cout, out_channels=cout, **block_kwargs,
                )
            else:
                self.dec[f'{res}_up'] = UNetBlock3d(
                    in_channels=cout, out_channels=cout, up=True, **block_kwargs,
                )
            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (idx == num_blocks and res in attn_resolutions)
                self.dec[f'{res}_block{idx}'] = UNetBlock3d(
                    in_channels=cin, out_channels=cout, attention=attn, **block_kwargs,
                )
            if level == 0:
                self.dec[f'{res}_aux_norm'] = GroupNorm(num_channels=cout, eps=1e-6)
                self.dec[f'{res}_aux_conv'] = Conv3d(
                    in_channels=cout, out_channels=out_channels, kernel=3,
                    init_weight=0.2, **init,
                )

    def _run(self, block, x):
        if self.gradient_checkpointing and self.training and isinstance(block, UNetBlock3d):
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x):
        # Encoder
        skips = []
        for name, block in self.enc.items():
            x = self._run(block, x)
            skips.append(x)

        # Decoder
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if name.endswith('_aux_norm'):
                tmp = block(x)
            elif name.endswith('_aux_conv'):
                tmp = block(silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    x = torch.cat([x, skips.pop()], dim=1)
                x = self._run(block, x)
        return aux


class CTGaussianPredictorSplat(nn.Module):
    """
    FBP [B,1,z,y,x] → 3D SongUNet（残差 + 注意力）→ 稠密 Gaussian 11 维参数。

    输出与 ``CTGaussianPredictor`` 相同：``list[dict(xyz, intensity, scaling, rotation)]``。
    """

    def __init__(
        self,
        ini_sigma=0.01,
        ini_intensity=0.04,
        gaussian_grid_size=(128, 128, 128),
        model_channels=64,
        channel_mult=(1, 2, 2, 2),
        num_blocks=2,
        attn_resolutions=(16,),
        dropout=0.0,
        feat_channels=None,
        xyz_mode='free',
        xyz_offset_scale=0.5,
        gradient_checkpointing=False,
    ):
        super().__init__()
        if xyz_mode not in ('free', 'residual'):
            raise ValueError(f"xyz_mode must be 'free' or 'residual', got {xyz_mode!r}")

        self.gaussian_grid_size = tuple(int(s) for s in gaussian_grid_size)
        if len(set(self.gaussian_grid_size)) != 1:
            raise ValueError(
                f'SongUNet3d currently requires cubic grid, got {self.gaussian_grid_size}'
            )
        img_res = self.gaussian_grid_size[0]
        n_levels = len(channel_mult)
        stride = 2 ** (n_levels - 1)
        if img_res % stride != 0:
            raise ValueError(
                f'gaussian_grid_size={img_res} not divisible by {stride} '
                f'(channel_mult levels={n_levels})'
            )

        self.xyz_mode = xyz_mode
        self.xyz_offset_scale = float(xyz_offset_scale)
        self.model_channels = int(model_channels)
        self.channel_mult = tuple(int(c) for c in channel_mult)
        self.num_blocks = int(num_blocks)
        self.attn_resolutions = tuple(int(r) for r in attn_resolutions)
        self.feat_channels = int(feat_channels) if feat_channels is not None else self.model_channels
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.num_gaussians = int(
            self.gaussian_grid_size[0] * self.gaussian_grid_size[1] * self.gaussian_grid_size[2]
        )
        self.ini_sigma = ini_sigma
        self.ini_intensity = ini_intensity

        self.backbone = SongUNet3d(
            img_resolution=img_res,
            in_channels=1,
            out_channels=self.feat_channels,
            model_channels=self.model_channels,
            channel_mult=self.channel_mult,
            num_blocks=self.num_blocks,
            attn_resolutions=self.attn_resolutions,
            dropout=dropout,
            gradient_checkpointing=self.gradient_checkpointing,
        )
        self.head = GaussianParamHead3d(
            in_ch=self.feat_channels,
            ini_sigma=ini_sigma,
            ini_intensity=ini_intensity,
        )
        self.register_buffer(
            '_grid_xyz', self._build_grid_xyz(self.gaussian_grid_size), persistent=False,
        )
        self.last_forward_metrics = {}

    @staticmethod
    def _build_grid_xyz(grid_size):
        d, h, w = grid_size
        zz = torch.linspace(0.0, 1.0, d)
        yy = torch.linspace(0.0, 1.0, h)
        xx = torch.linspace(0.0, 1.0, w)
        z, y, x = torch.meshgrid(zz, yy, xx, indexing='ij')
        return torch.stack([z, y, x], dim=-1).reshape(-1, 3)

    def _decode_xyz(self, raw_xyz, batch_size):
        grid_xyz = self._grid_xyz.to(raw_xyz.device, dtype=raw_xyz.dtype)
        grid = grid_xyz.unsqueeze(0).expand(batch_size, -1, -1)
        if self.xyz_mode == 'free':
            eps = 1e-4
            grid_c = grid.clamp(eps, 1.0 - eps)
            logit_grid = torch.log(grid_c / (1.0 - grid_c))
            return torch.sigmoid(logit_grid + raw_xyz)
        xyz = grid + self.xyz_offset_scale * torch.tanh(raw_xyz)
        return xyz.clamp(0.0, 1.0)

    def _apply_network_output(self, raw, batch_size):
        xyz = self._decode_xyz(raw[..., 0:3], batch_size)
        return {
            'xyz': xyz,
            'intensity': raw[..., 3:4],
            'scaling': raw[..., 4:7],
            'rotation': raw[..., 7:11],
        }

    def forward(self, fbp, img_size=None):
        del img_size
        feat = self.backbone(fbp)
        if tuple(feat.shape[2:]) != self.gaussian_grid_size:
            raise RuntimeError(
                f'SongUNet3d output {tuple(feat.shape[2:])} != '
                f'gaussian_grid_size {self.gaussian_grid_size}'
            )
        raw = self.head(feat)
        raw = raw.permute(0, 2, 3, 4, 1).reshape(
            fbp.shape[0], -1, GAUSSIAN_PARAM_CHANNELS,
        )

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
                'backbone': 'song_unet3d',
                'xyz/mode': self.xyz_mode,
                'splat/model_channels': self.model_channels,
                'splat/num_blocks': self.num_blocks,
            }
        return outputs
