"""
EDM-style 3D Gaussian Predictor for CBCT reconstruction.

Adapted from ``splatter-image/scene/gaussian_predictor.py`` (CVPR 2024,
"Splatter Image: Ultra-Fast Single-View 3D Reconstruction"), which uses a
DDPM++ / NCSN++ (EDM) U-Net for single-view-to-3D prediction.

This module generalises that architecture to **3D volumes** for CT
reconstruction:

* Input:  FBP (filtered back-projection) volume  [B, 1, z, y, x]
* Output: Gaussian parameters for a dense 3D grid [B, N, 11]
         (xyz, intensity, scaling, rotation)

All rendering and intensity computation reuse the existing
``3DGR-Network`` CUDA kernel (``Compute_intensity.compute_intensity``)
and ``GaussianModel.voxelize``.

----------------------------------------------------------------------------
Copyright notice for the EDM-derived building blocks (Conv3d, GroupNorm,
AttentionOp, UNetBlock3D, SongUNet3D):
Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES.  Licensed under
CC-BY-NC-SA-4.0 (non-commercial).  The 3D adaptations below are covered
by the same licence.
----------------------------------------------------------------------------
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GAUSSIAN_PARAM_CHANNELS: int = 11
"""Per-Gaussian raw parameter vector length:
[x, y, z] offset  (3)
[intensity]       (1)
[scale_x, y, z]   (3)
[rot_r, x, y, z]  (4)
"""


# ═══════════════════════════════════════════════════════════════════════════
# Generic EDM-style weight initialisation
# ═══════════════════════════════════════════════════════════════════════════

def _weight_init(shape, mode, fan_in, fan_out):
    if mode == "xavier_uniform":
        return np.sqrt(6.0 / (fan_in + fan_out)) * (torch.rand(*shape) * 2.0 - 1.0)
    if mode == "xavier_normal":
        return np.sqrt(2.0 / (fan_in + fan_out)) * torch.randn(*shape)
    if mode == "kaiming_uniform":
        return np.sqrt(3.0 / fan_in) * (torch.rand(*shape) * 2.0 - 1.0)
    if mode == "kaiming_normal":
        return np.sqrt(1.0 / fan_in) * torch.randn(*shape)
    raise ValueError(f'Invalid init mode "{mode}"')


# ═══════════════════════════════════════════════════════════════════════════
# EDM 3D building blocks  (adapted from Conv2d → Conv3d, etc.)
# ═══════════════════════════════════════════════════════════════════════════

class Linear(nn.Module):
    """EDM-style fully-connected layer (row-vector convention)."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        init_mode="kaiming_normal",
        init_weight=1.0,
        init_bias=0.0,
    ):
        super().__init__()
        kw = dict(mode=init_mode, fan_in=in_features, fan_out=out_features)
        self.weight = nn.Parameter(
            _weight_init((out_features, in_features), **kw) * init_weight
        )
        self.bias = (
            nn.Parameter(_weight_init((out_features,), **kw) * init_bias)
            if bias
            else None
        )

    def forward(self, x):
        x = x @ self.weight.to(x.dtype).t()
        if self.bias is not None:
            x = x.add_(self.bias.to(x.dtype))
        return x


class Conv3d(nn.Module):
    """3-D convolution with (optional) strided down/up-sampling.

    No fused-resample path (simpler than the EDM 2-D Conv2d).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel,
        bias=True,
        up=False,
        down=False,
        init_mode="kaiming_normal",
        init_weight=1.0,
        init_bias=0.0,
    ):
        assert not (up and down), "up and down cannot both be True"
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.up = up
        self.down = down
        kernel_int = int(kernel)
        fan_in = in_channels * kernel_int * kernel_int * kernel_int
        fan_out = out_channels * kernel_int * kernel_int * kernel_int
        kw = dict(mode=init_mode, fan_in=fan_in, fan_out=fan_out)
        self.weight = (
            nn.Parameter(
                _weight_init(
                    (out_channels, in_channels, kernel_int, kernel_int, kernel_int),
                    **kw,
                )
                * init_weight
            )
            if kernel_int > 0
            else None
        )
        self.bias = (
            nn.Parameter(_weight_init((out_channels,), **kw) * init_bias)
            if kernel_int > 0 and bias
            else None
        )

    def forward(self, x, N_views_xa=1):
        _ = N_views_xa  # unused, kept for API compatibility
        w = self.weight.to(x.dtype) if self.weight is not None else None
        b = self.bias.to(x.dtype) if self.bias is not None else None

        stride = 2 if self.down or self.up else 1
        pad = w.shape[-1] // 2 if w is not None else 0

        if self.up:
            x = F.interpolate(x, scale_factor=2.0, mode="trilinear",
                              align_corners=False)
        if w is not None:
            x = F.conv3d(x, w, bias=None, stride=stride, padding=pad)
        if b is not None:
            x = x.add_(b.reshape(1, -1, 1, 1, 1))
        return x


class GroupNorm(nn.Module):
    """EDM-style GroupNorm (same as 2-D, works for any spatial dims)."""

    def __init__(self, num_channels, num_groups=32,
                 min_channels_per_group=4, eps=1e-5):
        super().__init__()
        self.num_groups = min(num_groups,
                              num_channels // min_channels_per_group)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x, N_views_xa=1):
        _ = N_views_xa
        return F.group_norm(x, self.num_groups,
                            weight=self.weight.to(x.dtype),
                            bias=self.bias.to(x.dtype),
                            eps=self.eps)


# --------------------------------------------------------------------------
# 3-D Self-Attention  (flatten(-3) → scaled-dot-product → reshape back)
# --------------------------------------------------------------------------

class AttentionOp3D(torch.autograd.Function):
    """Hand-rolled attention with FP32 intermediate precision."""

    @staticmethod
    def forward(ctx, q, k):
        w = (
            torch.einsum(
                "ncq,nck->nqk", q.to(torch.float32),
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
        scale = 1.0 / np.sqrt(k.shape[1])
        dq = torch.einsum("nck,nqk->ncq",
                          k.to(torch.float32), db).to(q.dtype) * scale
        dk = torch.einsum("ncq,nqk->nck",
                          q.to(torch.float32), db).to(k.dtype) * scale
        return dq, dk


class SelfAttention3D(nn.Module):
    """Multi-head self-attention over flattened spatial voxels."""

    def __init__(self, channels, num_heads=1):
        super().__init__()
        self.num_heads = num_heads
        self.norm = GroupNorm(channels)
        self.qkv = Conv3d(channels, channels * 3, kernel=1,
                          init_mode="xavier_uniform",
                          init_weight=np.sqrt(0.2))
        self.proj = Conv3d(channels, channels, kernel=1,
                           init_mode="xavier_uniform",
                           init_weight=1e-5)

    def forward(self, x):
        B, C, D, H, W = x.shape
        N = D * H * W
        h = self.num_heads
        head_dim = C // h

        qkv = self.qkv(self.norm(x))          # [B, 3C, D, H, W]
        qkv = qkv.reshape(B, 3, h, head_dim, N)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]   # each [B, h, C//h, N]
        q = q.reshape(B * h, head_dim, N)
        k = k.reshape(B * h, head_dim, N)
        v = v.reshape(B * h, head_dim, N)

        w = AttentionOp3D.apply(q, k)          # [B*h, N, N]
        a = torch.einsum("nqk,nck->ncq", w, v) # [B*h, C//h, N]
        a = a.reshape(B, C, D, H, W)
        x = self.proj(a).add_(x)
        return x


# --------------------------------------------------------------------------
# UNetBlock3D  -- EDM-style residual block with FiLM and self-attention
# --------------------------------------------------------------------------

class UNetBlock3D(nn.Module):
    """EDM U-Net block adapted to 3-D.

    Supports: FiLM conditioning, self-attention, and residual skip with
    optional strided down / up-sampling.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        emb_channels=None,
        up=False,
        down=False,
        attention=False,
        num_heads=1,
        dropout=0.0,
        skip_scale=1.0,
        eps=1e-5,
        adaptive_scale=False,
        init=None,
        init_zero=None,
        init_attn=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.adaptive_scale = adaptive_scale
        self.dropout = dropout
        self.skip_scale = skip_scale

        init = init or dict(init_mode="xavier_uniform")
        init_zero = init_zero or dict(init_mode="xavier_uniform",
                                      init_weight=1e-5)

        if emb_channels is not None:
            self.affine = Linear(
                emb_channels,
                out_channels * (2 if adaptive_scale else 1),
                **init,
            )

        self.norm0 = GroupNorm(in_channels, eps=eps)
        self.conv0 = Conv3d(in_channels, out_channels, kernel=3,
                            up=up, down=down, **init)
        self.norm1 = GroupNorm(out_channels, eps=eps)
        self.conv1 = Conv3d(out_channels, out_channels, kernel=3, **init_zero)

        self.skip = None
        if out_channels != in_channels or up or down:
            self.skip = Conv3d(in_channels, out_channels, kernel=1,
                               up=up, down=down, **init)

        self.attn = None
        if attention:
            self.attn = SelfAttention3D(out_channels, num_heads=num_heads)

    def forward(self, x, emb=None, N_views_xa=1):
        _ = N_views_xa
        orig = x
        x = self.conv0(F.silu(self.norm0(x)))

        if emb is not None:
            params = self.affine(emb)
            # params: [B, out_channels] or [B, 2*out_channels]
            while params.dim() < x.dim():
                params = params.unsqueeze(-1)
            params = params.to(x.dtype)
            if self.adaptive_scale:
                scale, shift = params.chunk(2, dim=1)
                x = F.silu(torch.addcmul(shift, self.norm1(x), scale + 1.0))
            else:
                x = F.silu(self.norm1(x.add_(params)))

        x = F.silu(self.norm1(x))
        x = self.conv1(F.dropout(x, p=self.dropout, training=self.training))
        x = x.add_(self.skip(orig) if self.skip is not None else orig)
        x = x * self.skip_scale

        if self.attn is not None:
            x = self.attn(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════
# SongUNet3D  -- EDM-style 3-D U-Net backbone
# ═══════════════════════════════════════════════════════════════════════════

class SongUNet3D(nn.Module):
    """3-D version of the DDPM++ / NCSN++ (SongUNet) used in EDM.

    Encoder–decoder with skip connections, self-attention at the
    lowest-resolution layers, and optional FiLM conditioning.

    Architecture mirrors ``SongUNet`` from splatter-image exactly, but
    with ``Conv3d`` / ``UNetBlock3D`` instead of 2-D counterparts, and
    no auxiliary encoder branches (``encoder_type='standard'``).
    """

    def __init__(
        self,
        img_resolution=(100, 128, 128),      # input volume shape (D, H, W)
        in_channels=1,
        out_channels=128,                     # decoder output channels
        emb_dim_in=0,                         # FiLM embedding input dim
        model_channels=64,                    # base channel count
        channel_mult=(1, 2, 2),               # per-level multipliers
        channel_mult_emb=4,
        num_blocks=2,                         # blocks per level
        attn_resolutions="bottleneck",        # "bottleneck" or e.g. [16]
        dropout=0.0,
    ):
        super().__init__()
        self.emb_dim_in = emb_dim_in

        emb_channels = (
            model_channels * channel_mult_emb if emb_dim_in > 0 else None
        )

        init = dict(init_mode="xavier_uniform")
        init_zero = dict(init_mode="xavier_uniform", init_weight=1e-5)
        init_attn = dict(init_mode="xavier_uniform",
                         init_weight=np.sqrt(0.2))
        block_kwargs = dict(
            emb_channels=emb_channels,
            num_heads=1,
            dropout=dropout,
            skip_scale=np.sqrt(0.5),
            eps=1e-6,
            adaptive_scale=False,
            init=init,
            init_zero=init_zero,
            init_attn=init_attn,
        )

        # ── FiLM embedding layers ──────────────────────────────────────
        if emb_dim_in > 0:
            self.map_layer0 = Linear(emb_dim_in, emb_channels, **init)
            self.map_layer1 = Linear(emb_channels, emb_channels, **init)

        # ── Encoder ────────────────────────────────────────────────────
        self.enc = nn.ModuleDict()
        cout = in_channels
        resolutions = [
            tuple(r >> i for r in img_resolution)
            for i in range(len(channel_mult))
        ]

        for level, mult in enumerate(channel_mult):
            res = resolutions[level]
            res_key = f"{res[0]}x{res[1]}x{res[2]}"

            if level == 0:
                cin = cout
                cout = model_channels
                self.enc[f"{res_key}_conv"] = Conv3d(
                    cin, cout, kernel=3, **init
                )
            else:
                self.enc[f"{res_key}_down"] = UNetBlock3D(
                    cout, cout, down=True, **block_kwargs
                )

            for idx in range(num_blocks):
                cin = cout
                cout = model_channels * mult
                attn = (
                    (attn_resolutions != "bottleneck")
                    and (res[1] in attn_resolutions)
                )
                self.enc[f"{res_key}_block{idx}"] = UNetBlock3D(
                    cin, cout, attention=attn, **block_kwargs
                )

        # Collect out_channels for decoder skip sizing (excludes aux blocks)
        skips = [
            blk.out_channels
            for name, blk in self.enc.items()
        ]

        # ── Decoder ────────────────────────────────────────────────────
        self.dec = nn.ModuleDict()
        for level in range(len(channel_mult) - 1, -1, -1):
            mult = channel_mult[level]
            res = resolutions[level]
            res_key = f"{res[0]}x{res[1]}x{res[2]}"

            if level == len(channel_mult) - 1:
                attn_bn = isinstance(attn_resolutions, str) and attn_resolutions == "bottleneck"
                self.dec[f"{res_key}_in0"] = UNetBlock3D(
                    cout, cout, attention=attn_bn, **block_kwargs
                )
                self.dec[f"{res_key}_in1"] = UNetBlock3D(
                    cout, cout, attention=False, **block_kwargs
                )
            else:
                self.dec[f"{res_key}_up"] = UNetBlock3D(
                    cout, cout, up=True, **block_kwargs
                )

            for idx in range(num_blocks + 1):
                cin = cout + skips.pop()
                cout = model_channels * mult
                attn = (
                    (idx == num_blocks)
                    and (attn_resolutions != "bottleneck")
                    and (res[1] in attn_resolutions)
                )
                self.dec[f"{res_key}_block{idx}"] = UNetBlock3D(
                    cin, cout, attention=attn, **block_kwargs
                )

            # final output projection at finest level
            if level == 0:
                self.dec[f"{res_key}_aux_norm"] = GroupNorm(
                    cout, eps=1e-6
                )
                self.dec[f"{res_key}_aux_conv"] = Conv3d(
                    cout, out_channels, kernel=3,
                    init_mode="xavier_uniform", init_weight=0.2,
                )

    def forward(self, x, film_emb=None, N_views_xa=1):
        _ = N_views_xa
        emb = None
        if film_emb is not None and self.emb_dim_in > 0:
            if self.emb_dim_in != 1:
                # swap sin/cos (positional-encoding convention)
                film_emb = film_emb.reshape(
                    film_emb.shape[0], 2, -1
                ).flip(1).reshape(*film_emb.shape)
            emb = F.silu(self.map_layer1(F.silu(self.map_layer0(film_emb))))

        # ── Encoder (collect all outputs as skip-connection candidates) ──
        skips = []
        for name, block in self.enc.items():
            if isinstance(block, UNetBlock3D):
                x = block(x, emb=emb)
            else:
                x = block(x)
            skips.append(x)

        # ── Decoder (pop skips when channel count mismatches) ───────────
        aux = None
        tmp = None
        for name, block in self.dec.items():
            if "aux_norm" in name:
                tmp = block(x)
            elif "aux_conv" in name:
                tmp = block(F.silu(tmp))
                aux = tmp if aux is None else tmp + aux
            else:
                if x.shape[1] != block.in_channels:
                    skip = skips.pop()
                    # align spatial dimensions (stride rounding can differ)
                    if skip.shape[2:] != x.shape[2:]:
                        x = F.interpolate(
                            x, size=skip.shape[2:],
                            mode="trilinear", align_corners=False,
                        )
                    x = torch.cat([x, skip], dim=1)
                x = block(x, emb=emb)
        return aux


# ═══════════════════════════════════════════════════════════════════════════
# Output head  (channel-wise initialised like 3DGR-Network)
# ═══════════════════════════════════════════════════════════════════════════

class GaussianParamHead3D(nn.Module):
    """1×1×1 Conv head: backbone features → 11-channel raw parameters."""

    def __init__(self, in_ch, ini_sigma=0.01, ini_intensity=0.04):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, GAUSSIAN_PARAM_CHANNELS, 1)
        self._init_bias(ini_sigma, ini_intensity)

    def _init_bias(self, ini_sigma, ini_intensity):
        from gs_utils.general_utils import inverse_sigmoid
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            # intensity  (channel 3)
            self.conv.bias[3] = inverse_sigmoid(
                torch.tensor(float(ini_intensity))
            )
            # scaling    (channels 4-6)
            self.conv.bias[4:7] = torch.log(
                torch.tensor(float(ini_sigma))
            )
            # rotation r (channel 7)
            self.conv.bias[7] = 1.0

    def forward(self, x):
        return self.conv(x)


# ═══════════════════════════════════════════════════════════════════════════
# EDMGaussianPredictor  -- main predictor class
# ═══════════════════════════════════════════════════════════════════════════

class EDMGaussianPredictor(nn.Module):
    """Feed-forward Gaussian predictor for CBCT 3-D volume reconstruction.

    The network maps a pre-computed FBP volume to a dense set of 3-D
    Gaussians (grid-based).  The rendered intensity volume is obtained
    with ``GaussianModel.voxelize``, and the projection-domain loss is
    computed with ``ConeBeam3DProjector`` — exactly the same scheme as
    ``CTGaussianPredictor`` in 3DGR-Network.

    Parameters
    ----------
    ini_sigma : float
        Initial scaling parameter (passed to output head).
    ini_intensity : float
        Initial intensity parameter.
    gaussian_grid_size : tuple[int, int, int]
        (z, y, x) output grid (default ``(50, 64, 64)`` → 204800 Gaussians).
    backbone_channels : int
        Base channel multiplier for ``SongUNet3D`` (default 64).
    num_blocks : int
        Number of residual blocks per U-Net level (default 2).
    channel_mult : tuple[int, ...]
        Per-level channel multipliers (default ``(1, 2, 2)``).
    dropout : float
        Dropout probability (default 0).
    """

    def __init__(
        self,
        ini_sigma: float = 0.01,
        ini_intensity: float = 0.04,
        gaussian_grid_size: tuple[int, int, int] = (50, 64, 64),
        backbone_channels: int = 64,
        num_blocks: int = 2,
        channel_mult: tuple[int, ...] = (1, 2, 2),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.gaussian_grid_size = tuple(gaussian_grid_size)
        self.num_gaussians = int(
            self.gaussian_grid_size[0]
            * self.gaussian_grid_size[1]
            * self.gaussian_grid_size[2]
        )
        self.ini_sigma = ini_sigma
        self.ini_intensity = ini_intensity

        # ── 3-D EDM U-Net ──────────────────────────────────────────────
        self.unet = SongUNet3D(
            img_resolution=self.gaussian_grid_size,
            in_channels=1,
            out_channels=128,
            emb_dim_in=0,
            model_channels=backbone_channels,
            channel_mult=channel_mult,
            num_blocks=num_blocks,
            dropout=dropout,
            attn_resolutions="bottleneck",
        )

        self.head = GaussianParamHead3D(
            in_ch=128,
            ini_sigma=ini_sigma,
            ini_intensity=ini_intensity,
        )

        # ── Pre-built normalised coordinate grid (buffer) ──────────────
        self.register_buffer(
            "_grid_xyz", self._build_grid_xyz(gaussian_grid_size), persistent=False
        )
        self.last_forward_metrics: dict[str, float | str] = {}

    @staticmethod
    def _build_grid_xyz(grid_size):
        """Normalised [0, 1]³ grid centres, shape [N, 3], order (z, y, x)."""
        d, h, w = grid_size
        zz = torch.linspace(0.0, 1.0, d)
        yy = torch.linspace(0.0, 1.0, h)
        xx = torch.linspace(0.0, 1.0, w)
        z, y, x = torch.meshgrid(zz, yy, xx, indexing="ij")
        return torch.stack([z, y, x], dim=-1).reshape(-1, 3)

    def _apply_network_output(self, raw, batch_size):
        """Convert raw logits to activated Gaussian dict."""
        grid_xyz = self._grid_xyz.to(raw.device, dtype=raw.dtype)
        # positional offset (tanh-bounded to ±2% of the voxel span)
        xyz = (
            grid_xyz.unsqueeze(0).expand(batch_size, -1, -1)
            + 0.02 * torch.tanh(raw[..., :3])
        ).clamp(0.0, 1.0)

        return {
            "xyz": xyz,                     # [B, N, 3]
            "intensity": raw[..., 3:4],     # [B, N, 1]  (raw logit)
            "scaling": raw[..., 4:7],       # [B, N, 3]  (raw log)
            "rotation": raw[..., 7:11],     # [B, N, 4]  (raw quaternion)
        }

    def forward(self, fbp, img_size=None):
        """Predict Gaussian parameters from an FBP volume.

        Parameters
        ----------
        fbp : torch.Tensor
            ``[B, 1, z, y, x]`` normalised FBP.
        img_size : tuple | None
            Kept for API compatibility (unused).

        Returns
        -------
        list[dict]
            Length *B*.  Each dict has keys ``'xyz'``, ``'intensity'``,
            ``'scaling'``, ``'rotation'``.
        """
        _ = img_size

        # ── Interpolate FBP to match the model's target grid ──────────
        fbp = F.interpolate(
            fbp,
            size=self.gaussian_grid_size,
            mode="trilinear",
            align_corners=False,
        )

        feat = self.unet(fbp)   # [B, 128, z, y, x]
        raw = self.head(feat)   # [B, 11, z, y, x]

        # reshape to point list: [B, 11, z, y, x] → [B, N, 11]
        raw = raw.permute(0, 2, 3, 4, 1).reshape(
            fbp.shape[0], -1, GAUSSIAN_PARAM_CHANNELS
        )

        outputs = []
        for b in range(fbp.shape[0]):
            out = self._apply_network_output(raw[b : b + 1], 1)
            outputs.append({k: v[0] for k, v in out.items()})

        # ── Record lightweight metrics ─────────────────────────────────
        with torch.no_grad():
            xyz = torch.stack([o["xyz"] for o in outputs], dim=0)
            self.last_forward_metrics = {
                "raw/abs_mean": raw.abs().mean().item(),
                "param/xyz_mean": xyz.mean().item(),
                "param/intensity_mean": torch.sigmoid(raw[..., 3:4])
                .mean()
                .item(),
                "param/scaling_mean": torch.exp(raw[..., 4:7]).mean().item(),
                "grid/size": f"{self.gaussian_grid_size[0]}x"
                f"{self.gaussian_grid_size[1]}x"
                f"{self.gaussian_grid_size[2]}",
            }
        return outputs


# ═══════════════════════════════════════════════════════════════════════════
# Standalone demo  (requires a pre-saved .npz with 'aapm_3d_ct')
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("EDMGaussianPredictor smoke test")
    B = 1
    Z, Y, X = 100, 128, 128
    model = EDMGaussianPredictor(
        ini_sigma=0.01,
        ini_intensity=0.04,
        gaussian_grid_size=(50, 64, 64),
    )
    fbp = torch.randn(B, 1, Z, Y, X)
    with torch.no_grad():
        out = model(fbp)
    print(f"  Input  shape: {fbp.shape}")
    print(f"  Output #items: {len(out)}")
    for k, v in out[0].items():
        print(f"    {k}: {v.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {total_params / 1e6:.2f} M")
