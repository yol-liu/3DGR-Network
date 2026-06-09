import torch

import torch.nn as nn

import torch.nn.functional as F



from models.gaussian_utils import compute_fbp_gradient_indices, gather_voxel_features





class ConvBlock3d(nn.Module):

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





class UNet3D(nn.Module):

    def __init__(self, in_ch=1, base_ch=16, out_ch=11):

        super().__init__()

        self.enc1 = ConvBlock3d(in_ch, base_ch)

        self.enc2 = ConvBlock3d(base_ch, base_ch * 2)

        self.enc3 = ConvBlock3d(base_ch * 2, base_ch * 4)

        self.pool = nn.MaxPool3d(2)



        self.bottleneck = ConvBlock3d(base_ch * 4, base_ch * 8)



        self.up3 = nn.ConvTranspose3d(base_ch * 8, base_ch * 4, 2, stride=2)

        self.dec3 = ConvBlock3d(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose3d(base_ch * 4, base_ch * 2, 2, stride=2)

        self.dec2 = ConvBlock3d(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose3d(base_ch * 2, base_ch, 2, stride=2)

        self.dec1 = ConvBlock3d(base_ch * 2, base_ch)



        self.head = nn.Conv3d(base_ch, out_ch, 1)



    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))



        b = self.bottleneck(self.pool(e3))



        d3 = self.up3(b)

        if d3.shape[-3:] != e3.shape[-3:]:

            d3 = F.interpolate(d3, size=e3.shape[-3:], mode='trilinear', align_corners=False)

        d3 = self.dec3(torch.cat([d3, e3], dim=1))



        d2 = self.up2(d3)

        if d2.shape[-3:] != e2.shape[-3:]:

            d2 = F.interpolate(d2, size=e2.shape[-3:], mode='trilinear', align_corners=False)

        d2 = self.dec2(torch.cat([d2, e2], dim=1))



        d1 = self.up1(d2)

        if d1.shape[-3:] != e1.shape[-3:]:

            d1 = F.interpolate(d1, size=e1.shape[-3:], mode='trilinear', align_corners=False)

        d1 = self.dec1(torch.cat([d1, e1], dim=1))



        return self.head(d1)





class CTGaussianPredictor(nn.Module):

    """

    Scheme A+: FBP volume -> 3D UNet -> sparse Gaussian parameters.

    Centers start from FBP gradient top-k anchors + learned xyz offset.

    """



    def __init__(

        self,

        num_gaussians=16384,

        start_ratio=0.15,

        air_threshold=0.05,

        ini_sigma=0.15,

        base_ch=16,

        xyz_offset_scale=0.15,

    ):

        super().__init__()

        self.num_gaussians = num_gaussians

        self.start_ratio = start_ratio

        self.air_threshold = air_threshold

        self.ini_sigma = ini_sigma

        self.xyz_offset_scale = xyz_offset_scale

        self.unet = UNet3D(in_ch=1, base_ch=base_ch, out_ch=11)



    def forward(self, fbp, img_size):

        """

        Args:

            fbp: [B, 1, D, H, W] normalized FBP volume

            img_size: (D, H, W)

        Returns:

            list of dicts length B with keys xyz, intensity, scaling, rotation

        """

        B, _, D, H, W = fbp.shape

        feat = self.unet(fbp)

        _, indices, coords = self._select_indices_and_coords(fbp)



        gathered = gather_voxel_features(feat, indices)

        intensity_raw = gathered[..., 0:1]

        scaling_raw = gathered[..., 1:4]

        rotation_raw = gathered[..., 4:8]

        xyz_offset_raw = gathered[..., 8:11]



        device = fbp.device

        norm = torch.tensor([D, H, W], dtype=torch.float32, device=device)

        outputs = []



        for b in range(B):

            anchor = coords[b].float() / norm

            xyz_offset = torch.tanh(xyz_offset_raw[b]) * self.xyz_offset_scale

            xyz = torch.sigmoid((anchor + xyz_offset - 0.5) * 10.0)

            intensity = intensity_raw[b]

            scaling = scaling_raw[b] + torch.log(torch.tensor(self.ini_sigma, device=device))

            rotation = rotation_raw[b]



            outputs.append({

                'xyz': xyz,

                'intensity': intensity,

                'scaling': scaling,

                'rotation': rotation,

            })

        return outputs



    def _select_indices_and_coords(self, fbp):

        indices, coords = compute_fbp_gradient_indices(

            fbp,

            self.num_gaussians,

            start_ratio=self.start_ratio,

            air_threshold=self.air_threshold,

        )

        return fbp, indices, coords

