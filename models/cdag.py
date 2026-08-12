"""Cross-Decoder Attention Gating (CDAG) for sparse skip connections."""

import torch
import torch.nn as nn
import MinkowskiEngine as ME
from MinkowskiEngine import (
    MinkowskiConvolution,
    MinkowskiBatchNorm,
    MinkowskiReLU,
    MinkowskiGlobalPooling,
    MinkowskiGlobalMaxPooling,
)

class SpatialAttentionGate(nn.Module):
    """Gate encoder features with a decoder-conditioned spatial response."""

    def __init__(self, F_g, F_l, F_int, D=3):
        super(SpatialAttentionGate, self).__init__()

        self.W_g = nn.Sequential(
            MinkowskiConvolution(F_g, F_int, kernel_size=1, bias=True, dimension=D),
            MinkowskiBatchNorm(F_int)
        )

        self.W_x = nn.Sequential(
            MinkowskiConvolution(F_l, F_int, kernel_size=1, bias=True, dimension=D),
            MinkowskiBatchNorm(F_int)
        )

        self.psi = nn.Sequential(
            MinkowskiConvolution(F_int, 1, kernel_size=1, bias=True, dimension=D),
            MinkowskiBatchNorm(1),
        )

        self.relu = MinkowskiReLU()

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        psi = self.relu(ME.SparseTensor(
            features=g1.F + x1.F,
            coordinate_map_key=g1.coordinate_map_key,
            coordinate_manager=g1.coordinate_manager
        ))

        psi = self.psi(psi)
        attention = torch.sigmoid(psi.F)  # [N, 1]

        gated_features = attention * x.F

        return ME.SparseTensor(
            features=gated_features,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager
        ), attention

class DualPoolChannelAttention(nn.Module):
    """Combine global average and max pooling for channel attention."""

    def __init__(self, in_channels, reduction=4):
        super(DualPoolChannelAttention, self).__init__()

        internal_channels = max(in_channels // reduction, 8)

        self.gap = MinkowskiGlobalPooling()
        self.gmp = MinkowskiGlobalMaxPooling()

        self.fc1 = nn.Linear(in_channels, internal_channels, bias=True)
        self.fc2 = nn.Linear(internal_channels, in_channels, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x_avg = self.gap(x).F  # [B, C]
        x_avg = self.fc2(self.relu(self.fc1(x_avg)))
        x_avg = torch.sigmoid(x_avg)

        x_max = self.gmp(x).F  # [B, C]
        x_max = self.fc2(self.relu(self.fc1(x_max)))
        x_max = torch.sigmoid(x_max)

        attention = x_avg + x_max  # [B, C]

        return attention

class MultiScaleSpatialAttention(nn.Module):
    """Estimate spatial attention from two sparse convolution scales."""

    def __init__(self, in_channels, reduction=4, D=3):
        super(MultiScaleSpatialAttention, self).__init__()

        reduced_channels = max(in_channels // reduction, 16)

        self.channel_compress = nn.Sequential(
            MinkowskiConvolution(in_channels, reduced_channels, kernel_size=1,
                                dimension=D, bias=True),
            MinkowskiBatchNorm(reduced_channels),
            MinkowskiReLU()
        )

        self.branch1 = nn.Sequential(
            MinkowskiConvolution(reduced_channels, reduced_channels, kernel_size=3,
                                dilation=1, dimension=D, bias=True),
            MinkowskiBatchNorm(reduced_channels),
            MinkowskiReLU()
        )

        self.branch2 = nn.Sequential(
            MinkowskiConvolution(reduced_channels, reduced_channels, kernel_size=3,
                                dilation=3, dimension=D, bias=True),
            MinkowskiBatchNorm(reduced_channels),
            MinkowskiReLU()
        )

        self.conv_out = MinkowskiConvolution(reduced_channels, 1, kernel_size=1,
                                             dimension=D, bias=True)

    def forward(self, x):
        x_compressed = self.channel_compress(x)

        x1 = self.branch1(x_compressed)
        x2 = self.branch2(x_compressed)

        x_fused = ME.SparseTensor(
            features=x1.F + x2.F + x_compressed.F,
            coordinate_map_key=x1.coordinate_map_key,
            coordinate_manager=x1.coordinate_manager
        )

        attention = self.conv_out(x_fused)
        attention_weights = torch.sigmoid(attention.F)  # [N, 1]

        return attention_weights

class PixelAttention(nn.Module):
    """Produce point-channel weights for attention fusion."""

    def __init__(self, in_channels, reduction=4, D=3):
        super(PixelAttention, self).__init__()

        mid_channels = max(in_channels // reduction, 16)

        self.pixel_conv = nn.Sequential(
            MinkowskiConvolution(in_channels * 2, mid_channels, kernel_size=1,
                                dimension=D, bias=True),
            MinkowskiBatchNorm(mid_channels),
            MinkowskiReLU(),
            MinkowskiConvolution(mid_channels, mid_channels, kernel_size=3,
                                dimension=D, bias=True),
            MinkowskiBatchNorm(mid_channels),
            MinkowskiReLU(),
            MinkowskiConvolution(mid_channels, in_channels, kernel_size=1,
                                dimension=D, bias=True),
            MinkowskiBatchNorm(in_channels),
        )

    def forward(self, x, pattn1):
        concat_features = torch.cat([x.F, pattn1.F], dim=1)  # [N, 2C]

        concat_sparse = ME.SparseTensor(
            features=concat_features,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager
        )

        pattn2 = self.pixel_conv(concat_sparse)
        pattn2_weights = torch.sigmoid(pattn2.F)  # [N, C]

        return pattn2_weights

class CDAG(nn.Module):
    """Adaptively gate an encoder skip tensor using decoder features."""

    def __init__(self, F_g, F_l, F_int=None, reduction=4, cfg=None, D=3):
        super(CDAG, self).__init__()

        if F_int is None:
            F_int = max(F_l // 2, 16)

        self.F_l = F_l

        if cfg is None:
            cfg = {}

        spatial_cfg = cfg.get('spatial_gate', {})
        channel_cfg = cfg.get('channel_attention', {})
        multiscale_cfg = cfg.get('multiscale_attention', {})
        pixel_cfg = cfg.get('pixel_attention', {})

        self.use_spatial = spatial_cfg.get('enabled', True) if isinstance(spatial_cfg, dict) else True
        self.use_channel = channel_cfg.get('enabled', True) if isinstance(channel_cfg, dict) else True
        self.use_multiscale = multiscale_cfg.get('enabled', True) if isinstance(multiscale_cfg, dict) else True
        self.use_pixel = pixel_cfg.get('enabled', True) if isinstance(pixel_cfg, dict) else True

        reduction = channel_cfg.get('reduction', reduction) if isinstance(channel_cfg, dict) else reduction

        self.spatial_gate = SpatialAttentionGate(F_g, F_l, F_int, D)

        if self.use_channel:
            self.channel_attn = DualPoolChannelAttention(F_l, reduction)
        else:
            self.channel_attn = None

        if self.use_multiscale:
            self.multiscale_attn = MultiScaleSpatialAttention(F_l, reduction, D)
        else:
            self.multiscale_attn = None

        if self.use_pixel:
            self.pixel_attn = PixelAttention(F_l, reduction, D)
        else:
            self.pixel_attn = None

        self.attn_transform = MinkowskiConvolution(F_l, F_l, kernel_size=1,
                                                   dimension=D, bias=True)

        self.conv_out = MinkowskiConvolution(F_l, F_l, kernel_size=1,
                                             dimension=D, bias=True)

    def forward(self, g, x):
        x_gated, A_spatial = self.spatial_gate(g, x)  # A_spatial: [N, 1]

        if self.use_channel and self.channel_attn is not None:
            A_channel = self.channel_attn(x)  # [B, C]
            batch_indices = x.C[:, 0].long()
            A_channel_expanded = A_channel[batch_indices]  # [N, C]
        else:
            A_channel_expanded = torch.ones_like(x.F)
            batch_indices = x.C[:, 0].long()

        if self.use_multiscale and self.multiscale_attn is not None:
            A_multiscale = self.multiscale_attn(x)  # [N, 1]
        else:
            A_multiscale = torch.ones(x.F.shape[0], 1, device=x.F.device)

        if self.use_spatial:
            if self.use_channel or self.use_multiscale:
                pattn1_features = (A_spatial * A_channel_expanded) + \
                                  (A_multiscale * A_channel_expanded)
            else:
                pattn1_features = A_spatial * torch.ones_like(x.F)
        else:
            pattn1_features = A_channel_expanded * A_multiscale

        pattn1 = ME.SparseTensor(
            features=pattn1_features * x.F,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager
        )
        pattn1 = self.attn_transform(pattn1)

        if self.use_pixel and self.pixel_attn is not None:
            pattn2 = self.pixel_attn(x, pattn1)  # [N, C]
        else:
            pattn2 = torch.sigmoid(pattn1.F)

        result_features = x.F + pattn2 * x_gated.F

        result = ME.SparseTensor(
            features=result_features,
            coordinate_map_key=x.coordinate_map_key,
            coordinate_manager=x.coordinate_manager
        )

        output = self.conv_out(result)

        return output

