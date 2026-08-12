"""Hierarchical Feature Enhancement (HFE) for task-specific sparse features."""

import torch
import torch.nn as nn
import MinkowskiEngine as ME
from MinkowskiEngine import (
    MinkowskiConvolution,
    MinkowskiBatchNorm,
    MinkowskiReLU,
    MinkowskiGlobalPooling,
)

class GlobalContextBranch(nn.Module):
    """Enhance broad structural context for tree-level decoding."""

    def __init__(self, in_channels, out_channels, cfg=None, D=3):
        super(GlobalContextBranch, self).__init__()

        if cfg is None:
            cfg = {}
        self.dilation = cfg.get('dilation', 4)
        self.use_global_pool = cfg.get('use_global_pool', True)
        self.channel_reduction = cfg.get('channel_reduction', 4)

        self.dilated_conv = nn.Sequential(
            MinkowskiConvolution(in_channels, out_channels, kernel_size=3,
                                dilation=self.dilation, dimension=D, bias=False),
            MinkowskiBatchNorm(out_channels),
            MinkowskiReLU()
        )

        if self.use_global_pool and self.channel_reduction:
            self.global_pool = MinkowskiGlobalPooling()
            reduction = self.channel_reduction if self.channel_reduction else 4
            self.channel_gate = nn.Sequential(
                nn.Linear(out_channels, out_channels // reduction),
                nn.ReLU(inplace=True),
                nn.Linear(out_channels // reduction, out_channels),
                nn.Sigmoid()
            )
        else:
            self.global_pool = None
            self.channel_gate = None

        self.fusion = nn.Sequential(
            MinkowskiConvolution(out_channels, out_channels, kernel_size=1,
                                dimension=D, bias=False),
            MinkowskiBatchNorm(out_channels)
        )

    def forward(self, x):
        feat = self.dilated_conv(x)

        if self.global_pool is not None and self.channel_gate is not None:
            global_context = self.global_pool(feat).F  # [B, C]
            channel_weights = self.channel_gate(global_context)  # [B, C]

            batch_indices = feat.C[:, 0].long()
            weights_expanded = channel_weights[batch_indices]  # [N, C]

            enhanced_feat = feat.F * weights_expanded

            feat = ME.SparseTensor(
                features=enhanced_feat,
                coordinate_map_key=feat.coordinate_map_key,
                coordinate_manager=feat.coordinate_manager
            )

        return self.fusion(feat)

class LocalDetailBranch(nn.Module):
    """Preserve local contrast and boundaries for object instances."""

    def __init__(self, in_channels, out_channels, cfg=None, D=3):
        super(LocalDetailBranch, self).__init__()

        if cfg is None:
            cfg = {}
        self.dilation = cfg.get('dilation', 1)
        self.use_edge_enhance = cfg.get('use_edge_enhance', True)

        self.local_conv = nn.Sequential(
            MinkowskiConvolution(in_channels, out_channels, kernel_size=3,
                                dilation=self.dilation, dimension=D, bias=False),
            MinkowskiBatchNorm(out_channels),
            MinkowskiReLU()
        )

        if self.use_edge_enhance:
            self.edge_conv = nn.Sequential(
                MinkowskiConvolution(out_channels, out_channels, kernel_size=3,
                                    dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels)
            )
            self.fusion = nn.Sequential(
                MinkowskiConvolution(out_channels * 2, out_channels, kernel_size=1,
                                    dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels),
                MinkowskiReLU()
            )
        else:
            self.edge_conv = None
            self.fusion = nn.Sequential(
                MinkowskiConvolution(out_channels, out_channels, kernel_size=1,
                                    dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels),
                MinkowskiReLU()
            )

    def forward(self, x):
        local_feat = self.local_conv(x)

        if self.use_edge_enhance and self.edge_conv is not None:
            edge_feat = self.edge_conv(local_feat)
            edge_enhanced = ME.SparseTensor(
                features=torch.abs(local_feat.F - edge_feat.F),
                coordinate_map_key=local_feat.coordinate_map_key,
                coordinate_manager=local_feat.coordinate_manager
            )

            concat_feat = ME.SparseTensor(
                features=torch.cat([local_feat.F, edge_enhanced.F], dim=1),
                coordinate_map_key=local_feat.coordinate_map_key,
                coordinate_manager=local_feat.coordinate_manager
            )
            return self.fusion(concat_feat)
        else:
            return self.fusion(local_feat)

class SemanticBranch(nn.Module):
    """Fuse multiple receptive fields for semantic decoding."""

    def __init__(self, in_channels, out_channels, cfg=None, D=3):
        super(SemanticBranch, self).__init__()

        if cfg is None:
            cfg = {}
        self.dilations = cfg.get('dilations', [1, 2, 3])
        self.use_multiscale = cfg.get('use_multiscale', True)

        if self.use_multiscale and len(self.dilations) >= 3:
            self.medium_conv = nn.Sequential(
                MinkowskiConvolution(in_channels, out_channels, kernel_size=3,
                                    dilation=self.dilations[1], dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels),
                MinkowskiReLU()
            )

            self.small_conv = nn.Sequential(
                MinkowskiConvolution(in_channels, out_channels // 2, kernel_size=3,
                                    dilation=self.dilations[0], dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels // 2),
                MinkowskiReLU()
            )

            self.large_conv = nn.Sequential(
                MinkowskiConvolution(in_channels, out_channels // 2, kernel_size=3,
                                    dilation=self.dilations[2], dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels // 2),
                MinkowskiReLU()
            )

            self.fusion = nn.Sequential(
                MinkowskiConvolution(out_channels * 2, out_channels, kernel_size=1,
                                    dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels),
                MinkowskiReLU()
            )
            self._mode = 'multiscale'
        else:
            dilation = self.dilations[0] if len(self.dilations) == 1 else 2
            self.medium_conv = nn.Sequential(
                MinkowskiConvolution(in_channels, out_channels, kernel_size=3,
                                    dilation=dilation, dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels),
                MinkowskiReLU()
            )
            self.fusion = nn.Sequential(
                MinkowskiConvolution(out_channels, out_channels, kernel_size=1,
                                    dimension=D, bias=False),
                MinkowskiBatchNorm(out_channels),
                MinkowskiReLU()
            )
            self._mode = 'single'

    def forward(self, x):
        if self._mode == 'multiscale':
            medium_feat = self.medium_conv(x)

            small_feat = self.small_conv(x)

            large_feat = self.large_conv(x)

            multi_scale = ME.SparseTensor(
                features=torch.cat([medium_feat.F, small_feat.F, large_feat.F], dim=1),
                coordinate_map_key=medium_feat.coordinate_map_key,
                coordinate_manager=medium_feat.coordinate_manager
            )
            return self.fusion(multi_scale)
        else:
            feat = self.medium_conv(x)
            return self.fusion(feat)

class HFE(nn.Module):
    """Generate instance, semantic, and tree-specific feature tensors."""

    def __init__(self, in_channels, out_channels=None, cfg=None, D=3):
        super(HFE, self).__init__()

        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels
        self.out_channels = out_channels

        if cfg is None:
            cfg = {}

        self.reduction = cfg.get('reduction', 4)
        reduced_channels = max(in_channels // self.reduction, 32)

        global_cfg = cfg.get('global_branch', {})
        semantic_cfg = cfg.get('semantic_branch', {})
        local_cfg = cfg.get('local_branch', {})

        self.channel_compress = nn.Sequential(
            MinkowskiConvolution(in_channels, reduced_channels, kernel_size=1,
                                dimension=D, bias=False),
            MinkowskiBatchNorm(reduced_channels),
            MinkowskiReLU()
        )

        self.global_branch = GlobalContextBranch(reduced_channels, reduced_channels, cfg=global_cfg, D=D)
        self.semantic_branch = SemanticBranch(reduced_channels, reduced_channels, cfg=semantic_cfg, D=D)
        self.local_branch = LocalDetailBranch(reduced_channels, reduced_channels, cfg=local_cfg, D=D)

        self.expand_global = nn.Sequential(
            MinkowskiConvolution(reduced_channels, out_channels, kernel_size=1,
                                dimension=D, bias=False),
            MinkowskiBatchNorm(out_channels)
        )
        self.expand_semantic = nn.Sequential(
            MinkowskiConvolution(reduced_channels, out_channels, kernel_size=1,
                                dimension=D, bias=False),
            MinkowskiBatchNorm(out_channels)
        )
        self.expand_local = nn.Sequential(
            MinkowskiConvolution(reduced_channels, out_channels, kernel_size=1,
                                dimension=D, bias=False),
            MinkowskiBatchNorm(out_channels)
        )

    def forward(self, x):
        x_compressed = self.channel_compress(x)

        feat_tree = self.expand_global(self.global_branch(x_compressed))

        feat_semantic = self.expand_semantic(self.semantic_branch(x_compressed))

        feat_instance = self.expand_local(self.local_branch(x_compressed))

        return feat_instance, feat_semantic, feat_tree

