"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import copy
from collections import OrderedDict
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .dfine_decoder import MSDeformableAttention
from .utils import get_activation

__all__ = ["HybridEncoder", "SOEHybridEncoder"]


class ConvNormLayer_fuse(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size - 1) // 2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in, ch_out, kernel_size, stride, groups=g, padding=padding, bias=bias
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)
        self.ch_in, self.ch_out, self.kernel_size, self.stride, self.g, self.padding, self.bias = (
            ch_in,
            ch_out,
            kernel_size,
            stride,
            g,
            padding,
            bias,
        )

    def forward(self, x):
        if hasattr(self, "conv_bn_fused"):
            y = self.conv_bn_fused(x)
        else:
            y = self.norm(self.conv(x))
        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, "conv_bn_fused"):
            self.conv_bn_fused = nn.Conv2d(
                self.ch_in,
                self.ch_out,
                self.kernel_size,
                self.stride,
                groups=self.g,
                padding=self.padding,
                bias=True,
            )

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_bn_fused.weight.data = kernel
        self.conv_bn_fused.bias.data = bias
        self.__delattr__("conv")
        self.__delattr__("norm")

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor()

        return kernel3x3, bias3x3

    def _fuse_bn_tensor(self):
        kernel = self.conv.weight
        running_mean = self.norm.running_mean
        running_var = self.norm.running_var
        gamma = self.norm.weight
        beta = self.norm.bias
        eps = self.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, g=1, padding=None, bias=False, act=None):
        super().__init__()
        padding = (kernel_size - 1) // 2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in, ch_out, kernel_size, stride, groups=g, padding=padding, bias=bias
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DilatedConvNormLayer(nn.Module):
    def __init__(
        self,
        ch_in,
        ch_out,
        kernel_size,
        stride,
        dilation=1,
        g=1,
        padding=None,
        bias=False,
        act=None,
    ):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2 if padding is None else padding
        self.conv = nn.Conv2d(
            ch_in,
            ch_out,
            kernel_size,
            stride,
            padding=padding,
            dilation=dilation,
            groups=g,
            bias=bias,
        )
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class SCDown(nn.Module):
    def __init__(self, c1, c2, k, s):
        super().__init__()
        self.cv1 = ConvNormLayer_fuse(c1, c2, 1, 1)
        self.cv2 = ConvNormLayer_fuse(c2, c2, k, s, c2)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class VGGBlock(nn.Module):
    def __init__(self, ch_in, ch_out, act="relu"):
        super().__init__()
        self.ch_in = ch_in
        self.ch_out = ch_out
        self.conv1 = ConvNormLayer(ch_in, ch_out, 3, 1, padding=1, act=None)
        self.conv2 = ConvNormLayer(ch_in, ch_out, 1, 1, padding=0, act=None)
        self.act = nn.Identity() if act is None else act

    def forward(self, x):
        if hasattr(self, "conv"):
            y = self.conv(x)
        else:
            y = self.conv1(x) + self.conv2(x)

        return self.act(y)

    def convert_to_deploy(self):
        if not hasattr(self, "conv"):
            self.conv = nn.Conv2d(self.ch_in, self.ch_out, 3, 1, padding=1)

        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        self.__delattr__("conv1")
        self.__delattr__("conv2")

    def get_equivalent_kernel_bias(self):
        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)

        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1), bias3x3 + bias1x1

    def _pad_1x1_to_3x3_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch: ConvNormLayer):
        if branch is None:
            return 0, 0
        kernel = branch.conv.weight
        running_mean = branch.norm.running_mean
        running_var = branch.norm.running_var
        gamma = branch.norm.weight
        beta = branch.norm.bias
        eps = branch.norm.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std


class ELAN(nn.Module):
    # csp-elan
    def __init__(self, c1, c2, c3, c4, n=2, bias=False, act="silu", bottletype=VGGBlock):
        super().__init__()
        self.c = c3
        self.cv1 = ConvNormLayer_fuse(c1, c3, 1, 1, bias=bias, act=act)
        self.cv2 = nn.Sequential(
            bottletype(c3 // 2, c4, act=get_activation(act)),
            ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act),
        )
        self.cv3 = nn.Sequential(
            bottletype(c4, c4, act=get_activation(act)),
            ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act),
        )
        self.cv4 = ConvNormLayer_fuse(c3 + (2 * c4), c2, 1, 1, bias=bias, act=act)

    def forward(self, x):
        # y = [self.cv1(x)]
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class RepNCSPELAN4(nn.Module):
    # csp-elan
    def __init__(self, c1, c2, c3, c4, n=3, bias=False, act="silu"):
        super().__init__()
        self.c = c3 // 2
        self.cv1 = ConvNormLayer_fuse(c1, c3, 1, 1, bias=bias, act=act)
        self.cv2 = nn.Sequential(
            CSPLayer(c3 // 2, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock),
            ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act),
        )
        self.cv3 = nn.Sequential(
            CSPLayer(c4, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock),
            ConvNormLayer_fuse(c4, c4, 3, 1, bias=bias, act=act),
        )
        self.cv4 = ConvNormLayer_fuse(c3 + (2 * c4), c2, 1, 1, bias=bias, act=act)

    def forward_chunk(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class CSPLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_blocks=3,
        expansion=1.0,
        bias=False,
        act="silu",
        bottletype=VGGBlock,
    ):
        super(CSPLayer, self).__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvNormLayer_fuse(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.conv2 = ConvNormLayer_fuse(in_channels, hidden_channels, 1, 1, bias=bias, act=act)
        self.bottlenecks = nn.Sequential(
            *[
                bottletype(hidden_channels, hidden_channels, act=get_activation(act))
                for _ in range(num_blocks)
            ]
        )
        if hidden_channels != out_channels:
            self.conv3 = ConvNormLayer_fuse(hidden_channels, out_channels, 1, 1, bias=bias, act=act)
        else:
            self.conv3 = nn.Identity()

    def forward(self, x):
        x_1 = self.conv1(x)
        x_1 = self.bottlenecks(x_1)
        x_2 = self.conv2(x)
        return self.conv3(x_1 + x_2)


class EMAAttention(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        groups = min(groups, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.groups = max(groups, 1)
        self.group_channels = channels // self.groups

        self.conv1x1 = nn.Conv2d(self.group_channels, self.group_channels, 1, 1, 0, bias=True)
        self.conv3x3 = nn.Conv2d(self.group_channels, self.group_channels, 3, 1, 1, bias=True)
        self.norm = nn.GroupNorm(1, self.group_channels)
        self.softmax = nn.Softmax(dim=-1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_group = x.reshape(b * self.groups, self.group_channels, h, w)

        x_h = x_group.mean(dim=3, keepdim=True)
        x_w = x_group.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        x1 = self.norm(x_group * self.gate(x_h) * self.gate(x_w))
        x2 = self.conv3x3(x_group)

        x11 = self.softmax(F.adaptive_avg_pool2d(x1, (1, 1)).reshape(b * self.groups, 1, -1))
        x12 = x2.reshape(b * self.groups, self.group_channels, -1)
        x21 = self.softmax(F.adaptive_avg_pool2d(x2, (1, 1)).reshape(b * self.groups, 1, -1))
        x22 = x1.reshape(b * self.groups, self.group_channels, -1)
        weights = (torch.bmm(x11, x12) + torch.bmm(x21, x22)).reshape(b * self.groups, 1, h, w)

        out = x_group * self.gate(weights)
        return out.reshape(b, c, h, w)


class FasterEMABlock(nn.Module):
    def __init__(self, c1, c2, act="silu"):
        super().__init__()
        self.short = ConvNormLayer_fuse(c1, c2, 1, 1, act=None)
        self.stem = ConvNormLayer_fuse(c1, c2, 1, 1, act=act)
        self.dw = ConvNormLayer_fuse(c2, c2, 3, 1, g=c2, act=act)
        self.pw = ConvNormLayer_fuse(c2, c2, 1, 1, act=act)
        self.ema = EMAAttention(c2, groups=8)
        self.out_act = get_activation(act)

    def forward(self, x):
        identity = self.short(x)
        y = self.stem(x)
        y = self.dw(y)
        y = self.pw(y)
        y = self.ema(y)
        return self.out_act(y + identity)


class DynamicMultiChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, 1, 0, bias=True),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, 1, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c_attn = self.channel_gate(x)
        s_attn = self.spatial_gate(x)
        return x * c_attn * s_attn


class SmallObjectAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, 1, 0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, 7, 1, 3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_gate(x)
        spatial_map = torch.cat(
            [x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)], dim=1
        )
        return x * self.spatial_gate(spatial_map)


class SmallObjectMultiScaleBlock(nn.Module):
    def __init__(self, channels: int, act: str = "silu"):
        super().__init__()
        branch_channels = channels // 4
        split_channels = [
            branch_channels,
            branch_channels,
            branch_channels,
            channels - 3 * branch_channels,
        ]
        self.branch_1x1 = ConvNormLayer_fuse(channels, split_channels[0], 1, 1, act=act)
        self.branch_3x3 = ConvNormLayer_fuse(channels, split_channels[1], 3, 1, act=act)
        self.branch_5x5 = ConvNormLayer_fuse(channels, split_channels[2], 5, 1, act=act)
        # A dilated 3x3 branch approximates a larger 7x7 receptive field with lower cost.
        self.branch_7x7 = DilatedConvNormLayer(
            channels, split_channels[3], 3, 1, dilation=3, act=act
        )
        self.fuse = ConvNormLayer_fuse(channels, channels, 1, 1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi_scale = torch.cat(
            [
                self.branch_1x1(x),
                self.branch_3x3(x),
                self.branch_5x5(x),
                self.branch_7x7(x),
            ],
            dim=1,
        )
        return self.fuse(multi_scale)


class CrossScaleFusionBlock(nn.Module):
    def __init__(self, channels: int, act: str = "silu"):
        super().__init__()
        self.current_proj = ConvNormLayer_fuse(channels, channels, 1, 1, act=act)
        self.high_proj = ConvNormLayer_fuse(channels, channels, 1, 1, act=act)
        self.low_proj = ConvNormLayer_fuse(channels, channels, 1, 1, act=act)
        self.fuse = ConvNormLayer_fuse(channels * 3, channels, 1, 1, act=act)

    def forward(
        self,
        current: torch.Tensor,
        high_res: torch.Tensor = None,
        low_res: torch.Tensor = None,
    ) -> torch.Tensor:
        target_hw = current.shape[-2:]
        current_feat = self.current_proj(current)

        if high_res is None:
            high_feat = torch.zeros_like(current_feat)
        else:
            if high_res.shape[-2:] != target_hw:
                high_res = F.adaptive_avg_pool2d(high_res, target_hw)
            high_feat = self.high_proj(high_res)

        if low_res is None:
            low_feat = torch.zeros_like(current_feat)
        else:
            if low_res.shape[-2:] != target_hw:
                low_res = F.interpolate(low_res, size=target_hw, mode="nearest")
            low_feat = self.low_proj(low_res)

        return self.fuse(torch.cat([current_feat, high_feat, low_feat], dim=1))


class SmallObjectEnhancer(nn.Module):
    def __init__(
        self,
        num_levels: int,
        channels: int,
        enhance_indices=None,
        use_multiscale=True,
        use_cross_scale_fusion=False,
        use_attention=False,
        attention_reduction=8,
        residual_scale=0.5,
        act="silu",
    ):
        super().__init__()
        if enhance_indices is None:
            enhance_indices = [0, 1]
        self.enhance_indices = set(enhance_indices)
        self.use_multiscale = use_multiscale
        self.use_cross_scale_fusion = use_cross_scale_fusion
        self.use_attention = use_attention
        self.residual_scale = residual_scale

        self.multiscale_blocks = nn.ModuleList(
            [
                SmallObjectMultiScaleBlock(channels, act=act)
                if idx in self.enhance_indices and use_multiscale
                else nn.Identity()
                for idx in range(num_levels)
            ]
        )
        self.cross_scale_blocks = nn.ModuleList(
            [
                CrossScaleFusionBlock(channels, act=act)
                if idx in self.enhance_indices and use_cross_scale_fusion
                else nn.Identity()
                for idx in range(num_levels)
            ]
        )
        self.attention_blocks = nn.ModuleList(
            [
                SmallObjectAttention(channels, reduction=attention_reduction)
                if idx in self.enhance_indices and use_attention
                else nn.Identity()
                for idx in range(num_levels)
            ]
        )

        mix_inputs = 1 + int(use_multiscale) + int(use_cross_scale_fusion)
        self.mix_blocks = nn.ModuleList(
            [
                ConvNormLayer_fuse(channels * mix_inputs, channels, 1, 1, act=act)
                if idx in self.enhance_indices
                else nn.Identity()
                for idx in range(num_levels)
            ]
        )

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        prepared_feats = [
            self.multiscale_blocks[idx](feat) if idx in self.enhance_indices else feat
            for idx, feat in enumerate(feats)
        ]

        outputs = []
        for idx, feat in enumerate(feats):
            if idx not in self.enhance_indices:
                outputs.append(feat)
                continue

            fused_parts = [feat]
            if self.use_multiscale:
                fused_parts.append(prepared_feats[idx])
            if self.use_cross_scale_fusion:
                high_res = prepared_feats[idx - 1] if idx > 0 else None
                low_res = prepared_feats[idx + 1] if idx + 1 < len(prepared_feats) else None
                fused_parts.append(
                    self.cross_scale_blocks[idx](prepared_feats[idx], high_res, low_res)
                )

            mixed = self.mix_blocks[idx](torch.cat(fused_parts, dim=1))
            mixed = self.attention_blocks[idx](mixed)
            outputs.append(feat + self.residual_scale * mixed)

        return outputs


# transformer
class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="relu",
        normalize_before=False,
    ):
        super().__init__()
        self.normalize_before = normalize_before

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        residual = src
        if self.normalize_before:
            src = self.norm1(src)
        q = k = self.with_pos_embed(src, pos_embed)
        src, _ = self.self_attn(q, k, value=src, attn_mask=src_mask)

        src = residual + self.dropout1(src)
        if not self.normalize_before:
            src = self.norm1(src)

        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        if not self.normalize_before:
            src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, src, src_mask=None, pos_embed=None) -> torch.Tensor:
        output = src
        for layer in self.layers:
            output = layer(output, src_mask=src_mask, pos_embed=pos_embed)

        if self.norm is not None:
            output = self.norm(output)

        return output


class DeformableTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        n_levels=1,
        n_points=4,
        dim_feedforward=1024,
        dropout=0.0,
        activation="gelu",
    ):
        super().__init__()
        self.nhead = nhead
        self.self_attn = MSDeformableAttention(
            embed_dim=d_model,
            num_heads=nhead,
            num_levels=n_levels,
            num_points=n_points,
            method="default",
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def _value_op(self, src: torch.Tensor, spatial_shapes: List[List[int]]):
        bs, _, c = src.shape
        value = src.reshape(bs, -1, self.nhead, c // self.nhead)
        split_shape = [h * w for h, w in spatial_shapes]
        return value.permute(0, 2, 3, 1).split(split_shape, dim=-1)

    def forward(self, src, spatial_shapes, reference_points, pos_embed=None):
        value = self._value_op(src, spatial_shapes)
        src2 = self.self_attn(
            self.with_pos_embed(src, pos_embed),
            reference_points,
            value,
            spatial_shapes,
        )
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout3(src2))
        return src


class DeformableTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        dtype = valid_ratios.dtype
        reference_points_list = []
        for lvl, (h, w) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, h - 0.5, h, dtype=dtype, device=device),
                torch.linspace(0.5, w - 0.5, w, dtype=dtype, device=device),
                indexing="ij",
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * h)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * w)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(self, src, spatial_shapes, valid_ratios, pos_embed=None):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)
        for layer in self.layers:
            output = layer(output, spatial_shapes, reference_points, pos_embed)
        return output


@register()
class HybridEncoder(nn.Module):
    __share__ = [
        "eval_spatial_size",
    ]

    def __init__(
        self,
        in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[2],
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        feature_block="repncspelan",
        encoder_type="aifi",
        encoder_num_points=4,
        fusion_attention="none",
        attention_reduction=8,
        eval_spatial_size=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.feature_block = feature_block.lower()
        self.encoder_type = encoder_type.lower()
        self.fusion_attention = fusion_attention.lower()
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # channel projection
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(
                OrderedDict(
                    [
                        ("conv", nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                        ("norm", nn.BatchNorm2d(hidden_dim)),
                    ]
                )
            )

            self.input_proj.append(proj)

        # encoder transformer
        if self.encoder_type == "deformable":
            encoder_layer = DeformableTransformerEncoderLayer(
                hidden_dim,
                nhead=nhead,
                n_levels=1,
                n_points=encoder_num_points,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=enc_act,
            )
            self.encoder = nn.ModuleList(
                [
                    DeformableTransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
                    for _ in range(len(use_encoder_idx))
                ]
            )
        else:
            encoder_layer = TransformerEncoderLayer(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=enc_act,
            )
            self.encoder = nn.ModuleList(
                [
                    TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
                    for _ in range(len(use_encoder_idx))
                ]
            )

        if self.feature_block == "faster_ema":
            fpn_block_ctor = lambda: FasterEMABlock(hidden_dim * 2, hidden_dim, act=act)
            pan_block_ctor = lambda: FasterEMABlock(hidden_dim * 2, hidden_dim, act=act)
        else:
            fpn_block_ctor = lambda: RepNCSPELAN4(
                hidden_dim * 2,
                hidden_dim,
                hidden_dim * 2,
                round(expansion * hidden_dim // 2),
                round(3 * depth_mult),
            )
            pan_block_ctor = lambda: RepNCSPELAN4(
                hidden_dim * 2,
                hidden_dim,
                hidden_dim * 2,
                round(expansion * hidden_dim // 2),
                round(3 * depth_mult),
            )

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            self.fpn_blocks.append(fpn_block_ctor())

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(
                    SCDown(hidden_dim, hidden_dim, 3, 2),
                )
            )
            self.pan_blocks.append(pan_block_ctor())

        if self.fusion_attention == "dynamic_mca":
            self.fpn_attn = nn.ModuleList(
                [DynamicMultiChannelAttention(hidden_dim, attention_reduction) for _ in range(len(in_channels) - 1)]
            )
            self.pan_attn = nn.ModuleList(
                [DynamicMultiChannelAttention(hidden_dim, attention_reduction) for _ in range(len(in_channels) - 1)]
            )
        else:
            self.fpn_attn = nn.ModuleList([nn.Identity() for _ in range(len(in_channels) - 1)])
            self.pan_attn = nn.ModuleList([nn.Identity() for _ in range(len(in_channels) - 1)])

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride,
                    self.eval_spatial_size[0] // stride,
                    self.hidden_dim,
                    self.pe_temperature,
                )
                setattr(self, f"pos_embed{idx}", pos_embed)
                # self.register_buffer(f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
        """ """
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        assert (
            embed_dim % 4 == 0
        ), "Embed dimension must be divisible by 4 for 2D sin-cos position embedding"
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature**omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # encoder
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                # flatten [B, C, H, W] to [B, HxW, C]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None).to(src_flatten.device)

                if self.encoder_type == "deformable":
                    spatial_shapes = [[h, w]]
                    valid_ratios = torch.ones(
                        src_flatten.shape[0],
                        1,
                        2,
                        dtype=src_flatten.dtype,
                        device=src_flatten.device,
                    )
                    memory: torch.Tensor = self.encoder[i](
                        src_flatten,
                        spatial_shapes=spatial_shapes,
                        valid_ratios=valid_ratios,
                        pos_embed=pos_embed,
                    )
                else:
                    memory: torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                )

        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2.0, mode="nearest")
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat([upsample_feat, feat_low], dim=1)
            )
            inner_out = self.fpn_attn[len(self.in_channels) - 1 - idx](inner_out)
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            out = self.pan_attn[idx](out)
            outs.append(out)

        return outs


@register()
class SOEHybridEncoder(HybridEncoder):
    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[2],
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        feature_block="repncspelan",
        encoder_type="aifi",
        encoder_num_points=4,
        fusion_attention="none",
        attention_reduction=8,
        eval_spatial_size=None,
        soe_enable=True,
        soe_enhance_indices=[0, 1],
        soe_use_multiscale=True,
        soe_use_cross_scale_fusion=False,
        soe_use_attention=False,
        soe_attention_reduction=8,
        soe_residual_scale=0.5,
    ):
        super().__init__(
            in_channels=in_channels,
            feat_strides=feat_strides,
            hidden_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            enc_act=enc_act,
            use_encoder_idx=use_encoder_idx,
            num_encoder_layers=num_encoder_layers,
            pe_temperature=pe_temperature,
            expansion=expansion,
            depth_mult=depth_mult,
            act=act,
            feature_block=feature_block,
            encoder_type=encoder_type,
            encoder_num_points=encoder_num_points,
            fusion_attention=fusion_attention,
            attention_reduction=attention_reduction,
            eval_spatial_size=eval_spatial_size,
        )
        self.soe_enable = soe_enable
        self.small_object_enhancer = (
            SmallObjectEnhancer(
                num_levels=len(in_channels),
                channels=hidden_dim,
                enhance_indices=soe_enhance_indices,
                use_multiscale=soe_use_multiscale,
                use_cross_scale_fusion=soe_use_cross_scale_fusion,
                use_attention=soe_use_attention,
                attention_reduction=soe_attention_reduction,
                residual_scale=soe_residual_scale,
                act=act,
            )
            if soe_enable
            else nn.Identity()
        )

    def forward(self, feats):
        outs = super().forward(feats)
        if not self.soe_enable:
            return outs
        return self.small_object_enhancer(outs)
