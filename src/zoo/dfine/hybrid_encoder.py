"""
D-FINE: Redefine Regression Task of DETRs as Fine-grained Distribution Refinement
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .utils import get_activation

__all__ = ["CAF", "HybridEncoder", "HFHybridEncoder"]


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


class CAF(nn.Module):
    def __init__(
        self,
        channels,
        act="silu",
        use_offset=False,
        sampling_mode="nearest",
        offset_scale=0.25,
        attention_reduction=4,
        debug_shapes=False,
    ):
        super().__init__()
        assert sampling_mode in ("nearest", "grid", "discrete"), ""
        self.channels = channels
        self.use_offset = use_offset
        self.sampling_mode = sampling_mode
        self.offset_scale = offset_scale
        self.debug_shapes = debug_shapes
        self._debug_printed = False

        attn_hidden = max(8, channels // max(1, attention_reduction))
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, attn_hidden, 1),
            get_activation(act),
            nn.Conv2d(attn_hidden, channels * 2, 1),
            nn.Sigmoid(),
        )

        self.offset_predictor = None
        if self.use_offset:
            self.offset_predictor = nn.Conv2d(channels * 2, 2, kernel_size=3, padding=1)
            nn.init.zeros_(self.offset_predictor.weight)
            nn.init.zeros_(self.offset_predictor.bias)

    @staticmethod
    def _build_base_grid(target_h, target_w, device, dtype):
        ys = (torch.arange(target_h, device=device, dtype=dtype) + 0.5) / target_h * 2 - 1
        xs = (torch.arange(target_w, device=device, dtype=dtype) + 0.5) / target_w * 2 - 1
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((grid_x, grid_y), dim=-1)

    @staticmethod
    def _discrete_sample(feat_high, grid):
        batch_size, channels, src_h, src_w = feat_high.shape
        target_h, target_w = grid.shape[1:3]

        x = ((grid[..., 0] + 1) * src_w - 1) / 2
        y = ((grid[..., 1] + 1) * src_h - 1) / 2
        x = x.round().clamp_(0, src_w - 1).long()
        y = y.round().clamp_(0, src_h - 1).long()
        linear_idx = (y * src_w + x).reshape(batch_size, 1, -1).expand(-1, channels, -1)
        feat_flat = feat_high.reshape(batch_size, channels, -1)
        return torch.gather(feat_flat, dim=2, index=linear_idx).reshape(
            batch_size, channels, target_h, target_w
        )

    def _upsample_with_offset(self, feat_high, feat_low):
        target_size = feat_low.shape[-2:]
        high_nearest = F.interpolate(feat_high, size=target_size, mode="nearest")

        if not self.use_offset or self.sampling_mode == "nearest":
            return high_nearest

        offset_input = torch.concat([high_nearest, feat_low], dim=1)
        offset = torch.tanh(self.offset_predictor(offset_input)) * self.offset_scale
        base_grid = self._build_base_grid(
            target_size[0], target_size[1], feat_high.device, feat_high.dtype
        )
        base_grid = base_grid.unsqueeze(0).expand(feat_high.shape[0], -1, -1, -1)
        grid = (base_grid + offset.permute(0, 2, 3, 1)).clamp_(-1, 1)

        if self.sampling_mode == "grid":
            return F.grid_sample(
                feat_high,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
        if self.sampling_mode == "discrete":
            return self._discrete_sample(feat_high, grid)

        raise ValueError(f"Unsupported CAF sampling mode: {self.sampling_mode}")

    def forward(self, feat_high, feat_low):
        upsampled_high = self._upsample_with_offset(feat_high, feat_low)
        fused = torch.concat([upsampled_high, feat_low], dim=1)
        weights = self.channel_attention(fused)
        w_high, w_low = torch.chunk(weights, 2, dim=1)

        if self.debug_shapes and not self._debug_printed:
            print(
                "CAF fusion:",
                {
                    "feat_high": tuple(feat_high.shape),
                    "upsampled_high": tuple(upsampled_high.shape),
                    "feat_low": tuple(feat_low.shape),
                    "sampling_mode": self.sampling_mode,
                    "use_offset": self.use_offset,
                },
            )
            self._debug_printed = True

        return torch.concat([w_high * upsampled_high, w_low * feat_low], dim=1)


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
        eval_spatial_size=None,
        caf_enable_levels=None,
        caf_full_levels=None,
        caf_sampling_mode="nearest",
        caf_offset_scale=0.25,
        caf_attention_reduction=4,
        caf_debug_shapes=False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides
        self.caf_enable_levels = (
            set() if caf_enable_levels is None else {int(level) for level in caf_enable_levels}
        )
        self.caf_full_levels = (
            set() if caf_full_levels is None else {int(level) for level in caf_full_levels}
        )
        assert self.caf_full_levels.issubset(self.caf_enable_levels), ""
        assert all(0 <= level < len(in_channels) - 1 for level in self.caf_enable_levels), ""
        self.caf_sampling_mode = caf_sampling_mode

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

        # top-down fpn
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            self.fpn_blocks.append(
                RepNCSPELAN4(
                    hidden_dim * 2,
                    hidden_dim,
                    hidden_dim * 2,
                    round(expansion * hidden_dim // 2),
                    round(3 * depth_mult),
                )
                # CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )
        self.caf_blocks = nn.ModuleDict(
            {
                str(level): CAF(
                    hidden_dim,
                    act=act,
                    use_offset=level in self.caf_full_levels,
                    sampling_mode=caf_sampling_mode,
                    offset_scale=caf_offset_scale,
                    attention_reduction=caf_attention_reduction,
                    debug_shapes=caf_debug_shapes,
                )
                for level in sorted(self.caf_enable_levels)
            }
        )

        # bottom-up pan
        self.downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            self.downsample_convs.append(
                nn.Sequential(
                    SCDown(hidden_dim, hidden_dim, 3, 2),
                )
            )
            self.pan_blocks.append(
                RepNCSPELAN4(
                    hidden_dim * 2,
                    hidden_dim,
                    hidden_dim * 2,
                    round(expansion * hidden_dim // 2),
                    round(3 * depth_mult),
                )
                # CSPLayer(hidden_dim * 2, hidden_dim, round(3 * depth_mult), act=act, expansion=expansion, bottletype=VGGBlock)
            )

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
        proj_feats = self._encode_projected_features(proj_feats)
        outs = self._build_pyramid_features(proj_feats)
        return outs

    def _encode_projected_features(self, proj_feats):
        assert len(proj_feats) == len(self.in_channels)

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

                memory: torch.Tensor = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                )
        return proj_feats

    def _build_pyramid_features(self, proj_feats):
        assert len(proj_feats) == len(self.in_channels)
        # broadcasting and fusion
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            stage_idx = len(self.in_channels) - 1 - idx
            stage_low_level = idx - 1
            feat_heigh = self.lateral_convs[stage_idx](feat_heigh)
            inner_outs[0] = feat_heigh
            fused_feat = self._fuse_top_down_features(feat_heigh, feat_low, stage_low_level)
            inner_out = self.fpn_blocks[stage_idx](fused_feat)
            inner_outs.insert(0, inner_out)

        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            outs.append(out)
        return outs

    def _fuse_top_down_features(self, feat_high, feat_low, stage_low_level):
        if stage_low_level in self.caf_enable_levels:
            return self.caf_blocks[str(stage_low_level)](feat_high, feat_low)
        upsample_feat = F.interpolate(feat_high, size=feat_low.shape[-2:], mode="nearest")
        return torch.concat([upsample_feat, feat_low], dim=1)


@register()
class HFHybridEncoder(HybridEncoder):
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
        eval_spatial_size=None,
        hf_enable=True,
        hf_from_idx=[0],
        hf_to_idx=None,
        hf_compress_ratio=0.25,
        hf_fuse="add",
        hf_use_gate=True,
        hf_debug_shapes=False,
        out_indices=None,
        caf_enable_levels=None,
        caf_full_levels=None,
        caf_sampling_mode="nearest",
        caf_offset_scale=0.25,
        caf_attention_reduction=4,
        caf_debug_shapes=False,
    ):
        self.full_in_channels = list(in_channels)
        self.full_feat_strides = list(feat_strides)
        self.out_indices = (
            list(range(len(in_channels))) if out_indices is None else [int(idx) for idx in out_indices]
        )
        assert len(self.full_in_channels) == len(self.full_feat_strides), ""
        assert len(self.out_indices) > 0, ""
        assert all(0 <= idx < len(self.full_in_channels) for idx in self.out_indices), ""

        main_in_channels = [self.full_in_channels[idx] for idx in self.out_indices]
        main_feat_strides = [self.full_feat_strides[idx] for idx in self.out_indices]
        super().__init__(
            in_channels=main_in_channels,
            feat_strides=main_feat_strides,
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
            eval_spatial_size=eval_spatial_size,
            caf_enable_levels=caf_enable_levels,
            caf_full_levels=caf_full_levels,
            caf_sampling_mode=caf_sampling_mode,
            caf_offset_scale=caf_offset_scale,
            caf_attention_reduction=caf_attention_reduction,
            caf_debug_shapes=caf_debug_shapes,
        )

        self.hf_enable = hf_enable
        self.hf_from_idx = [] if hf_from_idx is None else [int(idx) for idx in hf_from_idx]
        assert all(0 <= idx < len(self.full_in_channels) for idx in self.hf_from_idx), ""

        if hf_to_idx is None:
            hf_to_idx = use_encoder_idx[0] if len(use_encoder_idx) > 0 else len(self.in_channels) - 1
        self.hf_to_idx = int(hf_to_idx)
        assert 0 <= self.hf_to_idx < len(self.in_channels), ""

        assert hf_fuse in ("add", "concat"), ""
        self.hf_fuse = hf_fuse
        self.hf_use_gate = hf_use_gate
        self.hf_debug_shapes = hf_debug_shapes
        self._hf_debug_printed = False
        self.hf_dim = max(1, int(round(hidden_dim * hf_compress_ratio)))

        self.hf_compress = nn.ModuleList()
        self.hf_expand = nn.ModuleList()
        self.hf_gates = nn.ModuleList() if hf_use_gate else None
        gate_hidden_dim = max(8, hidden_dim // 4)
        for idx in self.hf_from_idx:
            self.hf_compress.append(
                ConvNormLayer_fuse(self.full_in_channels[idx], self.hf_dim, 1, 1, act=act)
            )
            self.hf_expand.append(ConvNormLayer_fuse(self.hf_dim, hidden_dim, 1, 1, act=act))
            if self.hf_gates is not None:
                self.hf_gates.append(
                    nn.Sequential(
                        nn.AdaptiveAvgPool2d(1),
                        nn.Conv2d(hidden_dim, gate_hidden_dim, 1),
                        get_activation(act),
                        nn.Conv2d(gate_hidden_dim, hidden_dim, 1),
                        nn.Sigmoid(),
                    )
                )

        self.hf_fuse_proj = None
        if self.hf_enable and self.hf_fuse == "concat":
            self.hf_fuse_proj = ConvNormLayer_fuse(hidden_dim * 2, hidden_dim, 1, 1, act=act)

    def _resize_hf_feature(self, feat, target_size):
        if feat.shape[-2:] == target_size:
            return feat
        if feat.shape[-2] >= target_size[0] and feat.shape[-1] >= target_size[1]:
            return F.adaptive_avg_pool2d(feat, target_size)
        return F.interpolate(feat, size=target_size, mode="nearest")

    def _inject_hf_cues(self, feats, proj_feats):
        if not self.hf_enable or len(self.hf_from_idx) == 0:
            return proj_feats

        target_feat = proj_feats[self.hf_to_idx]
        target_size = target_feat.shape[-2:]
        injected_feats = []
        debug_shapes = []

        for branch_idx, raw_idx in enumerate(self.hf_from_idx):
            hf_feat = self.hf_compress[branch_idx](feats[raw_idx])
            hf_feat = self._resize_hf_feature(hf_feat, target_size)
            hf_feat = self.hf_expand[branch_idx](hf_feat)
            if self.hf_gates is not None:
                hf_feat = hf_feat * self.hf_gates[branch_idx](hf_feat)
            injected_feats.append(hf_feat)

            if self.hf_debug_shapes and not self._hf_debug_printed:
                debug_shapes.append(
                    (
                        f"hf_from_idx={raw_idx}",
                        tuple(feats[raw_idx].shape),
                        tuple(hf_feat.shape),
                        tuple(target_feat.shape),
                    )
                )

        if len(injected_feats) == 0:
            return proj_feats

        fused_hf = injected_feats[0]
        for feat in injected_feats[1:]:
            fused_hf = fused_hf + feat

        if self.hf_fuse == "add":
            proj_feats[self.hf_to_idx] = target_feat + fused_hf
        else:
            proj_feats[self.hf_to_idx] = self.hf_fuse_proj(torch.concat([target_feat, fused_hf], dim=1))

        if debug_shapes and not self._hf_debug_printed:
            print("HFHybridEncoder cue injection:", debug_shapes)
            self._hf_debug_printed = True

        return proj_feats

    def forward(self, feats):
        assert len(feats) == len(
            self.full_in_channels
        ), f"Expected {len(self.full_in_channels)} features, got {len(feats)}"

        main_feats = [feats[idx] for idx in self.out_indices]
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(main_feats)]
        proj_feats = self._inject_hf_cues(feats, proj_feats)
        proj_feats = self._encode_projected_features(proj_feats)
        outs = self._build_pyramid_features(proj_feats)
        return outs
