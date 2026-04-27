"""DRAEM-MobileNet student v2.

Scaled-up U-Net style student built on a MobileNetV3-Large backbone. The
previous v1 design ran both output heads on the 8x8 (stride 32) feature map
and bilinearly upsampled 32x — catastrophic for pixel-level defects like
screw scratches. This v2:

  * Taps the backbone at strides 2 / 4 / 8 / 16 / 32.
  * Feeds the bottleneck through an ASPP block (multi-rate atrous conv)
    so the student captures the same large-receptive-field context the
    teacher U-Net has.
  * Runs a wide depthwise-separable U-Net decoder (wider channels, 2
    refine conv per stage, CBAM attention in the top 3 stages).
  * Produces both the 3-ch reconstruction and the 2-ch segmentation at
    full 256x256 via an FPN-style segmentation head (every decoder stage
    contributes, not only the finest one).
  * Exposes multi-scale features during ``return_feats=True`` for
    multi-scale feature-distillation from the teacher's segmentation
    encoder (b3/b4/b5/b6 -> decoder p2/p3/p4/bottleneck).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvmodels


# --------------------------------------------------------------------------- #
# Basic building blocks                                                        #
# --------------------------------------------------------------------------- #

class ConvBNAct(nn.Module):
    """Conv -> BN -> Hardswish (MobileNetV3 default activation)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1,
                 p: int = None, g: int = 1, d: int = 1, act: bool = True):
        super().__init__()
        if p is None:
            p = d * (k // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=False, dilation=d)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.Hardswish(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWSepConv(nn.Module):
    """Depthwise-separable conv (3x3 depthwise + 1x1 pointwise), MobileNet style."""

    def __init__(self, in_ch: int, out_ch: int, d: int = 1):
        super().__init__()
        self.dw = ConvBNAct(in_ch, in_ch, k=3, g=in_ch, d=d)
        self.pw = ConvBNAct(in_ch, out_ch, k=1)

    def forward(self, x):
        return self.pw(self.dw(x))


class InvertedResidual(nn.Module):
    """MobileNetV2-style inverted residual bottleneck with an optional SE block."""

    def __init__(self, ch: int, expansion: float = 3.0, use_se: bool = True):
        super().__init__()
        hidden = max(8, int(ch * expansion))
        layers = [
            ConvBNAct(ch, hidden, k=1),
            ConvBNAct(hidden, hidden, k=3, g=hidden),
        ]
        if use_se:
            layers.append(SEBlock(hidden))
        layers.append(ConvBNAct(hidden, ch, k=1, act=False))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.body(x)


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        hidden = max(8, ch // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(ch, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1),
        )

    def forward(self, x):
        s = torch.sigmoid(self.fc(self.pool(x)))
        return x * s


class CBAM(nn.Module):
    """Channel + spatial attention."""

    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        hidden = max(ch // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        ch_att = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        x = x * ch_att
        avg_s = x.mean(dim=1, keepdim=True)
        mx_s, _ = x.max(dim=1, keepdim=True)
        sp_att = torch.sigmoid(self.spatial(torch.cat([avg_s, mx_s], dim=1)))
        return x * sp_att


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling. Expands the bottleneck's receptive field
    so the student sees similar global context to the teacher's deep U-Net.
    """

    def __init__(self, in_ch: int, out_ch: int, rates: Tuple[int, ...] = (1, 3, 6, 9)):
        super().__init__()
        self.branches = nn.ModuleList()
        for r in rates:
            if r == 1:
                self.branches.append(ConvBNAct(in_ch, out_ch, k=1))
            else:
                self.branches.append(nn.Sequential(
                    ConvBNAct(in_ch, out_ch, k=1),
                    ConvBNAct(out_ch, out_ch, k=3, g=out_ch, d=r),
                    ConvBNAct(out_ch, out_ch, k=1),
                ))
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNAct(in_ch, out_ch, k=1),
        )
        self.project = nn.Sequential(
            ConvBNAct(out_ch * (len(rates) + 1), out_ch, k=1),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        feats.append(F.interpolate(self.global_pool(x), size=x.shape[2:],
                                   mode="bilinear", align_corners=False))
        return self.project(torch.cat(feats, dim=1))


class DecoderBlock(nn.Module):
    """Upsample + fuse-skip + 2 depthwise-separable refines (+ optional CBAM)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 use_attention: bool = False):
        super().__init__()
        self.lateral = ConvBNAct(skip_ch, out_ch, k=1)
        self.fuse = nn.Sequential(
            ConvBNAct(in_ch + out_ch, out_ch, k=1),
            DWSepConv(out_ch, out_ch),
            DWSepConv(out_ch, out_ch),
        )
        self.attn = CBAM(out_ch) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        s = self.lateral(skip)
        x = torch.cat([x, s], dim=1)
        x = self.fuse(x)
        return self.attn(x)


# --------------------------------------------------------------------------- #
# Backbone multi-scale tap                                                     #
# --------------------------------------------------------------------------- #

class MobileNetV3MultiScale(nn.Module):
    """Runs MobileNetV3-Large features and returns taps at stride 2/4/8/16/32.

    Torchvision MobileNetV3-Large feature indices / channels per stride:
       - features[0]    : stride 2   (16 ch)   <- c1
       - features[1..3] : stride 4   (24 ch)   <- c2 at idx 3
       - features[4..6] : stride 8   (40 ch)   <- c3 at idx 6
       - features[7..12]: stride 16  (112 ch)  <- c4 at idx 12
       - features[13..16]: stride 32 (960 ch)  <- c5 at idx 16
    """

    TAP_INDICES = (0, 3, 6, 12, 16)
    TAP_CHANNELS = (16, 24, 40, 112, 960)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tvmodels.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        mob = tvmodels.mobilenet_v3_large(weights=weights)
        self.features = mob.features

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.TAP_INDICES:
                outs.append(x)
        return outs


# --------------------------------------------------------------------------- #
# Decoder                                                                      #
# --------------------------------------------------------------------------- #

class MobileUNetDecoder(nn.Module):
    """Wide U-Net decoder with ASPP bottleneck. Returns features at strides
    32 / 16 / 8 / 4 / 2.
    """

    DEC_CHANNELS = (320, 256, 192, 128, 96)   # (d5=stride32 ... d1=stride2)

    def __init__(self, enc_channels: Tuple[int, ...] = MobileNetV3MultiScale.TAP_CHANNELS):
        super().__init__()
        c1, c2, c3, c4, c5 = enc_channels
        d5, d4, d3, d2, d1 = self.DEC_CHANNELS

        # ASPP bottleneck at stride 32.
        self.bottleneck = ASPP(c5, d5, rates=(1, 3, 6, 9))
        self.bottleneck_refine = nn.Sequential(
            InvertedResidual(d5, expansion=3.0, use_se=True),
            InvertedResidual(d5, expansion=3.0, use_se=True),
        )

        self.up4 = DecoderBlock(in_ch=d5, skip_ch=c4, out_ch=d4, use_attention=True)
        self.up3 = DecoderBlock(in_ch=d4, skip_ch=c3, out_ch=d3, use_attention=True)
        self.up2 = DecoderBlock(in_ch=d3, skip_ch=c2, out_ch=d2, use_attention=True)
        self.up1 = DecoderBlock(in_ch=d2, skip_ch=c1, out_ch=d1, use_attention=False)

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        c1, c2, c3, c4, c5 = feats
        b = self.bottleneck(c5)
        b = self.bottleneck_refine(b)       # stride 32
        p4 = self.up4(b, c4)                  # stride 16
        p3 = self.up3(p4, c3)                 # stride 8
        p2 = self.up2(p3, c2)                 # stride 4
        p1 = self.up1(p2, c1)                 # stride 2
        return [b, p4, p3, p2, p1]


# --------------------------------------------------------------------------- #
# Output heads                                                                 #
# --------------------------------------------------------------------------- #

class ReconHead(nn.Module):
    """Reconstruction head: refine the stride-2 decoder feature, then bilinear 2x."""

    def __init__(self, in_ch: int, mid_ch: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNAct(in_ch, mid_ch, k=3),
            DWSepConv(mid_ch, mid_ch),
            nn.Conv2d(mid_ch, 3, 1),
        )

    def forward(self, p1: torch.Tensor, out_size: Tuple[int, int]) -> torch.Tensor:
        y = self.body(p1)
        y = F.interpolate(y, size=out_size, mode="bilinear", align_corners=False)
        return torch.sigmoid(y)


class SegHead(nn.Module):
    """FPN-style segmentation head fusing every decoder stage at stride-2."""

    def __init__(self, dec_channels: Tuple[int, ...] = MobileUNetDecoder.DEC_CHANNELS,
                 mid_ch: int = 128):
        super().__init__()
        d5, d4, d3, d2, d1 = dec_channels
        self.lat_p1 = ConvBNAct(d1, mid_ch, k=1)
        self.lat_p2 = ConvBNAct(d2, mid_ch, k=1)
        self.lat_p3 = ConvBNAct(d3, mid_ch, k=1)
        self.lat_p4 = ConvBNAct(d4, mid_ch, k=1)
        self.refine = nn.Sequential(
            ConvBNAct(mid_ch, mid_ch, k=3),
            DWSepConv(mid_ch, mid_ch),
            DWSepConv(mid_ch, mid_ch),
            nn.Dropout2d(0.1),
            nn.Conv2d(mid_ch, 2, 1),
        )

    def forward(self, dec_feats: List[torch.Tensor], out_size: Tuple[int, int]) -> torch.Tensor:
        _, p4, p3, p2, p1 = dec_feats
        target = p1.shape[2:]
        y = self.lat_p1(p1)
        for lat, p in zip([self.lat_p2, self.lat_p3, self.lat_p4], [p2, p3, p4]):
            y = y + F.interpolate(lat(p), size=target, mode="bilinear", align_corners=False)
        logits = self.refine(y)
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


# --------------------------------------------------------------------------- #
# Teacher feature projections (training-only)                                  #
# --------------------------------------------------------------------------- #

class TeacherFeatProj(nn.Module):
    """1x1 conv projection for teacher->student feature MSE distillation."""

    def __init__(self, teacher_ch: int, student_ch: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(teacher_ch, student_ch, 1),
            nn.BatchNorm2d(student_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class MultiScaleTeacherProj(nn.Module):
    """Per-scale projections aligning teacher seg-encoder features (b3/b4/b5/b6)
    with student decoder features (p2/p3/p4/bottleneck)."""

    def __init__(self, teacher_chs=(256, 512, 512, 512),
                 student_chs=(128, 192, 256, 320)):
        super().__init__()
        self.projs = nn.ModuleList([
            TeacherFeatProj(tc, sc) for tc, sc in zip(teacher_chs, student_chs)
        ])

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        return [p(f) for p, f in zip(self.projs, feats)]


# --------------------------------------------------------------------------- #
# Full student                                                                 #
# --------------------------------------------------------------------------- #

class DRAEMMobileStudent(nn.Module):
    """MobileNetV3-Large backbone + ASPP + wide U-Net decoder + 2 heads.

    Forward returns:
        * (recon, seg_logits)                    -- inference / eval
        * (recon, seg_logits, {...})             -- training (for KD)
    """

    def __init__(self, pretrained_backbone: bool = True):
        super().__init__()
        self.backbone = MobileNetV3MultiScale(pretrained=pretrained_backbone)
        self.decoder = MobileUNetDecoder(self.backbone.TAP_CHANNELS)
        self.recon_head = ReconHead(self.decoder.DEC_CHANNELS[-1])
        self.seg_head = SegHead(self.decoder.DEC_CHANNELS)

    @property
    def dec_channels(self) -> Tuple[int, ...]:
        return self.decoder.DEC_CHANNELS

    def forward(self, x: torch.Tensor, return_feats: bool = False):
        feats = self.backbone(x)
        dec_feats = self.decoder(feats)     # [b, p4, p3, p2, p1]
        recon = self.recon_head(dec_feats[-1], out_size=x.shape[2:])
        seg_logits = self.seg_head(dec_feats, out_size=x.shape[2:])

        if return_feats:
            return recon, seg_logits, {
                "dec_feats": dec_feats,
                "enc_feats": feats,
            }
        return recon, seg_logits
