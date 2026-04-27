"""Explicit teacher forward passes that expose intermediate features for
multi-scale distillation. Works around the ``mp3`` typo in the original DRAEM
encoder so we always have the correct spatial resolutions.
"""

from __future__ import annotations

from typing import List, Tuple

import torch


@torch.no_grad()
def get_teacher_bottleneck(teacher_recon, x: torch.Tensor) -> torch.Tensor:
    """Return ``b5`` of the reconstructive encoder.

    Input 256x256 -> output 16x16 with 1024 channels (base_width=128).
    """
    enc = teacher_recon.encoder
    feat = x
    feat = enc.block1(feat); feat = enc.mp1(feat)
    feat = enc.block2(feat); feat = enc.mp2(feat)
    feat = enc.block3(feat); feat = enc.mp3(feat)
    feat = enc.block4(feat); feat = enc.mp4(feat)
    feat = enc.block5(feat)
    return feat


@torch.no_grad()
def get_teacher_seg_features(teacher_seg, joint: torch.Tensor
                             ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Run the discriminative U-Net and return (logits, [b3, b4, b5, b6]).

    Input ``joint`` = concat([teacher_rec, augmented_image], dim=1) -> 6 ch.

    Teacher discriminative encoder (base_width=64) produces:
        b1: stride 1   , 64  ch
        b2: stride 2   , 128 ch
        b3: stride 4   , 256 ch   <-- distillation scale
        b4: stride 8   , 512 ch   <-- distillation scale
        b5: stride 16  , 512 ch   <-- distillation scale
        b6: stride 32  , 512 ch   <-- distillation scale
    """
    enc = teacher_seg.encoder_segment
    dec = teacher_seg.decoder_segment

    b1 = enc.block1(joint)
    mp1 = enc.mp1(b1)
    b2 = enc.block2(mp1)
    # NOTE: same ``mp3`` typo as the official DRAEM reference — keep for weight
    # compatibility with the released checkpoints.
    mp2 = enc.mp3(b2)
    b3 = enc.block3(mp2)
    mp3 = enc.mp3(b3)
    b4 = enc.block4(mp3)
    mp4 = enc.mp4(b4)
    b5 = enc.block5(mp4)
    mp5 = enc.mp5(b5)
    b6 = enc.block6(mp5)

    logits = dec(b1, b2, b3, b4, b5, b6)
    return logits, [b3, b4, b5, b6]
