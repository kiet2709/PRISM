"""Knowledge-distillation losses used by DRAEM-MobileNet v2.

* ``distillation_map_loss``   : confidence-gated KL on teacher/student seg logits.
* ``feature_distill_loss``    : spatially-aligned MSE on student vs. teacher features.
* ``multi_scale_feat_distill``: convenience wrapper that runs feature distillation
  over matched student/teacher feature lists.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn.functional as F


def distillation_map_loss(s_logits: torch.Tensor,
                          t_logits: torch.Tensor,
                          temperature: float = 4.0,
                          conf_threshold: float = 0.7) -> torch.Tensor:
    """Confidence-weighted soft KL distillation on 2-class seg logits.

    Only pixels where the teacher's max softmax confidence exceeds
    ``conf_threshold`` contribute. Scaled by ``temperature ** 2``.
    """
    s_logp = F.log_softmax(s_logits / temperature, dim=1)
    t_soft = F.softmax(t_logits / temperature, dim=1).detach()

    conf, _ = torch.max(t_soft, dim=1, keepdim=True)
    conf_mask = (conf > conf_threshold).float()

    kd = F.kl_div(s_logp, t_soft, reduction="none")
    kd = (kd * conf_mask).mean()
    return kd * (temperature ** 2)


def feature_distill_loss(student_feat: torch.Tensor,
                         teacher_feat_projected: torch.Tensor,
                         normalize: bool = True) -> torch.Tensor:
    """MSE between a student feature and an already-projected teacher feature.

    Teacher feature is spatially resized to match the student (bilinear). When
    ``normalize`` is ``True`` both are L2-normalised along the channel axis —
    this matches ``cosine`` distillation and tends to be more stable than raw
    MSE when channel magnitudes differ drastically.
    """
    t = F.interpolate(teacher_feat_projected, size=student_feat.shape[2:],
                      mode="bilinear", align_corners=False)
    if normalize:
        s = F.normalize(student_feat, dim=1)
        t = F.normalize(t, dim=1)
    else:
        s = student_feat
    return F.mse_loss(s, t.detach())


def multi_scale_feat_distill(student_feats: Sequence[torch.Tensor],
                             teacher_feats_projected: Sequence[torch.Tensor],
                             weights: Sequence[float] = None,
                             normalize: bool = True) -> torch.Tensor:
    """Sum of per-scale feature distillation losses."""
    if weights is None:
        weights = [1.0] * len(student_feats)
    assert len(student_feats) == len(teacher_feats_projected) == len(weights), (
        "student_feats / teacher_feats_projected / weights length mismatch")
    total = student_feats[0].new_tensor(0.0)
    for w, s, t in zip(weights, student_feats, teacher_feats_projected):
        total = total + w * feature_distill_loss(s, t, normalize=normalize)
    return total / max(1.0, float(sum(weights)))
