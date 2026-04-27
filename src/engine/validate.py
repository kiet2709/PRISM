"""Validation loop for DRAEM-MobileNet v2.

Metrics returned per epoch:
    Detection:
        img_auroc, img_ap, pix_auroc, pix_ap, pix_aupro (fpr_max=0.3)
    Complexity:
        params, params_M, flops, gflops, inference_time_ms
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from ..utils.complexity import ComplexityProfiler
from ..utils.aupro import compute_pixel_aupro


def _postprocess_score_map(prob: torch.Tensor, blur_kernel: int = 9) -> torch.Tensor:
    """Conservative post-processing: only Gaussian-blur the raw softmax score.

    The old pipeline used a ``sqrt`` + ``clamp(-0.05)`` + per-image min-max
    normalisation that was tuned for the teacher's score distribution. When
    applied to the student it distorts the histogram and artificially lifts
    the image-level AUROC while crushing pixel AP/AUPRO. Leaving the raw
    probability alone gives the student a fair shot.
    """
    return TF.gaussian_blur(prob.unsqueeze(1), kernel_size=blur_kernel).squeeze(1)


@torch.no_grad()
def validate(student: torch.nn.Module,
             val_loader,
             device,
             img_dim: int = 256,
             profiler: Optional[ComplexityProfiler] = None,
             aupro_fpr_max: float = 0.3) -> dict:
    student.eval()

    per_image_score_maps: list[np.ndarray] = []
    per_image_gt_masks: list[np.ndarray] = []
    anomaly_score_gt: list[float] = []
    anomaly_score_prediction: list[float] = []

    for batch in tqdm(val_loader, desc="Validating", leave=False):
        img = batch["image"].to(device)
        true_mask = batch["mask"]                          # (1,1,H,W)
        has_anomaly = float(batch["has_anomaly"].cpu().numpy()[0, 0])
        anomaly_score_gt.append(has_anomaly)

        _, seg_logits = student(img)
        prob = torch.softmax(seg_logits, dim=1)[:, 1]      # (1,H,W)
        prob = _postprocess_score_map(prob)

        # Image-level score = max over the (blurred) map.
        image_score = prob.amax(dim=(1, 2)).cpu().item()
        anomaly_score_prediction.append(image_score)

        per_image_score_maps.append(prob[0].cpu().numpy().astype(np.float32))
        per_image_gt_masks.append(
            true_mask.numpy()[0, 0].astype(np.uint8)
        )

    # ------------------------ image-level ------------------------
    anomaly_score_gt_np = np.asarray(anomaly_score_gt)
    anomaly_score_pred_np = np.asarray(anomaly_score_prediction)
    if len(anomaly_score_gt_np) < 2 or len(np.unique(anomaly_score_gt_np)) < 2:
        img_auroc = img_ap = 0.0
    else:
        img_auroc = float(roc_auc_score(anomaly_score_gt_np, anomaly_score_pred_np))
        img_ap = float(average_precision_score(anomaly_score_gt_np, anomaly_score_pred_np))

    # ------------------------ pixel-level ------------------------
    flat_scores = np.concatenate([m.ravel() for m in per_image_score_maps])
    flat_gt = np.concatenate([m.ravel() for m in per_image_gt_masks]).astype(np.uint8)

    if len(np.unique(flat_gt)) > 1:
        pix_auroc = float(roc_auc_score(flat_gt, flat_scores))
        pix_ap = float(average_precision_score(flat_gt, flat_scores))
        pix_aupro = compute_pixel_aupro(
            per_image_gt_masks, per_image_score_maps, fpr_max=aupro_fpr_max
        )
    else:
        print("[validate] Skip pixel metrics (GT pixel has only one class)")
        pix_auroc = pix_ap = pix_aupro = float("nan")

    metrics = {
        "img_auroc": float(img_auroc),
        "img_ap": float(img_ap),
        "pix_auroc": float(pix_auroc),
        "pix_ap": float(pix_ap),
        "pix_aupro": float(pix_aupro),
    }

    if profiler is not None:
        metrics.update(profiler.snapshot(student))
    return metrics
