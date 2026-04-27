"""Per-object distillation training loop for DRAEM-MobileNet v2.

Loss set is the original DRAEM-distillation four (matches v1 semantics):
    * recon_loss = L2 + 0.5 * (1 - SSIM)
    * seg_hard   = OHEM cross-entropy on the hardest top-k pixels
    * kd_map     = confidence-gated KL on the teacher/student seg logits
    * kd_feat    = MSE between student decoder features and (projected)
                   teacher segmentation-encoder features, summed over the
                   four natural scales (b3/b4/b5/b6 -> stride 4/8/16/32).
    * edge_loss  = MSE on gradient magnitudes (student vs. teacher, student
                   vs. GT).

Plus: pixel AUPRO is reported per epoch and written into ``best_results.txt``.
"""

from __future__ import annotations

import math
import os
import random

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from configs.default import DEFAULT, MODEL_PREFIX

from ..data import MVTecDRAEMTestDataset, MVTecDRAEMTrainDataset
from ..losses import (
    SSIM,
    distillation_map_loss,
    multi_scale_feat_distill,
    feature_distill_loss,
    edge_map,
    hard_pixel_loss,
)
from ..models import (
    DRAEMMobileStudent,
    DiscriminativeSubNetwork,
    ReconstructiveSubNetwork,
    TeacherFeatProj,
    MultiScaleTeacherProj,
)
from ..utils import (
    ComplexityProfiler,
    count_parameters,
    cutmix_data,
    get_teacher_bottleneck,
    get_teacher_seg_features,
)
from .validate import validate


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    return f"{v:.4f}"


def _save_best_results(path: str, obj: str, best_epoch: int, best_score: float,
                       metrics: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("Best Model Information\n")
        f.write("=" * 50 + "\n")
        f.write(f"Object             : {obj}\n")
        f.write(f"Best Epoch         : {best_epoch}\n")
        f.write(f"Score              : {best_score:.6f}\n\n")

        f.write(f"Image AUROC        : {metrics['img_auroc']:.6f}\n")
        f.write(f"Image AP           : {metrics['img_ap']:.6f}\n")
        f.write(f"Pixel AUROC        : {metrics.get('pix_auroc', float('nan')):.6f}\n")
        f.write(f"Pixel AP           : {metrics.get('pix_ap', float('nan')):.6f}\n")
        f.write(f"Pixel AUPRO        : {metrics.get('pix_aupro', float('nan')):.6f}\n\n")

        if "params" in metrics:
            f.write(f"Params             : {metrics['params']:,} "
                    f"({metrics['params_M']:.3f} M)\n")
        if "gflops" in metrics:
            f.write(f"FLOPs (single fwd) : {metrics['flops']:,} MACs "
                    f"({metrics['gflops']:.3f} GFLOPs)\n")
        if "inference_time_ms" in metrics:
            f.write(f"Inference time     : {metrics['inference_time_ms']:.3f} ms / image\n")

        f.write("=" * 50 + "\n")
        device_name = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "CPU"
        )
        f.write(f"Saved at           : {device_name}\n")


def train_object(obj: str, args, ssim_fn=None) -> None:
    print(f"\n{'=' * 75}\n  Training {obj.upper()} (MobileNet UNet v2)\n{'=' * 75}\n")

    if ssim_fn is None:
        ssim_fn = SSIM()

    teacher_recon_path = os.path.join(
        DEFAULT["teacher_ckpt_base_dir"],
        f"DRAEM_seg_large_ae_large_0.0001_800_bs8_{obj}_.pckl",
    )
    teacher_seg_path = os.path.join(
        DEFAULT["teacher_ckpt_base_dir"],
        f"DRAEM_seg_large_ae_large_0.0001_800_bs8_{obj}__seg.pckl",
    )
    if not (os.path.exists(teacher_recon_path) and os.path.exists(teacher_seg_path)):
        print(f"Missing teacher ckpt for {obj} -> skip")
        return

    teacher_recon = ReconstructiveSubNetwork(3, 3, 128)
    teacher_seg = DiscriminativeSubNetwork(6, 2, 64)
    teacher_recon.load_state_dict(torch.load(teacher_recon_path, map_location="cpu"))
    teacher_seg.load_state_dict(torch.load(teacher_seg_path, map_location="cpu"))
    teacher_recon.eval().to(args.device)
    teacher_seg.eval().to(args.device)

    # Student + distillation projectors ---------------------------------------
    student = DRAEMMobileStudent().to(args.device)
    d_chs = student.dec_channels              # (d5, d4, d3, d2, d1)  (stride 32/16/8/4/2)
    # Match teacher seg features b3/b4/b5/b6 (strides 4/8/16/32) to the
    # student decoder at the same resolutions.
    ms_teacher_proj = MultiScaleTeacherProj(
        teacher_chs=(256, 512, 512, 512),
        student_chs=(d_chs[3], d_chs[2], d_chs[1], d_chs[0]),
    ).to(args.device)
    # Plus the v1 bottleneck projector (teacher recon b5 -> student bottleneck).
    recon_bottleneck_proj = TeacherFeatProj(
        teacher_ch=1024, student_ch=d_chs[0]
    ).to(args.device)

    n_param, n_M = count_parameters(student)
    print(f"Student parameters: {n_param:,} ({n_M:.3f} M)")

    profiler = ComplexityProfiler(
        student,
        input_size=DEFAULT["profile_input_size"],
        device=args.device,
        warmup=DEFAULT["profile_warmup"],
        runs=DEFAULT["profile_runs"],
    )
    print(f"Student FLOPs: {profiler.gflops:.3f} GFLOPs (single 256x256 forward)")

    params_to_opt = (
        list(student.parameters())
        + list(ms_teacher_proj.parameters())
        + list(recon_bottleneck_proj.parameters())
    )
    optimizer = torch.optim.AdamW(params_to_opt, lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(args.epochs * 0.9)
    )
    scaler = GradScaler()

    train_ds = MVTecDRAEMTrainDataset(
        root_dir=os.path.join(args.data_root, obj, "train/good/"),
        anomaly_source_path=args.anomaly_source_path,
        resize_shape=[256, 256],
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=0, pin_memory=False, drop_last=True,
    )

    val_ds = MVTecDRAEMTestDataset(
        root_dir=os.path.join(args.data_root, obj, "test/"),
        resize_shape=[256, 256],
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    obj_dir = f"{obj}_{MODEL_PREFIX}"
    writer = SummaryWriter(os.path.join(DEFAULT["log_dir"], obj_dir))
    ckpt_dir = os.path.join(DEFAULT["checkpoint_dir"], obj_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    best_score = -1.0
    patience_cnt = 0
    best_epoch = 0
    best_metrics = None

    for ep in range(1, args.epochs + 1):
        student.train()
        ms_teacher_proj.train()
        recon_bottleneck_proj.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"[{obj}] Ep {ep}/{args.epochs}")
        for batch in pbar:
            clean = batch["image"].to(args.device)
            aug = batch["augmented_image"].to(args.device)
            mask = batch["anomaly_mask"].to(args.device)

            if random.random() < 0.4:
                aug, mask, _ = cutmix_data(aug, mask, alpha=1.2)

            with torch.no_grad(), autocast():
                t_rec = teacher_recon(aug)
                t_join = torch.cat([t_rec, aug], dim=1)
                t_seg_logits, teacher_ms_feats = get_teacher_seg_features(teacher_seg, t_join)
                t_recon_bottleneck = get_teacher_bottleneck(teacher_recon, aug)

            with autocast():
                s_rec, s_seg, meta = student(aug, return_feats=True)
                dec_feats = meta["dec_feats"]        # [b, p4, p3, p2, p1]

                # --- reconstruction -------------------------------------------
                l2 = F.mse_loss(s_rec, clean)
                ssim_val = ssim_fn(s_rec, clean).mean().clamp(0, 1)
                recon_loss = l2 + 0.5 * (1.0 - ssim_val)

                # --- segmentation (OHEM CE) -----------------------------------
                seg_hard = hard_pixel_loss(
                    s_seg, mask, ratio=DEFAULT["hard_mining_ratio"]
                )

                # --- KD on seg logits -----------------------------------------
                kd_map = distillation_map_loss(s_seg, t_seg_logits, args.temperature)

                # --- multi-scale feature distillation -------------------------
                # teacher (b3,b4,b5,b6) @ strides 4,8,16,32
                # student (p2,p3,p4,bot) @ strides 4,8,16,32
                t_ms_proj = ms_teacher_proj(teacher_ms_feats)
                student_ms = [dec_feats[3], dec_feats[2], dec_feats[1], dec_feats[0]]
                kd_feat_ms = multi_scale_feat_distill(
                    student_ms, t_ms_proj, weights=[1.0, 1.0, 1.0, 1.0], normalize=True
                )
                t_recon_proj = recon_bottleneck_proj(t_recon_bottleneck)
                kd_feat_recon = feature_distill_loss(
                    dec_feats[0], t_recon_proj, normalize=True
                )
                kd_feat = 0.75 * kd_feat_ms + 0.25 * kd_feat_recon

                # --- edge -----------------------------------------------------
                s_prob = torch.softmax(s_seg, dim=1)[:, 1:2]
                t_prob = torch.softmax(t_seg_logits, dim=1)[:, 1:2]
                e_s = edge_map(s_prob)
                e_t = edge_map(t_prob)
                e_g = edge_map(mask.float())
                edge_l = 0.5 * F.mse_loss(e_s, e_t) + 0.5 * F.mse_loss(e_s, e_g)

                loss = (
                    DEFAULT["alpha_recon"]    * recon_loss
                    + DEFAULT["alpha_seg_hard"] * seg_hard
                    + DEFAULT["alpha_kd_map"]   * kd_map
                    + DEFAULT["alpha_kd_feat"]  * kd_feat
                    + DEFAULT["alpha_edge"]     * edge_l
                )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params_to_opt, 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(1, len(train_loader))
        writer.add_scalar("train/total_loss", avg_loss, ep)

        metrics = validate(student, val_loader, args.device, profiler=profiler)

        def _safe(m, k):
            v = m.get(k, 0.0)
            return 0.0 if (v is None or (isinstance(v, float) and math.isnan(v))) else v
        score = (
            0.15 * _safe(metrics, "img_auroc")
            + 0.05 * _safe(metrics, "img_ap")
            + 0.20 * _safe(metrics, "pix_auroc")
            + 0.30 * _safe(metrics, "pix_ap")
            + 0.30 * _safe(metrics, "pix_aupro")
        )

        for k in ("img_auroc", "img_ap", "pix_auroc", "pix_ap", "pix_aupro"):
            writer.add_scalar(f"val/{k}", _safe(metrics, k), ep)
        writer.add_scalar("val/score", score, ep)
        for k in ("params_M", "gflops", "inference_time_ms"):
            if k in metrics:
                writer.add_scalar(f"val/{k}", metrics[k], ep)

        print(
            f"[{obj}] Ep {ep:3d} | loss {avg_loss:.4f} | "
            f"imgAUROC {_fmt(metrics.get('img_auroc'))} | "
            f"imgAP {_fmt(metrics.get('img_ap'))} | "
            f"pixAUROC {_fmt(metrics.get('pix_auroc'))} | "
            f"pixAP {_fmt(metrics.get('pix_ap'))} | "
            f"pixAUPRO {_fmt(metrics.get('pix_aupro'))} | "
            f"params {metrics.get('params_M', 0):.2f}M | "
            f"FLOPs {metrics.get('gflops', 0):.2f}G | "
            f"infer {metrics.get('inference_time_ms', 0):.2f}ms | "
            f"score {score:.4f}"
        )

        if score > best_score + DEFAULT["min_delta"]:
            best_score = score
            best_epoch = ep
            best_metrics = metrics.copy()

            torch.save(student.state_dict(), os.path.join(ckpt_dir, "best_model.pth"))
            torch.save(student, os.path.join(ckpt_dir, "best_model_full.pth"))
            print(f"  -> New best @ epoch {ep} | score = {score:.4f}")

            result_txt_path = os.path.join(ckpt_dir, "best_results.txt")
            _save_best_results(result_txt_path, obj, best_epoch, best_score, best_metrics)
            print(f"  -> Saved best_results.txt at: {result_txt_path}")
            print("\nReset patience = 0")
            patience_cnt = 0
        else:
            patience_cnt += 1
            print(f"patience increase: {patience_cnt}")
            if patience_cnt >= DEFAULT["patience"]:
                print(f"Early stop @ ep {ep}")
                break

    writer.close()
    print(f"[{obj}] Training finished. Best score: {best_score:.4f} at epoch {best_epoch}\n")
