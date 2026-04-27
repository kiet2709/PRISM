"""Default hyperparameters and constants for DRAEM-MobileNet v2."""

import torch


DEFAULT = {
    # ---- paths ----
    "teacher_ckpt_base_dir": r"E:\HCMUTE\DRAEM\checkpoints\DRAEM_checkpoints",
    "data_root":             r"E:\HCMUTE\DRAEM\mvtec",
    "anomaly_source_path":   r"E:\HCMUTE\train_draem_visa_p40\train\datasets\dtd\images",

    # ---- optim ----
    "lr": 3e-4,
    "epochs": 300,
    "batch_size": 2,
    "temperature": 4.0,

    # ---- loss weights (same five losses as v1) ----
    "alpha_recon":    1.0,
    "alpha_seg_hard": 4.0,
    "alpha_kd_map":   0.0,      # re-enabled (was 0.0 in v1)
    "alpha_kd_feat":  1.0,
    "alpha_edge":     0.5,
    "hard_mining_ratio": 0.25,

    # ---- training schedule ----
    "patience": 40,
    "min_delta": 0.002,

    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "checkpoint_dir": "./checkpoints_mobilenet_v2/",
    "log_dir": "./runs_mobilenet_v2/",

    # ---- profiling ----
    "profile_input_size": (1, 3, 256, 256),
    "profile_warmup": 10,
    "profile_runs": 50,

    # ---- AUPRO ----
    "aupro_fpr_max": 0.3,
}


OBJECTS = [
    # "bottle",
    # ----- uncomment to train all MVTec categories -----
    # "cable",
    "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill",
    # "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood", "zipper",
]


MODEL_PREFIX = "DRAEM_MobileNet_UNet_v2"
