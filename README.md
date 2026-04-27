# DRAEM MobileNet Distillation (~8.5M params)

Clean, modular re-organisation of `train_distill_double_7M.py` from
`E:/HCMUTE/train_draem_visa_p40/train/`. Functionality is preserved exactly;
the per-epoch evaluation now also reports **params**, **FLOPs** and **inference
time** in addition to the original 4 anomaly-detection metrics.

## Layout

```
draem_mobilnet_distillation/
├── train.py                     # entry point
├── requirements.txt
├── configs/
│   └── default.py               # DEFAULT, OBJECTS, MODEL_PREFIX
└── src/
    ├── data/
    │   ├── perlin.py
    │   └── datasets.py          # MVTecDRAEMTrain/TestDataset
    ├── models/
    │   ├── teacher.py           # ReconstructiveSubNetwork, DiscriminativeSubNetwork
    │   └── student.py           # DRAEMMobileStudent + heads + TeacherFeatProj
    ├── losses/
    │   ├── ssim.py
    │   ├── distillation.py
    │   └── aux.py               # edge_map, hard_pixel_loss
    ├── utils/
    │   ├── seed.py
    │   ├── cutmix.py
    │   ├── teacher_features.py  # get_teacher_bottleneck
    │   └── complexity.py        # ComplexityProfiler -> params, FLOPs, latency
    └── engine/
        ├── validate.py          # 4 detection + 3 complexity metrics
        └── trainer.py           # per-object training loop
```

## Per-epoch metrics

`src/engine/validate.py` returns:

| Group        | Keys                                                  |
|--------------|-------------------------------------------------------|
| Detection    | `img_auroc`, `img_ap`, `pix_auroc`, `pix_ap`          |
| Complexity   | `params`, `params_M`, `flops`, `gflops`, `inference_time_ms` |

`params` and `flops` are computed once via `thop.profile` on a deep-copied
student (so the training graph is unaffected). `inference_time_ms` is the
median of `DEFAULT["profile_runs"]` (default 50) forward passes after
`DEFAULT["profile_warmup"]` warm-up runs, timed with `cuda.Event` on GPU.

All metrics are written to TensorBoard under `runs_mobilenet_7M/<obj>/...`
and dumped into `checkpoints_mobilenet_7M/<obj>/best_results.txt` whenever
the score improves.

## Setup

The repo targets the existing CUDA 11.6 environment (Torch 1.12.1+cu116).
Install with:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu116
```

`thop` is required for FLOPs; if it cannot be installed for any reason the
profiler falls back silently to FLOPs = 0.

## Run

Activate the conda env first (Anaconda Prompt on Windows):

```cmd
conda activate E:\HCMUTE\train_draem_visa_p40\train\env
cd /d E:\HCMUTE\draem_mobilnet_distillation
python train.py
```

Common overrides:

```bash
python train.py --epochs 200 --batch_size 8
python train.py --data_root D:/datasets/mvtec --gpu 0
```

The list of MVTec objects to train (currently `bottle` only, the rest are
commented out matching the original script) lives in
[`configs/default.py`](configs/default.py).

Teacher checkpoints are loaded from `DEFAULT["teacher_ckpt_base_dir"]`
(`../../DRAEM/checkpoints/DRAEM_checkpoints/` by default). They are read
verbatim with `load_state_dict`, so the teacher U-Net structure
(`fin_out` wrapped in `nn.Sequential`, etc.) was kept intact.

## Notes on parity with the original script

* All loss weights, data augmentations, post-processing and CutMix logic
  are byte-equivalent to `train_distill_double_7M.py`.
* The legacy module-level debug code from `data_loader.py` (the wax-mask
  `cv2.imread` + `print`) was removed; everything else is preserved.
* `EncoderReconstructive.forward` originally calls `self.mp3` for both
  block2 and block3 outputs. That typo is intentionally retained for
  state-dict compatibility with the released DRAEM weights, and the comment
  in [`src/models/teacher.py`](src/models/teacher.py) documents it.
* `TeacherFeatProj` (1024 -> 960) maps the teacher reconstructive
  bottleneck onto the student feature space for MSE distillation.
