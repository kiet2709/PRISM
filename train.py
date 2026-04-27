"""Entry point: run DRAEM MobileNet 7M distillation on every object in OBJECTS.

Usage (from this directory):

    python train.py
    python train.py --epochs 200 --batch_size 8
    python train.py --data_root D:/datasets/mvtec --gpu 0
"""

import argparse
import os

import torch
import torch.multiprocessing as mp

# Spawn must be set at the top level for Windows + DataLoader workers (kept for
# behavioural parity with the reference script even though num_workers=0 here).
mp.set_start_method("spawn", force=True)

from configs.default import DEFAULT, OBJECTS  # noqa: E402

from src.engine import train_object  # noqa: E402
from src.losses import SSIM  # noqa: E402
from src.utils import set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="DRAEM MobileNetV3-Large 7M distillation")
    p.add_argument("--epochs", type=int, default=DEFAULT["epochs"])
    p.add_argument("--batch_size", type=int, default=DEFAULT["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULT["lr"])
    p.add_argument("--temperature", type=float, default=DEFAULT["temperature"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--data_root", type=str, default=DEFAULT["data_root"])
    p.add_argument("--anomaly_source_path", type=str,
                   default=DEFAULT["anomaly_source_path"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    set_seed(args.seed)
    print(f"Device: {args.device} | Seed: {args.seed}")

    os.makedirs(DEFAULT["checkpoint_dir"], exist_ok=True)
    os.makedirs(DEFAULT["log_dir"], exist_ok=True)

    ssim_fn = SSIM()
    for obj in OBJECTS:
        train_object(obj, args, ssim_fn=ssim_fn)


if __name__ == "__main__":
    main()
