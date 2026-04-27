"""Helpers for measuring the 3 extra metrics: parameter count, FLOPs, inference time."""

from __future__ import annotations

import copy
import time
from typing import Tuple

import numpy as np
import torch


def count_parameters(model: torch.nn.Module) -> Tuple[int, float]:
    """Trainable parameter count -> (raw, in millions)."""
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n, n / 1e6


def compute_flops(model: torch.nn.Module,
                  input_size=(1, 3, 256, 256),
                  device: str = "cpu") -> Tuple[int, float]:
    """FLOPs of a single forward pass -> (raw MACs, GFLOPs).

    Uses ``thop.profile``. We deep-copy the model first because thop attaches
    ``total_ops`` / ``total_params`` buffers to every submodule, which we do not
    want to leak into the training model.
    """
    try:
        from thop import profile
    except ImportError:
        print("[complexity] thop not installed, FLOPs reported as 0.")
        return 0, 0.0

    model_copy = copy.deepcopy(model).to(device).eval()
    dummy = torch.randn(*input_size, device=device)
    with torch.no_grad():
        macs, _ = profile(model_copy, inputs=(dummy,), verbose=False)
    del model_copy, dummy
    if device == "cuda" or (isinstance(device, torch.device) and device.type == "cuda"):
        torch.cuda.empty_cache()
    return int(macs), macs / 1e9


def measure_inference_time(model: torch.nn.Module,
                           input_size=(1, 3, 256, 256),
                           device: str = "cuda",
                           warmup: int = 10,
                           runs: int = 50) -> float:
    """Median single-image forward time in milliseconds."""
    model.eval()
    dev = torch.device(device) if isinstance(device, str) else device
    x = torch.randn(*input_size, device=dev)

    times = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        for _ in range(runs):
            if dev.type == "cuda":
                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)
                starter.record()
                _ = model(x)
                ender.record()
                torch.cuda.synchronize(dev)
                times.append(starter.elapsed_time(ender))
            else:
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000.0)

    return float(np.median(times))


class ComplexityProfiler:
    """Caches static metrics (params + FLOPs) and re-measures inference time
    on demand. Designed to be reused across epochs without re-running thop.
    """

    def __init__(self,
                 model: torch.nn.Module,
                 input_size=(1, 3, 256, 256),
                 device: str = "cuda",
                 warmup: int = 10,
                 runs: int = 50):
        self.input_size = tuple(input_size)
        self.device = device
        self.warmup = warmup
        self.runs = runs

        self.n_params, self.params_M = count_parameters(model)
        self.macs, self.gflops = compute_flops(model, self.input_size, device)

    def snapshot(self, model: torch.nn.Module) -> dict:
        latency_ms = measure_inference_time(
            model, self.input_size, self.device,
            warmup=self.warmup, runs=self.runs,
        )
        return {
            "params": int(self.n_params),
            "params_M": float(self.params_M),
            "flops": int(self.macs),
            "gflops": float(self.gflops),
            "inference_time_ms": float(latency_ms),
        }
