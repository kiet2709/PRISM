"""Auxiliary losses: Sobel-style edge map and online hard pixel mining (OHEM) CE."""

import torch
import torch.nn.functional as F


def edge_map(x: torch.Tensor) -> torch.Tensor:
    """Approximate magnitude of horizontal + vertical pixel gradients."""
    dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
    dx = F.pad(dx, (0, 1, 0, 0))
    dy = F.pad(dy, (0, 0, 0, 1))
    return dx + dy


def hard_pixel_loss(logits: torch.Tensor, mask: torch.Tensor,
                    ratio: float = 0.25) -> torch.Tensor:
    """Online hard pixel mining: take the top-k hardest pixels by per-pixel CE."""
    pixel_loss = F.cross_entropy(
        logits, mask.squeeze(1).long(), reduction="none"
    )
    k = max(1, int(pixel_loss.numel() * ratio))
    return torch.topk(pixel_loss.view(-1), k)[0].mean()
