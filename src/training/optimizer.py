"""Optimizer and scheduler factory for Causal-CFG."""

import math
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, LambdaLR
from typing import Tuple, Optional


def create_optimizer(
    model_params,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> AdamW:
    """Create AdamW optimizer with weight decay excluding bias and norm terms."""
    # Separate parameters that should not be weight-decayed
    decay_params = []
    no_decay_params = []
    for name, param in model_params:
        if param.requires_grad is False:
            continue
        if "bias" in name or "norm" in name or "LayerNorm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    # Filter out empty groups
    param_groups = [g for g in param_groups if g["params"]]

    return AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    warmup_steps: int = 1000,
    scheduler_type: str = "cosine",
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create a learning rate scheduler with linear warmup.

    Args:
        optimizer: The optimizer.
        num_training_steps: Total number of training steps.
        warmup_steps: Number of linear warmup steps.
        scheduler_type: "cosine", "linear", or "constant".

    Returns:
        A scheduler that combines warmup + main schedule.
    """
    if scheduler_type == "constant":
        main_scheduler = LambdaLR(optimizer, lambda _: 1.0)
    elif scheduler_type == "linear":
        main_scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=num_training_steps - warmup_steps,
        )
    else:  # cosine
        main_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps - warmup_steps,
            eta_min=1e-6,
        )

    if warmup_steps > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=1e-4,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    else:
        scheduler = main_scheduler

    return scheduler


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
) -> LambdaLR:
    """Cosine schedule with linear warmup in a single LambdaLR."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return max(1e-4, float(current_step) / max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)
