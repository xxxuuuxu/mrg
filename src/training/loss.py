"""Loss functions for Causal-CFG."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing."""

    def __init__(self, smoothing: float = 0.1, ignore_index: int = 0):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B*T, Vocab] flattened logits.
            targets: [B*T] flattened target token ids.
        """
        vocab_size = logits.size(-1)

        # Create smoothed targets
        with torch.no_grad():
            smooth_targets = torch.full_like(
                logits, self.smoothing / (vocab_size - 1)
            )
            smooth_targets.scatter_(
                -1, targets.unsqueeze(-1), 1.0 - self.smoothing
            )
            smooth_targets[targets == self.ignore_index] = 0.0

        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(smooth_targets * log_probs).sum(dim=-1)

        # Mask ignored indices
        mask = (targets != self.ignore_index).float()
        loss = (loss * mask).sum() / mask.sum().clamp(min=1)

        return loss


def compute_ce_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    pad_token_id: int = 0,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """
    Compute cross-entropy loss with label smoothing (teacher forcing).

    Shift: logits[:, :-1] predicts target_ids[:, 1:].

    Args:
        logits: [B, T, Vocab] model output logits.
        target_ids: [B, T] target token IDs.
        pad_token_id: token ID to ignore in loss.
        label_smoothing: amount of label smoothing.

    Returns:
        Scalar loss.
    """
    shift_logits = logits[:, :-1, :].contiguous()      # [B, T-1, V]
    shift_targets = target_ids[:, 1:].contiguous()     # [B, T-1]

    if label_smoothing > 0:
        criterion = LabelSmoothingCrossEntropy(
            smoothing=label_smoothing,
            ignore_index=pad_token_id,
        )
        loss = criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_targets.view(-1),
        )
    else:
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_targets.view(-1),
            ignore_index=pad_token_id,
        )

    return loss


def compute_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy for multi-label disease classification."""
    return F.binary_cross_entropy_with_logits(logits, targets.float())
