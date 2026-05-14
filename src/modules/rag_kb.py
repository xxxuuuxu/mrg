"""Module B: Differential RAG Knowledge Base.

Provides retrieval of <k_target, k_confounder> vectors. The retrieval is
driven by the BCE disease classifier logits (Module A) — no separate
retrieval network needed.

KB vectors can be either:
  - Frozen: loaded from pre-computed triplets.npz (original behavior)
  - Learnable: initialized randomly and trained end-to-end (recommended)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional


class DifferentialRAGKB(nn.Module):
    """
    Differential RAG Knowledge Base.

    Retrieval is classifier-driven: the BCE disease logits from Module A
    select the corresponding triplet via softmax-weighted sum.
    """

    def __init__(
        self,
        triplets_path: str,
        hidden_dim: int = 768,
        trainable: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        triplets = np.load(triplets_path)
        N = triplets["triggers"].shape[0]
        self.num_triplets = N

        # Initialize KB vectors
        k_trigger_init = torch.tensor(triplets["triggers"], dtype=torch.float32)
        k_target_init = torch.tensor(triplets["targets"], dtype=torch.float32)
        k_confounder_init = torch.tensor(triplets["confounders"], dtype=torch.float32)

        if trainable:
            # Learnable: gradients will push vectors apart during training
            self.k_trigger = nn.Parameter(k_trigger_init)
            self.k_target = nn.Parameter(k_target_init)
            self.k_confounder = nn.Parameter(k_confounder_init)
        else:
            self.register_buffer("k_trigger", k_trigger_init)
            self.register_buffer("k_target", k_target_init)
            self.register_buffer("k_confounder", k_confounder_init)

    def forward(
        self,
        disease_logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            disease_logits: [B, 14] BCE disease classifier logits from Module A.

        Returns:
            Dict with:
              - "k_target":       [B, hidden_dim] retrieved positive knowledge.
              - "k_confounder":   [B, hidden_dim] retrieved negative knowledge.
              - "retrieved_idx":  [B] index of the retrieved triplet.
              - "weights":        [B, 14] softmax weights (for soft retrieval).
        """
        B = disease_logits.shape[0]

        weights = F.softmax(disease_logits, dim=-1)  # [B, 14]

        k_target_soft = weights @ self.k_target           # [B, D]
        k_confounder_soft = weights @ self.k_confounder   # [B, D]

        retrieved_idx = disease_logits.argmax(dim=-1)  # [B]

        return {
            "k_target": k_target_soft,
            "k_confounder": k_confounder_soft,
            "retrieved_idx": retrieved_idx,
            "weights": weights,
        }
