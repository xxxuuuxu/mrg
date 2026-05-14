"""Module: Learnable Knowledge Base with orthogonal initialization.

Key difference from v1: KB vectors are nn.Parameters initialized with random
orthogonal vectors (guaranteed separable at init), NOT loaded from pre-computed
co-occurrence fingerprints. Gradients naturally push vectors apart during training.

The retrieval is driven by the BCE disease classifier logits — no separate
retrieval network needed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class LearnableKB(nn.Module):
    """14 learnable disease knowledge vectors with random orthogonal initialization.

    Each disease has:
      - k_target: positive knowledge (what to say)
      - k_confounder: negative knowledge (what NOT to say)

    Retrieval: softmax(disease_logits) @ KB  →  weighted sum of knowledge vectors.
    """

    def __init__(self, num_diseases: int = 14, hidden_dim: int = 768):
        super().__init__()
        self.num_diseases = num_diseases
        self.hidden_dim = hidden_dim

        # Random orthogonal initialization — guarantees 14 vectors are
        # separable from the start (cos sim ≈ 0). Verified in v1 that
        # co-occurrence fingerprints and BERT mean-pooling both collapse
        # (cos sim > 0.95 after initialization).
        #
        # QR of [hidden_dim, num_diseases] → Q: [hidden_dim, hidden_dim],
        # take first num_diseases columns, transpose → [num_diseases, hidden_dim]
        # with orthonormal rows.
        def _make_ortho(rows, cols):
            Q, _ = torch.linalg.qr(torch.randn(cols, rows))
            return Q[:, :rows].T.clone()

        self.k_target = nn.Parameter(_make_ortho(num_diseases, hidden_dim))
        self.k_confounder = nn.Parameter(_make_ortho(num_diseases, hidden_dim))

    def forward(self, disease_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Softmax-weighted knowledge retrieval.

        Args:
            disease_logits: [B, 14] BCE disease classifier output.

        Returns:
            Dict with:
              - "k_target":       [B, hidden_dim] positive knowledge.
              - "k_confounder":   [B, hidden_dim] negative knowledge.
              - "retrieved_idx":  [B] argmax index (for diversity stats).
              - "weights":        [B, 14] softmax weights.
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

    @torch.no_grad()
    def get_cosine_similarity_matrix(self) -> torch.Tensor:
        """Compute pairwise cosine similarity of k_target vectors.

        Returns [num_diseases, num_diseases] matrix. Diagonal is 1.0.
        Off-diagonal should be close to 0 if KB is healthy.
        """
        k_norm = F.normalize(self.k_target, dim=-1)
        return k_norm @ k_norm.T

    @torch.no_grad()
    def diversity_score(self) -> float:
        """Average off-diagonal cosine similarity (lower = more diverse)."""
        sim = self.get_cosine_similarity_matrix()
        mask = ~torch.eye(self.num_diseases, dtype=torch.bool, device=sim.device)
        return sim[mask].abs().mean().item()
