"""Module A: Purified Visual Encoder.

Uses Swin-Transformer backbone with a multi-label disease classification head.
Outputs:
  - V_patch: [B, Seq_Len, Dim] spatial feature sequence for the decoder
  - V_img:   [B, Dim] global feature vector for RAG retrieval
  - disease_logits: [B, 14] disease classification logits
  - attn_weights: [B, Seq_Len] spatial attention weights (for visualization)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from typing import Dict, Optional


class PurifiedVisualEncoder(nn.Module):
    """
    Purified visual encoder with disease classification supervision.

    Backbone: Swin-Tiny (microsoft/swin-tiny-patch4-window7-224)
    Uses attention pooling (instead of mean pooling) so the model learns
    WHERE to look for each disease, producing focused feature representations.

    Outputs spatial patch features, a global image vector, disease logits,
    and spatial attention weights.
    """

    def __init__(
        self,
        backbone_name: str = "microsoft/swin-tiny-patch4-window7-224",
        hidden_dim: int = 768,
        num_diseases: int = 14,
        pretrained: bool = True,
        use_attention_pool: bool = True,
        attn_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_diseases = num_diseases
        self.use_attention_pool = use_attention_pool

        # Visual backbone
        if pretrained:
            self.swin = AutoModel.from_pretrained(backbone_name, local_files_only=True)
        else:
            from transformers import SwinConfig
            config = SwinConfig.from_pretrained(backbone_name, local_files_only=True)
            self.swin = AutoModel.from_config(config)

        # ---- Attention pooling (replaces mean pooling for classification) ----
        # 两层 MLP 计算每个 patch 的注意力分数: [B, S, D] → [B, S, 1]
        if use_attention_pool:
            attn_mid = attn_hidden_dim or (hidden_dim // 4)
            self.attn_pool = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, attn_mid),
                nn.GELU(),
                nn.Linear(attn_mid, 1),
            )

        # Multi-label disease classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_diseases),
        )

        # Optional patch projection (identity if dims match)
        self.patch_proj = nn.Linear(hidden_dim, hidden_dim)

    def _encode_view(self, image: torch.Tensor) -> torch.Tensor:
        """Encode a single view [B, 3, H, W] → patch features [B, seq_len, hidden_dim]."""
        outputs = self.swin(image)
        patches = outputs.last_hidden_state  # [B, seq_len, hidden_dim]
        return patches

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            images: [B, N_views, 3, H, W] where N_views is 1 or 2.

        Returns:
            Dict with:
              - "V_patch": [B, total_seq_len, hidden_dim] visual patch sequence.
              - "V_img":   [B, hidden_dim] global image feature (mean pool).
              - "disease_logits": [B, num_diseases] classification logits.
              - "attn_weights": [B, total_seq_len] spatial attention (if use_attention_pool).
        """
        B, N_views = images.shape[0], images.shape[1]
        all_patches = []

        for v in range(N_views):
            view = images[:, v, :, :, :]  # [B, 3, H, W]
            patches = self._encode_view(view)  # [B, seq_len, hidden_dim]
            all_patches.append(patches)

        # Concatenate in sequence dimension
        V_patch = torch.cat(all_patches, dim=1)  # [B, N_views * seq_len, hidden_dim]
        V_patch = self.patch_proj(V_patch)

        # Global image feature via mean pooling over patches (for RAG retrieval)
        V_img = V_patch.mean(dim=1)  # [B, hidden_dim]

        # Disease classification: attention pool → classifier
        if self.use_attention_pool:
            attn_scores = self.attn_pool(V_patch)  # [B, S, 1]
            attn_weights = F.softmax(attn_scores.squeeze(-1), dim=-1)  # [B, S]
            V_cls = (V_patch * attn_weights.unsqueeze(-1)).sum(dim=1)  # [B, D]
        else:
            attn_weights = None
            V_cls = V_patch.mean(dim=1)  # [B, D]

        disease_logits = self.classifier(V_cls)  # [B, num_diseases]

        outputs = {
            "V_patch": V_patch,
            "V_img": V_img,
            "disease_logits": disease_logits,
        }
        if attn_weights is not None:
            outputs["attn_weights"] = attn_weights

        return outputs

    def compute_cls_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """BCE loss for multi-label disease classification."""
        return F.binary_cross_entropy_with_logits(logits, targets.float())

    def compute_attn_entropy_loss(
        self,
        attn_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Spatial attention entropy regularization.

        惩罚均匀的 attention (高熵) → 鼓励模型聚焦于特定区域。
        H = -mean(Σ_i a_i * log(a_i))
        返回标量, 值越小 = attention 越集中。
        """
        eps = 1e-8
        entropy = -(attn_weights * torch.log(attn_weights + eps)).sum(dim=-1)
        return entropy.mean()

    def freeze_backbone(self) -> None:
        """Freeze Swin-T backbone parameters."""
        for param in self.swin.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze Swin-T backbone parameters."""
        for param in self.swin.parameters():
            param.requires_grad = True
