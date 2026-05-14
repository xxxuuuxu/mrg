"""R2Gen Visual Encoder: ResNet-101 backbone + Disease Classification Head.

Replaces v1's Swin-T encoder. Uses ResNet-101 (pretrained on ImageNet) to
extract grid features, then applies attention pooling + 14-class BCE classifier.

Outputs:
  - V_patch: [B, grid_size, hidden_dim] spatial visual features for the decoder
  - V_img:   [B, hidden_dim] global feature vector (for KB retrieval)
  - disease_logits: [B, 14] disease classification logits
  - attn_weights: [B, grid_size] spatial attention weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Optional


class R2GenVisualEncoder(nn.Module):
    """ResNet-101 based visual encoder with disease classification head.

    Backbone: ResNet-101 (ImageNet pretrained).
    Grid features from layer4: 7x7 spatial grid, 2048 channels.
    Projected to hidden_dim (768) for decoder compatibility.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_diseases: int = 14,
        pretrained: bool = True,
        weights_path: Optional[str] = None,
        freeze_bn: bool = True,
        use_attention_pool: bool = True,
        attn_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_diseases = num_diseases
        self.use_attention_pool = use_attention_pool

        # ---- ResNet-101 backbone ----
        if weights_path is not None:
            # Load from local file (no network needed)
            resnet = models.resnet101(weights=None)
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            resnet.load_state_dict(state, strict=False)
        elif pretrained:
            resnet = models.resnet101(weights="IMAGENET1K_V1")
        else:
            resnet = models.resnet101(weights=None)

        # Split ResNet into conv stem + layer blocks
        self.conv_stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1 = resnet.layer1   # 256 channels, stride 4
        self.layer2 = resnet.layer2   # 512 channels, stride 8
        self.layer3 = resnet.layer3   # 1024 channels, stride 16
        self.layer4 = resnet.layer4   # 2048 channels, stride 32 → 7x7 grid

        del resnet.avgpool
        del resnet.fc

        # Freeze BN layers
        if freeze_bn:
            self._freeze_bn()

        # ---- Projection: 2048 → hidden_dim ----
        self.grid_proj = nn.Sequential(
            nn.Conv2d(2048, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # ---- Attention pooling ----
        # [B, S, D] → [B, S, 1] attention scores
        if use_attention_pool:
            attn_mid = attn_hidden_dim or (hidden_dim // 4)
            self.attn_pool = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, attn_mid),
                nn.GELU(),
                nn.Linear(attn_mid, 1),
            )

        # ---- Disease classification head ----
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_diseases),
        )

    def _freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False

    def extract_grid_features(self, images: torch.Tensor) -> torch.Tensor:
        """Extract spatial grid features from ResNet-101 layer4.

        Args:
            images: [B, 3, H, W] (224x224 expected).

        Returns:
            grid: [B, hidden_dim, 7, 7] projected grid features.
        """
        x = self.conv_stem(images)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)           # [B, 2048, 7, 7]
        grid = self.grid_proj(x)      # [B, hidden_dim, 7, 7]
        return grid

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode chest X-ray images.

        Args:
            images: [B, N_views, 3, H, W] — MIMIC-CXR uses N_views=1, IU uses 2.

        Returns:
            Dict with V_patch, V_img, disease_logits, and optionally attn_weights.
        """
        B, N_views = images.shape[0], images.shape[1]

        all_grids = []
        for v in range(N_views):
            view = images[:, v, :, :, :]           # [B, 3, H, W]
            grid = self.extract_grid_features(view)  # [B, D, 7, 7]
            all_grids.append(grid)

        # Average grids across views
        grid_avg = torch.stack(all_grids, dim=1).mean(dim=1)  # [B, D, 7, 7]

        # Reshape to sequence: [B, D, 7, 7] → [B, 49, D]
        V_patch = grid_avg.flatten(2).transpose(1, 2)  # [B, 49, D]

        # Global feature via mean pooling
        V_img = V_patch.mean(dim=1)  # [B, D]

        # Disease classification with attention pooling
        if self.use_attention_pool:
            attn_scores = self.attn_pool(V_patch)          # [B, 49, 1]
            attn_weights = F.softmax(attn_scores.squeeze(-1), dim=-1)  # [B, 49]
            V_cls = (V_patch * attn_weights.unsqueeze(-1)).sum(dim=1)  # [B, D]
        else:
            attn_weights = None
            V_cls = V_img

        disease_logits = self.classifier(V_cls)  # [B, 14]

        outputs = {
            "V_patch": V_patch,
            "V_img": V_img,
            "disease_logits": disease_logits,
        }
        if attn_weights is not None:
            outputs["attn_weights"] = attn_weights

        return outputs

    def compute_cls_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """BCE loss for multi-label disease classification."""
        return F.binary_cross_entropy_with_logits(logits, targets.float())

    def compute_attn_entropy_loss(self, attn_weights: torch.Tensor) -> torch.Tensor:
        """Penalize uniform attention → encourage focused heatmaps."""
        eps = 1e-8
        entropy = -(attn_weights * torch.log(attn_weights + eps)).sum(dim=-1)
        return entropy.mean()

    def freeze_backbone(self) -> None:
        """Freeze ResNet-101 parameters (grid_proj and classifier stay trainable)."""
        for p in self.conv_stem.parameters():
            p.requires_grad = False
        for p in self.layer1.parameters():
            p.requires_grad = False
        for p in self.layer2.parameters():
            p.requires_grad = False
        for p in self.layer3.parameters():
            p.requires_grad = False
        for p in self.layer4.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze ResNet-101."""
        for p in self.conv_stem.parameters():
            p.requires_grad = True
        for p in self.layer1.parameters():
            p.requires_grad = True
        for p in self.layer2.parameters():
            p.requires_grad = True
        for p in self.layer3.parameters():
            p.requires_grad = True
        for p in self.layer4.parameters():
            p.requires_grad = True
