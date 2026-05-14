"""Top-level R2Gen-based Causal-CFG model.

Assembles:
  - R2GenVisualEncoder (ResNet-101 + disease classifier)
  - LearnableKB (optional, random orthogonal init)
  - R2GenDecoder (3-layer transformer with batch-folding contrastive decoding)
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from src.modules.r2gen_encoder import R2GenVisualEncoder
from src.modules.learnable_kb import LearnableKB
from src.modules.r2gen_decoder import R2GenDecoder
from src.config import Config


class R2GenCausalCFG(nn.Module):
    """Causal-CFG v2 based on R2Gen architecture.

    Pipeline:
      1. R2GenVisualEncoder: images → V_patch [B,49,D], disease_logits [B,14]
      2. LearnableKB: disease_logits → k_target [B,D], k_confounder [B,D]
      3. R2GenDecoder: input_ids + V_patch + knowledge → contrastive logits

    Loss = CE_loss + cls_weight * BCE_loss + entropy_weight * attn_entropy_loss
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # Module A: Visual Encoder (R2Gen: ResNet-101)
        weights_path = getattr(config.encoder, 'weights_path', None)
        self.encoder = R2GenVisualEncoder(
            hidden_dim=config.encoder.hidden_dim,
            num_diseases=config.encoder.num_diseases,
            pretrained=config.encoder.pretrained,
            weights_path=weights_path,
            use_attention_pool=config.encoder.use_attention_pool,
        )

        # Module B: Learnable KB (optional for ablation)
        if config.rag.enabled and not config.ablation.remove_rag:
            self.kb = LearnableKB(
                num_diseases=config.rag.num_triplets,
                hidden_dim=config.rag.hidden_dim,
            )
        else:
            self.kb = None

        # Module C: Decoder (R2Gen: 3-layer transformer)
        self.decoder = R2GenDecoder(
            vocab_size=config.decoder.vocab_size,
            d_model=config.decoder.d_model,
            nhead=config.decoder.nhead,
            num_layers=config.decoder.num_layers,
            dim_feedforward=config.decoder.dim_feedforward,
            dropout=config.decoder.dropout,
            max_seq_len=config.decoder.max_seq_len,
            pad_token_id=config.tokenizer.pad_token_id,
            use_contrastive=not config.ablation.remove_contrastive,
        )

        self.pad_token_id = config.tokenizer.pad_token_id
        self.bos_token_id = config.tokenizer.bos_token_id
        self.eos_token_id = config.tokenizer.eos_token_id
        self.cls_loss_weight = config.encoder.cls_loss_weight
        self.attn_entropy_weight = config.encoder.attn_entropy_weight
        self.remove_cls_loss = config.ablation.remove_cls_loss

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        disease_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Unified forward pass.

        Args:
            images:         [B, N_views, 3, H, W] chest X-rays.
            input_ids:      [B, T] tokenized report (teacher forcing).
            disease_labels: [B, 14] optional multi-hot disease labels.

        Returns:
            Dict with logits_final, logits_pos, logits_neg,
            disease_logits, and computed losses.
        """
        # Module A: Visual encoding
        enc = self.encoder(images)
        V_patch = enc["V_patch"]               # [B, 49, D]
        V_img = enc["V_img"]                   # [B, D]
        disease_logits = enc["disease_logits"] # [B, 14]
        attn_weights = enc.get("attn_weights", None)

        # Module B: Knowledge retrieval
        if self.kb is not None:
            kb_out = self.kb(disease_logits)
            k_target = kb_out["k_target"]
            k_confounder = kb_out["k_confounder"]
        else:
            k_target = torch.zeros_like(V_img)
            k_confounder = torch.zeros_like(V_img)

        # Module C: Decode
        dec = self.decoder(input_ids, V_patch, k_target, k_confounder)

        outputs = {
            "logits_final": dec["logits_final"],
            "logits_pos": dec["logits_pos"],
            "logits_neg": dec["logits_neg"],
            "hidden_states": dec["hidden_states"],
            "disease_logits": disease_logits,
            "V_patch": V_patch,
            "V_img": V_img,
        }
        if attn_weights is not None:
            outputs["attn_weights"] = attn_weights

        # Compute losses
        if disease_labels is not None or self.training:
            ce_loss = self.decoder.compute_ce_loss(outputs["logits_final"], input_ids)
            outputs["ce_loss"] = ce_loss
            total_loss = ce_loss

            if disease_labels is not None and not self.remove_cls_loss:
                cls_loss = self.encoder.compute_cls_loss(disease_logits, disease_labels)
                outputs["cls_loss"] = cls_loss
                total_loss = total_loss + self.cls_loss_weight * cls_loss

            if attn_weights is not None and self.attn_entropy_weight > 0:
                ent_loss = self.encoder.compute_attn_entropy_loss(attn_weights)
                outputs["attn_entropy_loss"] = ent_loss
                total_loss = total_loss + self.attn_entropy_weight * ent_loss

            outputs["loss"] = total_loss

        return outputs

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_length: int = 256,
        min_length: int = 30,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> Dict:
        """Generate medical reports from images.

        Args:
            images: [B, N_views, 3, H, W] input images.

        Returns:
            Dict with "generated_ids" [B, L] and optionally "retrieved_idx" [B].
        """
        enc = self.encoder(images)
        V_patch = enc["V_patch"]
        V_img = enc["V_img"]
        disease_logits = enc["disease_logits"]

        retrieved_idx = None
        if self.kb is not None:
            kb_out = self.kb(disease_logits)
            k_target = kb_out["k_target"]
            k_confounder = kb_out["k_confounder"]
            retrieved_idx = kb_out["retrieved_idx"]
        else:
            k_target = torch.zeros_like(V_img)
            k_confounder = torch.zeros_like(V_img)

        gen = self.decoder.generate(
            V_patch=V_patch,
            k_target=k_target,
            k_confounder=k_confounder,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
            max_length=max_length,
            min_length=min_length,
            temperature=temperature,
            do_sample=do_sample,
        )

        if retrieved_idx is not None:
            gen["retrieved_idx"] = retrieved_idx

        return gen

    def freeze_encoder(self) -> None:
        """Freeze visual encoder for Phase 2 RL fine-tuning."""
        self.encoder.freeze_backbone()

    def unfreeze_encoder(self) -> None:
        self.encoder.unfreeze_backbone()

    def freeze_decoder(self) -> None:
        for p in self.decoder.parameters():
            p.requires_grad = False
