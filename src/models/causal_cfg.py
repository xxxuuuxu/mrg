"""Top-level model assembling Modules A, B, C for Causal-CFG."""

import torch
import torch.nn as nn
from typing import Dict, Optional

from src.modules.encoder import PurifiedVisualEncoder
from src.modules.rag_kb import DifferentialRAGKB
from src.modules.decoder import ContrastiveDecoder
from src.config import Config


class CausalCFG(nn.Module):
    """
    Causal Contrastive-Factual Generator for medical report generation.

    Integrates:
      - Module A: Purified Visual Encoder (Swin-T + disease classifier)
      - Module B: Differential RAG Knowledge Base (optional, for ablation)
      - Module C: Contrastive Decoder (batch folding + logit subtraction)
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # Module A
        self.encoder = PurifiedVisualEncoder(
            backbone_name=config.encoder.backbone,
            hidden_dim=config.encoder.hidden_dim,
            num_diseases=config.encoder.num_diseases,
            pretrained=config.encoder.pretrained,
            use_attention_pool=config.encoder.use_attention_pool,
        )

        # Module B (optional for ablation)
        if config.rag.enabled and not config.ablation.remove_rag:
            self.rag_kb = DifferentialRAGKB(
                triplets_path=f"{config.data.kb_dir}/triplets.npz",
                hidden_dim=config.rag.hidden_dim,
                trainable=config.rag.trainable,
            )
        else:
            self.rag_kb = None

        # Module C
        self.decoder = ContrastiveDecoder(
            vocab_size=config.decoder.vocab_size,
            d_model=config.decoder.d_model,
            nhead=config.decoder.nhead,
            num_layers=config.decoder.num_layers,
            dim_feedforward=config.decoder.dim_feedforward,
            dropout=config.decoder.dropout,
            max_seq_len=config.decoder.max_seq_len,
            alpha=config.decoder.alpha,
            pad_token_id=config.tokenizer.pad_token_id,
            use_contrastive=not config.ablation.remove_contrastive,
            use_gradient_checkpointing=config.training_phase1.gradient_checkpointing,
            knowledge_dim=config.rag.hidden_dim,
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
        """
        Unified forward pass: Module A → Module B → Module C.

        Args:
            images:         [B, N_views, 3, H, W] chest X-ray images.
            input_ids:      [B, T] tokenized report (teacher forcing targets).
            disease_labels: [B, 14] optional multi-hot disease labels.

        Returns:
            Dict with logits_final, logits_pos, logits_neg,
            disease_logits, and computed losses.
        """
        # Module A: Encode images
        enc_outputs = self.encoder(images)
        V_patch = enc_outputs["V_patch"]
        V_img = enc_outputs["V_img"]
        disease_logits = enc_outputs["disease_logits"]
        attn_weights = enc_outputs.get("attn_weights", None)

        # Module B: Retrieve knowledge via disease classifier logits.
        # No separate retrieval network — the BCE-trained classifier
        # determines which triplet to use.
        if self.rag_kb is not None:
            kb_outputs = self.rag_kb(disease_logits)
            k_target = kb_outputs["k_target"]
            k_confounder = kb_outputs["k_confounder"]
        else:
            k_target = torch.zeros_like(V_img)
            k_confounder = torch.zeros_like(V_img)

        # Module C: Decode
        dec_outputs = self.decoder(input_ids, V_patch, k_target, k_confounder)

        outputs = {
            "logits_final": dec_outputs["logits_final"],
            "logits_pos": dec_outputs["logits_pos"],
            "logits_neg": dec_outputs["logits_neg"],
            "hidden_states": dec_outputs["hidden_states"],
            "disease_logits": disease_logits,
            "V_patch": V_patch,
            "V_img": V_img,
        }
        if attn_weights is not None:
            outputs["attn_weights"] = attn_weights

        # Compute losses if training
        if disease_labels is not None or self.training:
            ce_loss = self.decoder.compute_ce_loss(
                outputs["logits_final"], input_ids
            )
            outputs["ce_loss"] = ce_loss

            total_loss = ce_loss

            if disease_labels is not None and not self.remove_cls_loss:
                cls_loss = self.encoder.compute_cls_loss(
                    disease_logits, disease_labels
                )
                outputs["cls_loss"] = cls_loss
                total_loss = total_loss + self.cls_loss_weight * cls_loss

            # Spatial attention entropy regularization
            # 惩罚均匀注意力 → 鼓励模型聚焦于病灶区域而非边界
            if attn_weights is not None and self.attn_entropy_weight > 0:
                ent_loss = self.encoder.compute_attn_entropy_loss(attn_weights)
                outputs["attn_entropy_loss"] = ent_loss
                total_loss = total_loss + self.attn_entropy_weight * ent_loss

            outputs["loss"] = total_loss

        return outputs

    def generate(
        self,
        images: torch.Tensor,
        max_length: int = 256,
        min_length: int = 30,
        temperature: float = 1.0,
        do_sample: bool = False,
    ) -> Dict:
        """
        Generate medical reports from images.

        Args:
            images: [B, N_views, 3, H, W] input images.

        Returns:
            Dict with "generated_ids" [B, L].
        """
        # Module A
        enc_outputs = self.encoder(images)
        V_patch = enc_outputs["V_patch"]
        V_img = enc_outputs["V_img"]

        # Module B: retrieve via disease classifier
        retrieved_idx = None
        if self.rag_kb is not None:
            disease_logits = enc_outputs["disease_logits"]
            kb_outputs = self.rag_kb(disease_logits)
            k_target = kb_outputs["k_target"]
            k_confounder = kb_outputs["k_confounder"]
            retrieved_idx = kb_outputs["retrieved_idx"]
        else:
            k_target = torch.zeros_like(V_img)
            k_confounder = torch.zeros_like(V_img)

        # Module C: Generate
        gen_outputs = self.decoder.generate(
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
            gen_outputs["retrieved_idx"] = retrieved_idx

        return gen_outputs

    def freeze_encoder(self) -> None:
        """Freeze Module A for Phase 2 (RL fine-tuning)."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def freeze_decoder(self) -> None:
        """Freeze Module C (useful for encoder-only training)."""
        for param in self.decoder.parameters():
            param.requires_grad = False
