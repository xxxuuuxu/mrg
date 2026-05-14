"""R2Gen-style Decoder with Contrastive Batch Folding.

A 3-layer Transformer Decoder (matching R2Gen's architecture) extended with:
  1. Batch Folding: [B,T,D] → [2B,T,D] — pos/neg share the same decoder
  2. Knowledge-enriched memory: V_patch + k_target / V_patch + k_confounder
  3. Logit-level contrast: logits_final = logits_pos - alpha * logits_neg

Compared to v1's 6-layer ContrastiveDecoder, this uses 3 layers (per R2Gen)
and keeps the decoder simpler.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class DecoderLayer(nn.Module):
    """Single Transformer decoder layer: self-attn → cross-attn → FFN."""

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attention
        x = self.norm1(tgt + self.dropout(self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)[0]))
        # Cross-attention
        x = self.norm2(x + self.dropout(self.cross_attn(x, memory, memory)[0]))
        # FFN
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x


class R2GenDecoder(nn.Module):
    """3-layer Transformer Decoder with contrastive batch-folding.

    Architecture matches R2Gen (ACL 2020): 3 decoder layers, cross-attention
    to visual grid features. Extended with batch folding for causal contrastive
    decoding.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        pad_token_id: int = 0,
        use_contrastive: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_contrastive = use_contrastive

        # Learnable alpha for contrastive subtraction: sigmoid(0) = 0.5
        self.log_alpha = nn.Parameter(torch.tensor(0.0))

        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)

        # Learned positional encoding
        self.positional_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * 0.02
        )

        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        # Knowledge projection (maps KB vector to visual space bias)
        self.k_proj = nn.Linear(d_model, d_model)

        # Output projections
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.lm_head.weight, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal self-attention mask. [T, T], True = attend."""
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float("-inf"), diagonal=1
        )

    def _enrich_memory(
        self, V_patch: torch.Tensor, knowledge: torch.Tensor
    ) -> torch.Tensor:
        """Add knowledge bias to every visual patch token.

        Args:
            V_patch:   [B, S_v, D] visual patch features from encoder.
            knowledge: [B, D] knowledge vector (k_target or k_confounder).

        Returns:
            [B, S_v, D] knowledge-biased visual memory.
        """
        k_bias = self.k_proj(knowledge).unsqueeze(1)  # [B, 1, D]
        return V_patch + k_bias

    def forward(
        self,
        input_ids: torch.Tensor,
        V_patch: torch.Tensor,
        k_target: torch.Tensor,
        k_confounder: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with batch folding.

        Args:
            input_ids:    [B, T] tokenized report (teacher forcing).
            V_patch:      [B, S_v, D] visual features from encoder.
            k_target:     [B, D] positive knowledge from KB.
            k_confounder: [B, D] negative knowledge from KB.

        Returns:
            Dict with logits_final, logits_pos, logits_neg, hidden_states.
        """
        B, T = input_ids.shape

        # Token embeddings + positional encoding
        tgt = self.token_embedding(input_ids)                    # [B, T, D]
        tgt = tgt + self.positional_encoding[:, :T, :]

        # Batch folding: [B, T, D] → [2B, T, D]
        tgt_folded = torch.cat([tgt, tgt], dim=0)

        # Knowledge-enriched memory
        mem_pos = self._enrich_memory(V_patch, k_target)         # [B, S_v, D]
        mem_neg = self._enrich_memory(V_patch, k_confounder)     # [B, S_v, D]
        memory_folded = torch.cat([mem_pos, mem_neg], dim=0)     # [2B, S_v, D]

        # Causal mask
        caus_mask = self._causal_mask(T, tgt_folded.device)

        # Pass through decoder layers
        hidden = tgt_folded
        for layer in self.layers:
            hidden = layer(hidden, memory_folded, tgt_mask=caus_mask)

        hidden = self.final_norm(hidden)  # [2B, T, D]

        # LM head
        logits_all = self.lm_head(hidden)  # [2B, T, Vocab]

        # Split and contrast
        logits_pos = logits_all[:B]   # [B, T, Vocab]
        logits_neg = logits_all[B:]   # [B, T, Vocab]

        if self.use_contrastive:
            alpha = torch.sigmoid(self.log_alpha)
            logits_final = logits_pos - alpha * logits_neg
        else:
            logits_final = logits_pos

        return {
            "logits_final": logits_final,
            "logits_pos": logits_pos,
            "logits_neg": logits_neg,
            "hidden_states": hidden[:B],
        }

    def compute_ce_loss(
        self, logits: torch.Tensor, target_ids: torch.Tensor
    ) -> torch.Tensor:
        """Standard teacher-forcing cross-entropy loss."""
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = target_ids[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_targets.view(-1),
            ignore_index=self.pad_token_id,
        )

    @torch.no_grad()
    def generate(
        self,
        V_patch: torch.Tensor,
        k_target: torch.Tensor,
        k_confounder: torch.Tensor,
        bos_token_id: int = 101,
        eos_token_id: int = 102,
        max_length: int = 256,
        min_length: int = 30,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> Dict:
        """Autoregressive generation with contrastive decoding.

        Returns:
            Dict with "generated_ids" [B, L].
        """
        B = V_patch.shape[0]
        device = V_patch.device

        generated = torch.full((B, 1), bos_token_id, dtype=torch.long, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)

        # Pre-compute enriched memory (fixed per sample)
        mem_pos = self._enrich_memory(V_patch, k_target)      # [B, S, D]
        mem_neg = self._enrich_memory(V_patch, k_confounder)  # [B, S, D]

        for step in range(max_length - 1):
            T_cur = generated.shape[1]

            tgt = self.token_embedding(generated)
            tgt = tgt + self.positional_encoding[:, :T_cur, :]

            tgt_folded = torch.cat([tgt, tgt], dim=0)
            memory_folded = torch.cat([mem_pos, mem_neg], dim=0)
            caus_mask = self._causal_mask(T_cur, device)

            hidden = tgt_folded
            for layer in self.layers:
                hidden = layer(hidden, memory_folded, tgt_mask=caus_mask)

            hidden = self.final_norm(hidden)
            logits_all = self.lm_head(hidden)

            logits_pos = logits_all[:B]
            logits_neg = logits_all[B:]

            if self.use_contrastive:
                alpha = torch.sigmoid(self.log_alpha)
                next_logits = logits_pos[:, -1, :] - alpha * logits_neg[:, -1, :]
            else:
                next_logits = logits_pos[:, -1, :]

            # Temperature
            if temperature > 0 and temperature != 1.0:
                next_logits = next_logits / temperature

            # Sampling
            if do_sample:
                if top_k > 0:
                    topk_vals, _ = torch.topk(next_logits, top_k, dim=-1)
                    next_logits[next_logits < topk_vals[:, -1].unsqueeze(-1)] = float("-inf")
                if 0 < top_p < 1.0:
                    sorted_l, sorted_i = torch.sort(next_logits, descending=True, dim=-1)
                    cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    mask = cum > top_p
                    mask[:, 1:] = mask[:, :-1].clone()
                    mask[:, 0] = False
                    for b in range(B):
                        next_logits[b, sorted_i[b, mask[b]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            next_token[done] = self.pad_token_id
            generated = torch.cat([generated, next_token], dim=1)
            done |= (next_token.squeeze(-1) == eos_token_id)

            if done.all() and step >= min_length - 1:
                break

        return {"generated_ids": generated}
