"""Module C: Contrastive Decoder (CORE).

Implements batch-folding contrastive decoding for debiased medical report generation.

Key mechanisms:
1. Batch Folding: [B, T, D] -> [2B, T, D] (NEVER use loops)
2. Knowledge-enriched Cross-Attention: prepend k_target/k_confounder to memory
3. Logit-level contrastive subtraction: Logits_final = Logits_pos - alpha * Logits_neg
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class TransformerDecoderBlock(nn.Module):
    """A single standard Transformer decoder layer."""

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # Masked Self-Attention (causal)
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Cross-Attention (attends to visual + knowledge memory)
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def _sa_block(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Self-attention sub-layer."""
        attn_out, _ = self.self_attn(x, x, x, attn_mask=attn_mask)
        return self.norm1(x + self.dropout(attn_out))

    def _ca_block(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Cross-attention sub-layer."""
        attn_out, _ = self.cross_attn(x, memory, memory)
        return self.norm2(x + self.dropout(attn_out))

    def _ffn_block(self, x: torch.Tensor) -> torch.Tensor:
        """Feed-forward sub-layer."""
        return self.norm3(x + self.dropout(self.ffn(x)))

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            tgt:    [B, T, D] target sequence embeddings.
            memory: [B, S, D] cross-attention memory (visual + knowledge).
            tgt_mask: [T, T] causal mask for self-attention.

        Returns:
            [B, T, D] output.
        """
        if self.use_gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint
            def _forward(tgt, memory, tgt_mask):
                tgt = self._sa_block(tgt, tgt_mask)
                tgt = self._ca_block(tgt, memory)
                tgt = self._ffn_block(tgt)
                return tgt
            return checkpoint(_forward, tgt, memory, tgt_mask,
                              use_reentrant=False)
        else:
            tgt = self._sa_block(tgt, tgt_mask)
            tgt = self._ca_block(tgt, memory)
            tgt = self._ffn_block(tgt)
            return tgt


class ContrastiveDecoder(nn.Module):
    """
    Contrastive Decoder with Batch Folding.

    The decoder operates on [2B, T, D] where:
      - First B (pos): Cross-Attention memory enriched with k_target.
      - Second B (neg): Cross-Attention memory enriched with k_confounder.

    Final logits: logits_pos - alpha * logits_neg.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        alpha: float = 0.5,
        pad_token_id: int = 0,
        use_contrastive: bool = True,
        use_gradient_checkpointing: bool = False,
        knowledge_dim: int = 768,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_contrastive = use_contrastive

        # Learnable alpha — starts at sigmoid(0) = 0.5. A non-negligible
        # contrastive signal is needed from the start to provide gradient
        # to vision_proj in Module B; otherwise KB retrieval never learns.
        self.log_alpha = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5

        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)

        # Learned positional encoding
        self.positional_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * 0.02
        )

        # Decoder layers
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderBlock(
                d_model, nhead, dim_feedforward, dropout,
                use_gradient_checkpointing=use_gradient_checkpointing
            )
            for _ in range(num_layers)
        ])

        # Knowledge vector projections (for enriching cross-attn memory)
        self.knowledge_proj = nn.Linear(knowledge_dim, d_model)

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)

        # LM head
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Initialize LM head bias with token frequency (small init)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        nn.init.zeros_(self.lm_head.bias)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create causal mask for self-attention. [T, T], True = masked."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.bool()

    def _enrich_memory(
        self,
        V_patch: torch.Tensor,
        knowledge: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add knowledge vector as a bias to EVERY visual patch token.

        This ensures knowledge influences all cross-attention operations,
        rather than being a single token that gets ignored among 49 patches.

        Args:
            V_patch:    [B, S_v, D] visual patch features.
            knowledge:  [B, D] knowledge vector (k_target or k_confounder).

        Returns:
            [B, S_v, D] knowledge-biased visual memory.
        """
        k_proj = self.knowledge_proj(knowledge).unsqueeze(1)  # [B, 1, D]
        return V_patch + k_proj  # broadcast: [B, S_v, D] + [B, 1, D]

    def forward(
        self,
        input_ids: torch.Tensor,
        V_patch: torch.Tensor,
        k_target: torch.Tensor,
        k_confounder: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids:    [B, T] token IDs (teacher forcing: shifted right).
            V_patch:      [B, S_v, D_v] visual patch features from Module A.
            k_target:     [B, D_k] positive knowledge from Module B.
            k_confounder: [B, D_k] negative knowledge from Module B.

        Returns:
            Dict with:
              - "logits_final": [B, T, vocab_size] contrastive logits.
              - "logits_pos":   [B, T, vocab_size] positive path logits.
              - "logits_neg":   [B, T, vocab_size] negative path logits.
              - "hidden_states": [B, T, d_model] hidden from pos path.
        """
        B, T = input_ids.shape

        # Step 1: Token embeddings + positional encoding
        tgt = self.token_embedding(input_ids)  # [B, T, D]
        tgt = tgt + self.positional_encoding[:, :T, :]

        # Step 2: Batch Folding — [B, T, D] → [2B, T, D]
        tgt_folded = torch.cat([tgt, tgt], dim=0)  # [2B, T, D]

        # Step 3: Knowledge-enriched Cross-Attention Memory
        # First half (pos): enrich V_patch with k_target
        # Second half (neg): enrich V_patch with k_confounder
        mem_pos = self._enrich_memory(V_patch, k_target)         # [B, 1+S_v, D]
        mem_neg = self._enrich_memory(V_patch, k_confounder)     # [B, 1+S_v, D]
        memory_enriched = torch.cat([mem_pos, mem_neg], dim=0)   # [2B, 1+S_v, D]

        # Step 4: Causal self-attention mask
        causal_mask = self._generate_causal_mask(T, tgt_folded.device)
        # MultiheadAttention expects [T, T] bool mask

        # Step 5: Pass through decoder layers
        hidden = tgt_folded  # [2B, T, D]
        for layer in self.decoder_layers:
            hidden = layer(hidden, memory_enriched, tgt_mask=causal_mask)

        hidden = self.final_norm(hidden)  # [2B, T, D]

        # Step 6: LM head → Logits
        logits_all = self.lm_head(hidden)  # [2B, T, Vocab]

        # Step 7: Split and contrast
        # logits_pos = logits_all[:B]   # [B, T, Vocab]
        # logits_neg = logits_all[B:]   # [B, T, Vocab]

        # alpha = torch.sigmoid(self.log_alpha)
        # if self.use_contrastive:
        #     logits_final = logits_pos - alpha * logits_neg
        # else:
        #     logits_final = logits_pos  # Ablation: no contrastive subtraction

        # Step 7: Split and contrast
        logits_pos = logits_all[:B]   # [B, T, Vocab]
        logits_neg = logits_all[B:]   # [B, T, Vocab]

        alpha = torch.sigmoid(self.log_alpha)
        if self.use_contrastive:
            # 修复一：通过自适应阈值动态识别并保护基础语法词汇
            # 如果某 Token 在正向和反向路径中都具有极高置信度，判定为基础语法结构，降低扣分惩罚
            pos_probs = F.softmax(logits_pos, dim=-1)
            neg_probs = F.softmax(logits_neg, dim=-1)
            grammar_mask = (pos_probs > 0.1) & (neg_probs > 0.1)
            
            # 修复二：构建候选词白名单（截断长尾负数反转）
            # 仅允许正向模型预测排名前 Top-K (如 50) 的词汇参与逻辑值重塑
            topk_vals, _ = torch.topk(logits_pos, k=50, dim=-1)
            min_topk = topk_vals[:, :, -1].unsqueeze(-1) # 获取第 50 名的最低分数线
            candidate_mask = logits_pos >= min_topk

            # 执行受控相减：仅对有效候选词施加惩罚，且对语法词实行豁免/削弱
            effective_alpha = alpha * (~grammar_mask).float() # 语法词处 alpha 归零或减半
            adjusted_logits = logits_pos - effective_alpha * logits_neg
            
            # 对非候选词强行施加负无穷掩码，彻底封死乱码上位通道
            logits_final = torch.where(
                candidate_mask, 
                adjusted_logits, 
                torch.full_like(logits_pos, -float('inf'))
            )
        else:
            logits_final = logits_pos  # Ablation: no contrastive subtraction

        return {
            "logits_final": logits_final,   # [B, T, Vocab]
            "logits_pos": logits_pos,       # [B, T, Vocab]
            "logits_neg": logits_neg,       # [B, T, Vocab]
            "hidden_states": hidden[:B],    # [B, T, D]
        }

    def compute_ce_loss(
        self,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Standard cross-entropy loss (teacher forcing).

        logits[:, :-1] predicts target_ids[:, 1:].
        """
        shift_logits = logits[:, :-1, :].contiguous()      # [B, T-1, V]
        shift_targets = target_ids[:, 1:].contiguous()     # [B, T-1]

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_targets.view(-1),
            ignore_index=self.pad_token_id,
        )
        return loss

    def _prepare_generation_input(
        self,
        input_ids: torch.Tensor,
        V_patch: torch.Tensor,
        k_target: torch.Tensor,
        k_confounder: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare folded inputs for generation (single step)."""
        B, T = input_ids.shape

        tgt = self.token_embedding(input_ids)
        tgt = tgt + self.positional_encoding[:, :T, :]

        tgt_folded = torch.cat([tgt, tgt], dim=0)

        mem_pos = self._enrich_memory(V_patch, k_target)
        mem_neg = self._enrich_memory(V_patch, k_confounder)
        memory_enriched = torch.cat([mem_pos, mem_neg], dim=0)

        causal_mask = self._generate_causal_mask(T, tgt_folded.device)

        return tgt_folded, memory_enriched, causal_mask

    def decode_step(
        self,
        tgt_folded: torch.Tensor,
        memory_enriched: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run all decoder layers in one step. Returns [2B, T, D]."""
        hidden = tgt_folded
        for layer in self.decoder_layers:
            hidden = layer(hidden, memory_enriched, tgt_mask=causal_mask)
        hidden = self.final_norm(hidden)
        logits_all = self.lm_head(hidden)
        B_half = logits_all.shape[0] // 2
        logits_pos = logits_all[:B_half]
        logits_neg = logits_all[B_half:]

        alpha = torch.sigmoid(self.log_alpha)
        if self.use_contrastive:
            return logits_pos - alpha * logits_neg
        return logits_pos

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
        return_log_probs: bool = False,
    ) -> Dict:
        """
        Autoregressive greedy/beam search generation.

        Returns:
            Dict with:
              - "generated_ids": [B, L] generated token IDs (with BOS).
              - "log_probs": [B, L] (only if return_log_probs=True).
        """
        B = V_patch.shape[0]
        device = V_patch.device

        # Start with BOS token
        generated = torch.full((B, 1), bos_token_id, dtype=torch.long, device=device)

        done = torch.zeros(B, dtype=torch.bool, device=device)
        log_probs_list = [] if return_log_probs else None

        for step in range(max_length - 1):
            T = generated.shape[1]

            # Build causal mask for current sequence
            causal_mask = self._generate_causal_mask(T, device)

            # Token embeddings
            tgt = self.token_embedding(generated)
            tgt = tgt + self.positional_encoding[:, :T, :]

            # Batch folding
            tgt_folded = torch.cat([tgt, tgt], dim=0)

            # Knowledge-enriched memory
            mem_pos = self._enrich_memory(V_patch, k_target)
            mem_neg = self._enrich_memory(V_patch, k_confounder)
            memory_enriched = torch.cat([mem_pos, mem_neg], dim=0)

            # Forward through decoder
            logits = self.decode_step(tgt_folded, memory_enriched, causal_mask)
            # logits: [B, T, Vocab]

            # Take the last step's logits
            next_logits = logits[:, -1, :]  # [B, Vocab]

            # Clamp logits to prevent NaN/Inf from RL instability
            if torch.isnan(next_logits).any() or torch.isinf(next_logits).any():
                next_logits = torch.nan_to_num(next_logits, nan=0.0, posinf=10.0, neginf=-10.0)
            next_logits = next_logits.clamp(-50.0, 50.0)

            # Apply temperature
            if temperature > 0 and temperature != 1.0:
                next_logits = next_logits / temperature

            # Sampling or greedy
            if do_sample:
                if top_k > 0:
                    topk_vals, _ = torch.topk(next_logits, top_k, dim=-1)
                    min_topk = topk_vals[:, -1].unsqueeze(-1)
                    next_logits[next_logits < min_topk] = float("-inf")

                if top_p > 0 and top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(next_logits, descending=True, dim=-1)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_mask = cum_probs > top_p
                    sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
                    sorted_mask[:, 0] = False
                    for b in range(B):
                        next_logits[b, sorted_idx[b, sorted_mask[b]]] = float("-inf")

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            if return_log_probs:
                probs = F.log_softmax(next_logits, dim=-1)
                log_probs_list.append(
                    probs.gather(-1, next_token).squeeze(-1)
                )

            # Set EOS positions to PAD
            next_token[done] = self.pad_token_id
            generated = torch.cat([generated, next_token], dim=1)

            done |= (next_token.squeeze(-1) == eos_token_id)
            if done.all() and step >= min_length - 1:
                break

        result = {"generated_ids": generated}

        if return_log_probs:
            result["log_probs"] = torch.stack(log_probs_list, dim=1)

        return result
