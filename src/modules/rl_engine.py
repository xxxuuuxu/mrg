"""Module D: De-biasing RL Engine with GRPO.

Group Relative Policy Optimization (GRPO) for medical report debiasing.
No critic/value network needed — uses group-relative advantage.

Hybrid Reward:
  R = w1 * R_IPW + w2 * R_causal + w3 * CIDEr - KL_Penalty
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional
import numpy as np


class HybridReward:
    """Computes the hybrid reward for GRPO training.

    R = w1 * R_IPW + w2 * R_causal + w3 * CIDEr - KL_Penalty
    """

    def __init__(
        self,
        chexbert_wrapper,
        ipw_weights: np.ndarray,
        w1: float = 1.0,
        w2: float = 0.5,
        w3: float = 0.5,
        kl_coef: float = 0.01,
        max_ipw: float = 10.0,
    ):
        self.chexbert = chexbert_wrapper
        self.ipw_weights = ipw_weights  # [14] inverse propensity vector
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.kl_coef = kl_coef
        self.max_ipw = max_ipw

    def compute(
        self,
        generated_texts: List[str],
        ref_cider_scores: Optional[np.ndarray] = None,
    ) -> Dict:
        """Compute hybrid reward for a batch of generated reports.

        Args:
            generated_texts: List of generated report strings.
            ref_cider_scores: Reference CIDEr scores (placeholder until CIDEr is wired).

        Returns:
            Dict with total_rewards [B], R_ipw [B], R_causal [B], R_cider [B], KL penalty.
        """
        B = len(generated_texts)

        # R1: IPW Reward via CheXbert
        labels = self.chexbert.extract_labels(generated_texts, batch_size=B)
        # Clip to prevent exploding
        clipped_weights = np.clip(self.ipw_weights, 0, self.max_ipw)
        R_ipw = (labels * clipped_weights[np.newaxis, :]).sum(axis=-1) / labels.shape[-1]
        R_ipw = torch.tensor(R_ipw, dtype=torch.float32)

        # R2: Causal reward (placeholder — computed during generation)
        # Set by GRPO engine during the generation step
        R_causal = torch.zeros(B)

        # R3: CIDEr (placeholder until full CIDEr scorer is wired)
        R_cider = torch.zeros(B)

        # Combined
        total = self.w1 * R_ipw + self.w2 * R_causal + self.w3 * R_cider

        return {
            "total_rewards": total,
            "R_ipw": R_ipw,
            "R_causal": R_cider,  # Will be overwritten by GRPO engine
            "R_cider": R_cider,
        }


class GRPOEngine:
    """
    Group Relative Policy Optimization engine.

    Samples N completions per prompt, computes group-relative advantages,
    and optimizes with a clipped surrogate objective. No critic required.
    """

    def __init__(
        self,
        tokenizer,
        chexbert_wrapper,
        ipw_weights: np.ndarray,
        num_samples: int = 4,
        eps_clip: float = 0.2,
        w1: float = 1.0,
        w2: float = 0.5,
        w3: float = 0.5,
        kl_coef: float = 0.01,
        device: str = "cuda",
    ):
        self.tokenizer = tokenizer
        self.reward_fn = HybridReward(
            chexbert_wrapper=chexbert_wrapper,
            ipw_weights=ipw_weights,
            w1=w1, w2=w2, w3=w3,
            kl_coef=kl_coef,
        )
        self.num_samples = num_samples
        self.eps_clip = eps_clip
        self.device = device

    def grpo_step(self, model, batch: Dict) -> torch.Tensor:
        """
        Perform one GRPO update step.

        1. Sample N completions from current policy for each prompt.
        2. Compute rewards for all completions.
        3. Compute group-relative advantages.
        4. Return policy gradient loss.

        Args:
            model: CausalCFG model.
            batch: Dict with "images", "input_ids", "report_texts".

        Returns:
            pg_loss: Scalar policy gradient loss.
        """
        images = batch["images"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        B = images.shape[0]

        # 1. Sample N completions per prompt
        all_generated = []
        all_log_probs = []

        for _ in range(self.num_samples):
            gen_out = model.generate(
                images=images,
                max_length=256,
                min_length=30,
                temperature=0.8,
                do_sample=True,
            )
            generated_ids = gen_out["generated_ids"]  # [B, L]
            all_generated.append(generated_ids)

            # Get log probabilities under current policy
            # Shape [B, T, Vocab] -> [B, T] per-token log probs
            with torch.no_grad():
                outputs = model(images, generated_ids)
                log_probs = F.log_softmax(outputs["logits_final"], dim=-1)
                token_log_probs = log_probs.gather(
                    -1, generated_ids.unsqueeze(-1)
                ).squeeze(-1)  # [B, T]
                all_log_probs.append(token_log_probs)

        # Stack: [N, B, T] for generated_ids, [N, B, T] for log_probs
        # Reshape to [B*N, T]
        all_generated = torch.cat(all_generated, dim=0)  # [B*N, T]
        all_old_log_probs = torch.cat(all_log_probs, dim=0)  # [B*N, T]

        # 2. Decode and compute rewards
        gen_texts = []
        for i in range(all_generated.shape[0]):
            ids = all_generated[i].tolist()
            # Remove special tokens
            clean_ids = [
                tid for tid in ids
                if tid not in (self.tokenizer.pad_token_id, 0, 101, 102)
            ]
            text = self.tokenizer.decode(clean_ids, skip_special_tokens=True)
            gen_texts.append(text.strip())

        reward_outputs = self.reward_fn.compute(gen_texts)
        rewards = reward_outputs["total_rewards"].to(self.device)  # [B*N]

        # 3. Group-relative advantages
        rewards = rewards.view(self.num_samples, B)  # [N, B]
        mean_r = rewards.mean(dim=0)  # [B]
        std_r = rewards.std(dim=0) + 1e-8  # [B]
        advantages = (rewards - mean_r.unsqueeze(0)) / std_r.unsqueeze(0)  # [N, B]
        advantages = advantages.view(B * self.num_samples)  # [B*N]

        # 4. Recompute log_probs under current policy for the generated tokens
        # (Need to do this for each sample individually or batched)
        current_log_probs_list = []
        for i in range(B * self.num_samples):
            gen_ids = all_generated[i:i+1]  # [1, T]
            img_i = images[i % B:i % B + 1]  # [1, N_views, 3, H, W]
            with torch.no_grad() if not model.training else torch.enable_grad():
                outputs = model(img_i, gen_ids)
            log_probs = F.log_softmax(outputs["logits_final"], dim=-1)
            token_lp = log_probs.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
            current_log_probs_list.append(token_lp)

        current_log_probs = torch.cat(current_log_probs_list, dim=0)  # [B*N, T]

        # Compute ratio and loss
        old_sum = all_old_log_probs.sum(dim=-1)  # [B*N]
        new_sum = current_log_probs.sum(dim=-1)  # [B*N]
        ratio = torch.exp(new_sum - old_sum)  # [B*N]

        # Clipped surrogate loss
        pg_loss = -torch.min(
            ratio * advantages,
            torch.clamp(ratio, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * advantages,
        ).mean()

        # KL penalty (approximate)
        kl_penalty = ((ratio - 1.0) ** 2).mean()
        pg_loss = pg_loss + 0.01 * kl_penalty

        return pg_loss
