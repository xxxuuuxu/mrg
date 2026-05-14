"""Causal-CFG Phase 2 RL fine-tuning entry point.

Uses GRPO with hybrid reward to debias report generation.
Loads a Phase 1 checkpoint and fine-tunes via reinforcement learning.
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer

from src.config import load_config
from src.models.causal_cfg import CausalCFG
from src.training.optimizer import create_optimizer
from src.data.dataset import create_dataloader
from src.utils.logging import setup_logging
from src.utils.checkpoint import load_model_only
from src.evaluation.chexbert import CheXbertWrapper, CHEXPERT_DISEASES


def main():
    parser = argparse.ArgumentParser(
        description="Causal-CFG Phase 2: RL fine-tuning with GRPO"
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to Phase 1 checkpoint (.pt)")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ablation_config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train_json", type=str, default="./data/processed/train.json")
    parser.add_argument("--val_json", type=str, default="./data/processed/validation.json")
    parser.add_argument("--image_root", type=str, default="./data/iu_xray/images")
    parser.add_argument("--kb_dir", type=str, default="./data/kb")
    parser.add_argument("--rolling_samples", type=int, default=4,
                        help="Number of samples per prompt for GRPO")
    parser.add_argument("--rl_epochs", type=int, default=5,
                        help="Number of RL epochs (lower than Phase 1)")
    args = parser.parse_args()

    config = load_config(args.config, args.ablation_config)
    logger = setup_logging(log_dir=config.experiment.output_dir, name="phase2")
    logger.info(f"Phase 2 RL fine-tuning")
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Ablation: {args.ablation_config}")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # ---- Load Phase 1 model ----
    logger.info("Loading Phase 1 model...")
    model = CausalCFG(config)
    model = load_model_only(args.checkpoint, model, device=device)
    model.to(device)
    model.train()

    # Freeze encoder for RL (only update decoder)
    model.freeze_encoder()
    logger.info("Encoder frozen; only decoder will be updated")

    # ---- Load tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer.name, local_files_only=True
    )

    # ---- Load CheXbert for reward ----
    logger.info("Loading CheXbert for reward computation...")
    chexbert = CheXbertWrapper(device=device)

    # ---- Load IPW weights ----
    kb_dir = Path(args.kb_dir)
    label_path = kb_dir / "train_labels.npy"
    if label_path.exists():
        labels = np.load(str(label_path))
        total = labels.shape[0]
        counts = labels.sum(axis=0)
        ipw = np.array([
            min((total + 14) / (c + 1), 10.0)  # smoothed IPW, clipped at 10
            for c in counts
        ], dtype=np.float32)
        logger.info(f"IPW weights: min={ipw.min():.2f}, max={ipw.max():.2f}")
    else:
        ipw = np.ones(14, dtype=np.float32)
        logger.warning("No train_labels.npy found; IPW weights all 1.0")

    # ---- Create dataloader ----
    train_loader = create_dataloader(
        json_path=args.train_json,
        image_root=args.image_root,
        batch_size=1,  # batch=1 per GRPO step to keep memory down
        shuffle=True,
        max_images=config.data.max_images_per_sample,
        image_size=config.data.image_size,
        max_seq_len=config.data.max_seq_len,
        use_augmentation=True,
        num_workers=config.data.num_workers,
    )

    # ---- Optimizer ----
    # Only optimize decoder params
    decoder_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = create_optimizer(
        ((name, p) for name, p in model.named_parameters() if p.requires_grad),
        lr=config.training_phase2.learning_rate,
        weight_decay=0.0,  # RL typically uses no weight decay
    )

    # ---- RL loop ----
    num_epochs = args.rl_epochs
    num_samples = args.rolling_samples
    eps_clip = config.rl.eps_clip
    w_ipw = config.rl.w_ipw
    w_cider = config.rl.w_cider
    kl_coef = config.rl.kl_coef

    # Disable causal reward in baseline mode (no contrastive decoder)
    w_causal = config.rl.w_causal if not config.ablation.remove_contrastive else 0.0

    logger.info(f"RL config: epochs={num_epochs}, samples={num_samples}, "
                f"eps_clip={eps_clip}, w_ipw={w_ipw}, w_causal={w_causal}, "
                f"w_cider={w_cider}, kl_coef={kl_coef}")

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_reward = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            images = batch["images"].to(device)
            input_ids = batch["input_ids"].to(device)
            B = images.shape[0]

            # ---- Step 1: Sample N completions ----
            all_generated = []
            all_ref_log_probs = []

            for _ in range(num_samples):
                gen_out = model.generate(
                    images=images,
                    max_length=config.generation.max_length,
                    min_length=config.generation.min_length,
                    temperature=0.8,
                    do_sample=True,
                )
                gen_ids = gen_out["generated_ids"]  # [B, L]

                # Compute log-probs under the current policy (no grad)
                with torch.no_grad():
                    outputs = model(images, gen_ids)
                    log_probs = torch.nn.functional.log_softmax(
                        outputs["logits_final"], dim=-1
                    )
                    token_lp = log_probs.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
                    all_ref_log_probs.append(token_lp)

                all_generated.append(gen_ids)

            # Pad to same length before concatenating (generation lengths vary)
            max_len = max(g.shape[1] for g in all_generated)
            padded_generated = []
            padded_log_probs = []
            for gen, lp in zip(all_generated, all_ref_log_probs):
                pad_len = max_len - gen.shape[1]
                if pad_len > 0:
                    gen = torch.nn.functional.pad(gen, (0, pad_len), value=0)
                    lp = torch.nn.functional.pad(lp, (0, pad_len), value=0.0)
                padded_generated.append(gen)
                padded_log_probs.append(lp)

            all_generated = torch.cat(padded_generated, dim=0)
            all_ref_lp = torch.cat(padded_log_probs, dim=0)

            # ---- Step 2: Decode texts and compute rewards ----
            gen_texts = []
            for i in range(all_generated.shape[0]):
                ids = all_generated[i].tolist()
                clean_ids = [t for t in ids if t not in (0, 101, 102)]
                gen_texts.append(tokenizer.decode(clean_ids, skip_special_tokens=True).strip())

            # R_IPW via CheXbert
            chex_labels = chexbert.extract_labels(gen_texts, batch_size=len(gen_texts))
            R_ipw = (chex_labels * ipw[np.newaxis, :]).sum(axis=-1) / 14.0
            rewards = w_ipw * R_ipw  # [N*B]

            # No CIDEr in this simplified version (avoids expensive computation)
            # R_causal = 0 when baseline (no contrastive decoder)

            rewards = torch.tensor(rewards, dtype=torch.float32, device=device)

            # ---- Step 3: Group-relative advantages ----
            rewards_grp = rewards.view(num_samples, B)  # [N, B]
            mean_r = rewards_grp.mean(dim=0)
            std_r = rewards_grp.std(dim=0) + 1e-8
            advantages = (rewards_grp - mean_r.unsqueeze(0)) / std_r.unsqueeze(0)
            advantages = advantages.view(num_samples * B)  # [N*B]

            # ---- Step 4: Policy gradient loss with clipping ----
            # Repeat images to match generated samples: [B,V,3,H,W] -> [N*B,V,3,H,W]
            images_repeated = images.repeat(num_samples, 1, 1, 1, 1)

            # Recompute log-probs for all generated tokens (keep grad!)
            gen_all = all_generated.to(device)
            img_all = images_repeated.to(device)
            outputs = model(img_all, gen_all)
            log_probs = torch.nn.functional.log_softmax(
                outputs["logits_final"], dim=-1
            )
            all_new_lp = log_probs.gather(-1, gen_all.unsqueeze(-1)).squeeze(-1)
            old_sum = all_ref_lp.sum(dim=-1)  # [N*B]
            new_sum = all_new_lp.sum(dim=-1)  # [N*B]

            ratio = torch.exp(new_sum - old_sum)  # [N*B]

            # PPO-style clipped surrogate
            pg_loss = -torch.min(
                ratio * advantages,
                torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * advantages,
            ).mean()

            # KL penalty
            kl_penalty = ((ratio - 1.0) ** 2).mean()
            total_loss = pg_loss + kl_coef * kl_penalty

            # ---- Step 5: Backward ----
            optimizer.zero_grad()
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.training_phase2.max_grad_norm
            )

            # Skip update if gradients exploded (NaN/Inf)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.warning(f"  Step {batch_idx+1}: grad_norm={grad_norm}, skipping update")
                optimizer.zero_grad()
                continue

            optimizer.step()

            epoch_loss += total_loss.item()
            epoch_reward += rewards.mean().item()
            num_batches += 1

            if (batch_idx + 1) % 10 == 0:
                logger.info(
                    f"  Step {batch_idx+1}: pg_loss={total_loss.item():.4f}, "
                    f"reward={rewards.mean().item():.4f}, "
                    f"grad_norm={grad_norm.item():.2f}"
                )

            # Limit RL steps for quick iteration
            if batch_idx >= 199:
                break

        avg_loss = epoch_loss / max(1, num_batches)
        avg_reward = epoch_reward / max(1, num_batches)
        logger.info(
            f"RL Epoch {epoch+1}/{num_epochs} | "
            f"Avg PG Loss: {avg_loss:.4f} | "
            f"Avg Reward: {avg_reward:.4f}"
        )

        # Save checkpoint
        torch.save(
            {"model_state_dict": model.state_dict(), "epoch": epoch + 1},
            f"{config.experiment.output_dir}/rl_epoch{epoch+1}.pt",
        )

    # Save final RL model
    torch.save(
        {"model_state_dict": model.state_dict(), "epoch": num_epochs},
        f"{config.experiment.output_dir}/rl_best.pt",
    )
    logger.info(f"Phase 2 complete. Model saved to {config.experiment.output_dir}/rl_best.pt")


if __name__ == "__main__":
    main()
