"""Causal-CFG v2 — R2Gen Training Entry Point.

Based on HANDOFF_R2GEN.md Phase 1-3:
  - ResNet-101 visual encoder + disease classifier
  - Learnable KB (random orthogonal init, no triplets file needed)
  - 3-layer Transformer Decoder with contrastive batch folding

Supports MIMIC-CXR and IU X-Ray datasets.
"""

import argparse
import torch
from pathlib import Path

from src.config import load_config, Config
from src.models.r2gen_cfg import R2GenCausalCFG
from src.training.trainer import Trainer
from src.training.optimizer import create_optimizer, create_scheduler
from src.data.dataset import create_dataloader, create_mimic_dataloader
from src.utils.logging import setup_logging, get_logger
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Train Causal-CFG v2 (R2Gen-based, Phase 1)"
    )
    parser.add_argument("--config", type=str, default="configs/r2gen_mimic.yaml")
    parser.add_argument("--ablation_config", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dataset", type=str, default="mimic_cxr",
                        choices=["iu_xray", "mimic_cxr"])

    # IU X-Ray args
    parser.add_argument("--train_json", type=str, default="./data/processed/train.json")
    parser.add_argument("--val_json", type=str, default="./data/processed/validation.json")
    parser.add_argument("--image_root", type=str, default="./data/iu_xray/images")

    # MIMIC-CXR args
    parser.add_argument("--mimic_json", type=str,
                        default="./data/mimic_cxr/mimic_ammrg_annotation.json")
    parser.add_argument("--mimic_image_root", type=str,
                        default="/root/autodl-tmp/physionet.org/files/mimic-cxr-jpg/2.0.0/images300")
    parser.add_argument("--mimic_split", type=str, default="train",
                        help="MIMIC split: train/val/test")
    args = parser.parse_args()

    config = load_config(args.config, args.ablation_config)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    logger = setup_logging(
        log_dir=config.experiment.output_dir,
        name=config.experiment.name,
    )
    logger.info(f"Causal-CFG v2 (R2Gen) | Dataset: {args.dataset}")
    logger.info(f"Config: {args.config}")
    if args.ablation_config:
        logger.info(f"Ablation: {args.ablation_config} → {config.ablation}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer.name, local_files_only=True
    )

    # ── Dataloaders ──
    if args.dataset == "mimic_cxr":
        logger.info(f"MIMIC-CXR: {args.mimic_json} (split={args.mimic_split})")

        train_loader = create_mimic_dataloader(
            json_path=args.mimic_json,
            image_root=args.mimic_image_root,
            batch_size=config.training_phase1.batch_size,
            shuffle=True,
            max_images=1,
            image_size=config.data.image_size,
            max_seq_len=config.data.max_seq_len,
            use_augmentation=True,
            num_workers=config.data.num_workers,
            tokenizer=tokenizer,
            split=args.mimic_split,
        )
        val_loader = create_mimic_dataloader(
            json_path=args.mimic_json,
            image_root=args.mimic_image_root,
            batch_size=config.training_phase1.batch_size,
            shuffle=False,
            max_images=1,
            image_size=config.data.image_size,
            max_seq_len=config.data.max_seq_len,
            use_augmentation=False,
            num_workers=config.data.num_workers,
            tokenizer=tokenizer,
            split="val",
        )
        logger.info(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")
    else:
        train_loader = create_dataloader(
            json_path=args.train_json,
            image_root=args.image_root,
            batch_size=config.training_phase1.batch_size,
            shuffle=True,
            max_images=config.data.max_images_per_sample,
            image_size=config.data.image_size,
            max_seq_len=config.data.max_seq_len,
            use_augmentation=True,
            num_workers=config.data.num_workers,
        )
        val_loader = None
        if Path(args.val_json).exists():
            val_loader = create_dataloader(
                json_path=args.val_json,
                image_root=args.image_root,
                batch_size=config.training_phase1.batch_size,
                shuffle=False,
                max_images=config.data.max_images_per_sample,
                image_size=config.data.image_size,
                max_seq_len=config.data.max_seq_len,
                use_augmentation=False,
                num_workers=config.data.num_workers,
            )

    # ── Model ──
    logger.info("Building R2GenCausalCFG model...")
    model = R2GenCausalCFG(config)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Params: {n_params:,} total | {n_trainable:,} trainable")

    # Log KB diversity at init (should be near 0)
    if model.kb is not None:
        div = model.kb.diversity_score()
        logger.info(f"KB initial diversity (mean off-diag cos sim): {div:.6f} "
                     f"{'OK' if div < 0.1 else 'WARNING: vectors not separable!'}")

    # ── Optimizer & Scheduler ──
    total_steps = (
        config.training_phase1.num_epochs
        * len(train_loader)
        // config.training_phase1.gradient_accumulation_steps
    )
    optimizer = create_optimizer(
        model.named_parameters(),
        lr=config.training_phase1.learning_rate,
        weight_decay=config.training_phase1.weight_decay,
        betas=(config.training_phase1.adam_beta1, config.training_phase1.adam_beta2),
        eps=config.training_phase1.adam_epsilon,
    )
    scheduler = create_scheduler(
        optimizer,
        num_training_steps=total_steps,
        warmup_steps=config.training_phase1.warmup_steps,
        scheduler_type=config.training_phase1.lr_scheduler,
    )

    # ── Train ──
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
        logger=logger,
        tokenizer=tokenizer,
    )
    logger.info(f"Phase 1: {config.training_phase1.num_epochs} epochs, "
                f"~{total_steps} steps, "
                f"batch={config.training_phase1.batch_size}, "
                f"accum={config.training_phase1.gradient_accumulation_steps}")

    trainer.train_phase1(train_loader=train_loader, val_loader=val_loader)
    logger.info("Phase 1 complete.")

    # ── Test evaluation ──
    if args.dataset == "mimic_cxr":
        logger.info(f"\n{'='*50}\nRunning test evaluation...")
        test_loader = create_mimic_dataloader(
            json_path=args.mimic_json,
            image_root=args.mimic_image_root,
            batch_size=config.training_phase1.batch_size,
            shuffle=False,
            max_images=1,
            image_size=config.data.image_size,
            max_seq_len=config.data.max_seq_len,
            use_augmentation=False,
            num_workers=config.data.num_workers,
            tokenizer=tokenizer,
            split="test",
        )
        logger.info(f"Test samples: {len(test_loader.dataset)}")

        model.eval()
        test_loss = trainer._run_epoch(test_loader, accumulation_steps=1, is_training=False)
        test_metrics = trainer._eval_epoch_metrics(test_loader, max_samples=200)

        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test BLEU-4: {test_metrics.get('bleu_4', 0):.4f}  |  "
                     f"ROUGE-L: {test_metrics.get('rouge_l', 0):.4f}  |  "
                     f"Clin-F1: {test_metrics.get('clinical_f1', 0):.4f}")

        # KB diversity after training
        if model.kb is not None:
            div = model.kb.diversity_score()
            logger.info(f"KB final diversity: {div:.6f} "
                         f"{'HEALTHY' if div < 0.3 else 'WARNING: potential collapse'}")

    logger.info(f"Best val loss: {trainer.best_val_loss:.4f}")
    logger.info(f"Outputs: {config.experiment.output_dir}")


if __name__ == "__main__":
    main()
