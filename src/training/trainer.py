"""Training loop for Causal-CFG (Phase 1: supervised, Phase 2: RL)."""

import os
import math
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Optional

from src.config import Config
from src.utils.logging import get_logger
from src.utils.checkpoint import save_checkpoint


class Trainer:
    """Trainer for Causal-CFG model, supporting Phase 1 and Phase 2."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
        config: Config,
        device: str = "cuda",
        logger=None,
        tokenizer=None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.logger = logger or get_logger()
        self.tokenizer = tokenizer

        # Phase 1 config
        self.p1 = config.training_phase1
        self.mixed_precision = self.p1.mixed_precision in ("fp16", "bf16")
        self.amp_dtype = torch.bfloat16 if self.p1.mixed_precision == "bf16" else torch.float16
        self.use_scaler = self.p1.mixed_precision == "fp16"  # fp16 needs GradScaler; bf16 does not
        if self.use_scaler and device == "cuda":
            self.scaler = torch.amp.GradScaler()
        else:
            self.scaler = None

        # Metrics tracking
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")

        # Output directory
        self.output_dir = Path(config.experiment.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train_phase1(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: Optional[int] = None,
    ) -> None:
        """Phase 1: Supervised pre-training with teacher forcing."""
        num_epochs = num_epochs or self.p1.num_epochs
        accumulation_steps = self.p1.gradient_accumulation_steps

        # Freeze encoder for initial epochs if configured
        freeze_until = self.config.encoder.freeze_after_epoch
        if freeze_until > 0:
            self.model.encoder.freeze_backbone()
            self.logger.info(f"Encoder frozen for first {freeze_until} epochs")

        self.logger.info(f"Phase 1: {num_epochs} epochs, "
                         f"batch_size={self.p1.batch_size}, "
                         f"accumulation={accumulation_steps}, "
                         f"effective_batch={self.p1.batch_size * accumulation_steps}")

        for epoch in range(num_epochs):
            self.current_epoch = epoch

            # Unfreeze encoder after freeze_after_epoch
            if freeze_until > 0 and epoch == freeze_until:
                self.model.encoder.unfreeze_backbone()
                self.logger.info(f"Encoder unfrozen at epoch {epoch}")

            # Training
            self.model.train()
            train_loss = self._run_epoch(train_loader, accumulation_steps, is_training=True)

            # Validation
            val_loss = None
            val_metrics = {}
            if val_loader is not None:
                val_loss = self._run_epoch(val_loader, accumulation_steps=1, is_training=False)
                # Quick generation metrics on a small subset (first 32 samples)
                if self.tokenizer is not None and (epoch + 1) % 1 == 0:
                    val_metrics = self._eval_epoch_metrics(val_loader, max_samples=32)
                self.logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )
                if val_metrics:
                    self.logger.info(
                        f"  Metrics: BLEU-4={val_metrics.get('bleu_4', 0):.4f} | "
                        f"ROUGE-L={val_metrics.get('rouge_l', 0):.4f} | "
                        f"Clin-F1={val_metrics.get('clinical_f1', 0):.4f}"
                    )
            else:
                self.logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )

            # Checkpoint: save every epoch, with best tracking
            is_best = False
            if val_loss is not None and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                is_best = True

            # Per-epoch checkpoint
            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch + 1,
                global_step=self.global_step,
                best_metric=self.best_val_loss,
                output_dir=str(self.output_dir),
                name="checkpoint",
                is_best=is_best,
            )

    def _run_epoch(
        self,
        loader: DataLoader,
        accumulation_steps: int,
        is_training: bool = True,
    ) -> float:
        """Run one epoch of training or validation."""
        total_loss = 0.0
        total_batches = 0

        if is_training:
            self.optimizer.zero_grad()

        desc = "Train" if is_training else "Val"
        pbar = tqdm(loader, desc=desc, leave=False)

        for batch_idx, batch in enumerate(pbar):
            images = batch["images"].to(self.device)
            input_ids = batch["input_ids"].to(self.device)
            disease_labels = batch.get("disease_labels")
            if disease_labels is not None:
                disease_labels = disease_labels.to(self.device)

            if is_training:
                with torch.amp.autocast("cuda", enabled=self.mixed_precision, dtype=self.amp_dtype):
                    outputs = self.model(images, input_ids, disease_labels)
                    loss = outputs["loss"] / accumulation_steps

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (batch_idx + 1) % accumulation_steps == 0:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.p1.max_grad_norm,
                    )
                    if self.scaler is not None:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                    self.optimizer.zero_grad()

                    if self.scheduler is not None:
                        self.scheduler.step()

                    self.global_step += 1

                loss_val = loss.item() * accumulation_steps
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=self.mixed_precision, dtype=self.amp_dtype):
                        outputs = self.model(images, input_ids, disease_labels)
                        loss = outputs["loss"]
                loss_val = loss.item()

            total_loss += loss_val
            total_batches += 1

            # Log components if available
            log_dict = {"loss": f"{loss_val:.3f}"}
            if "ce_loss" in outputs:
                log_dict["CE"] = f"{outputs['ce_loss'].item():.3f}"
            if "cls_loss" in outputs:
                log_dict["BCE"] = f"{outputs['cls_loss'].item():.3f}"
            pbar.set_postfix(log_dict)

        return total_loss / max(1, total_batches)

    @torch.no_grad()
    def _eval_epoch_metrics(
        self,
        val_loader: DataLoader,
        max_samples: int = 32,
    ) -> Dict[str, float]:
        """Compute generation metrics on a small validation subset per epoch.

        Returns BLEU-4, ROUGE-L, and Clinical-F1 (if CheXbert is available).
        """
        from src.inference.generate import generate_reports
        from src.evaluation.metrics import compute_bleu, compute_rouge
        from src.evaluation.chexbert import CheXbertWrapper

        # Only collect up to max_samples
        ref_texts = []
        gen_texts = []
        ref_labels = []
        gen_labels = []
        count = 0

        for batch in val_loader:
            if count >= max_samples:
                break
            images = batch["images"].to(self.device)
            ref_text = batch.get("report_text", [""])
            disease_label = batch.get("disease_labels")

            # Generate
            reports = generate_reports(
                model=self.model,
                images=images,
                tokenizer=self.tokenizer,
                max_length=self.config.generation.max_length,
                min_length=30,
                temperature=1.0,
                do_sample=False,
                device=self.device,
            )

            for j in range(len(reports)):
                if count + j >= max_samples:
                    break
                ref_texts.append(ref_text[j] if j < len(ref_text) else "")
                gen_texts.append(reports[j])
                if disease_label is not None and j < disease_label.shape[0]:
                    ref_labels.append(disease_label[j].cpu().numpy())
                count += 1

        if not gen_texts:
            return {}

        # NLG metrics
        bleu = compute_bleu(ref_texts, gen_texts)
        rouge = compute_rouge(ref_texts, gen_texts)

        # Clinical metrics (lightweight: only if we have reference labels)
        clinical_f1 = 0.0
        if ref_labels:
            try:
                import numpy as np
                chexbert = CheXbertWrapper(device=self.device)
                gen_lbl = chexbert.extract_labels(gen_texts, batch_size=len(gen_texts))
                ref_lbl = np.stack(ref_labels, axis=0)
                from src.evaluation.clinical_metrics import compute_clinical_metrics
                clin = compute_clinical_metrics(ref_lbl, gen_lbl, list(range(14)))
                clinical_f1 = clin.get("macro_f1", 0.0)
            except Exception:
                pass  # CheXbert may not be available; skip clinical metrics

        return {
            "bleu_1": bleu.get("bleu_1", 0.0),
            "bleu_4": bleu.get("bleu_4", 0.0),
            "rouge_l": rouge.get("rouge_l_f1", 0.0),
            "clinical_f1": clinical_f1,
        }

    def train_phase2(
        self,
        train_loader: DataLoader,
        rl_engine,
        num_epochs: Optional[int] = None,
    ) -> None:
        """
        Phase 2: RL fine-tuning with GRPO.

        Module A is frozen; only Module C (decoder) is updated.
        The RL engine handles the GRPO policy gradient step internally.
        """
        num_epochs = num_epochs or self.config.training_phase2.num_epochs
        p2 = self.config.training_phase2

        # Freeze encoder
        self.model.encoder.freeze_backbone()
        self.logger.info("Encoder frozen for Phase 2 RL fine-tuning")

        self.mixed_precision = p2.mixed_precision in ("fp16", "bf16")
        self.use_scaler = p2.mixed_precision == "fp16"
        if self.use_scaler and self.device == "cuda":
            self.scaler = torch.amp.GradScaler()
        else:
            self.scaler = None

        self.logger.info(f"Phase 2: {num_epochs} epochs, "
                         f"batch_size={p2.batch_size}, lr={p2.learning_rate}")

        for epoch in range(num_epochs):
            self.current_epoch = epoch
            self.model.train()

            total_loss = 0.0
            pbar = tqdm(train_loader, desc=f"RL Epoch {epoch+1}/{num_epochs}", leave=False)

            for batch_idx, batch in enumerate(pbar):
                images = batch["images"].to(self.device)
                input_ids = batch["input_ids"].to(self.device)
                report_texts = batch.get("report_text", [""] * len(images))

                # GRPO step: sample, reward, optimize
                with torch.amp.autocast("cuda", enabled=self.mixed_precision, dtype=self.amp_dtype):
                    pg_loss, components = rl_engine.grpo_step(
                        model=self.model,
                        batch={"images": images, "input_ids": input_ids,
                               "report_texts": report_texts},
                    )

                if self.scaler is not None:
                    self.scaler.scale(pg_loss).backward()
                    self.scaler.unscale_(self.optimizer)
                else:
                    pg_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), p2.max_grad_norm
                )
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                total_loss += pg_loss.item()
                pbar.set_postfix({"pg_loss": f"{pg_loss.item():.4f}"})

            avg_loss = total_loss / max(1, len(train_loader))
            self.logger.info(f"RL Epoch {epoch+1}/{num_epochs} | PG Loss: {avg_loss:.4f}")

            # Save checkpoint
            if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=None,
                    epoch=epoch + 1,
                    global_step=self.global_step,
                    best_metric=0.0,
                    output_dir=str(self.output_dir),
                    name="rl",
                    is_best=False,
                )
