"""Causal-CFG Evaluation Entry Point.

Supports IU X-Ray and MIMIC-CXR datasets.
"""

import argparse
import json
import torch
from pathlib import Path
from typing import List, Optional
from transformers import AutoTokenizer

from src.config import load_config
from src.models.causal_cfg import CausalCFG
from src.data.dataset import create_dataloader, create_mimic_dataloader
from src.evaluation.metrics import compute_all_metrics, compute_bleu, compute_rouge, compute_meteor
from src.evaluation.chexbert import CheXbertWrapper
from src.evaluation.clinical_metrics import compute_clinical_metrics
from src.inference.generate import generate_reports
from src.utils.logging import setup_logging
from src.utils.checkpoint import load_model_only


def evaluate(
    checkpoint_path: str,
    config_path: str = "configs/default.yaml",
    ablation_config_path: str = None,
    test_json: str = "./data/processed/test.json",
    image_root: str = "./data/iu_xray/images",
    output_path: str = "./outputs/eval_results.json",
    device: str = "cuda",
    max_samples: int = None,
    dataset: str = "iu_xray",
    mimic_json: str = None,
    mimic_image_root: str = None,
):
    """Run evaluation on the test set."""
    config = load_config(config_path, ablation_config_path)
    logger = setup_logging(log_dir=config.experiment.output_dir, name="eval")
    logger.info(f"Loading model from {checkpoint_path}  |  Dataset: {dataset}")

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        logger.warning("CUDA not available, using CPU")

    # Load model
    model = CausalCFG(config)
    model = load_model_only(checkpoint_path, model, device=device)
    model.to(device)
    model.eval()
    logger.info(f"Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer.name if hasattr(config.tokenizer, 'name')
        else "bert-base-uncased",
        local_files_only=True,
    )

    # Create dataloader
    if dataset == "mimic_cxr":
        test_loader = create_mimic_dataloader(
            json_path=mimic_json,
            image_root=mimic_image_root,
            batch_size=1,
            shuffle=False,
            max_images=1,
            image_size=config.data.image_size,
            max_seq_len=config.data.max_seq_len,
            use_augmentation=False,
            num_workers=0,
            tokenizer=tokenizer,
            split="test",
        )
    else:
        test_loader = create_dataloader(
            json_path=test_json,
            image_root=image_root,
            batch_size=1,
            shuffle=False,
            max_images=config.data.max_images_per_sample,
            image_size=config.data.image_size,
            max_seq_len=config.data.max_seq_len,
            use_augmentation=False,
            num_workers=0,
        )

    # Initialize CheXbert for clinical evaluation
    chexbert = CheXbertWrapper(device=device)

    # Generate and evaluate
    all_ref_texts = []
    all_gen_texts = []
    all_ref_labels = []
    all_gen_labels = []
    all_retrieved_idx = [] if not config.ablation.remove_rag else None

    total = len(test_loader) if max_samples is None else min(len(test_loader), max_samples)

    logger.info(f"Evaluating {total} samples...")
    for i, batch in enumerate(test_loader):
        if max_samples is not None and i >= max_samples:
            break

        images = batch["images"].to(device)
        ref_text = batch["report_text"][0] if batch["report_text"] else ""

        # Generate
        if all_retrieved_idx is not None:
            gen_texts, ret_idx = generate_reports(
                model=model, images=images, tokenizer=tokenizer,
                max_length=config.generation.max_length,
                min_length=config.generation.min_length,
                temperature=config.generation.temperature if config.generation.do_sample else 1.0,
                do_sample=config.generation.do_sample, device=device,
                return_retrieval_idx=True,
            )
            if ret_idx is not None:
                all_retrieved_idx.append(ret_idx.item())
        else:
            gen_texts = generate_reports(
                model=model, images=images, tokenizer=tokenizer,
                max_length=config.generation.max_length,
                min_length=config.generation.min_length,
                temperature=config.generation.temperature if config.generation.do_sample else 1.0,
                do_sample=config.generation.do_sample, device=device,
            )
        gen_text = gen_texts[0]

        all_ref_texts.append(ref_text)
        all_gen_texts.append(gen_text)

        if (i + 1) % 50 == 0:
            logger.info(f"  Progress: {i+1}/{total}")

    # Report KB retrieval diversity (if RAG enabled)
    if all_retrieved_idx is not None and len(all_retrieved_idx) > 0:
        from collections import Counter
        idx_counts = Counter(all_retrieved_idx)
        n_unique = len(idx_counts)
        n_total = len(all_retrieved_idx)
        logger.info(f"KB retrieval diversity: {n_unique}/{14} unique triplets "
                     f"used across {n_total} samples")
        print(f"\nKB Retrieval Distribution ({n_unique}/14 unique triplets):")
        disease_names_kb = [
            "No Finding", "Enlarged Card.", "Cardiomegaly", "Lung Lesion",
            "Lung Opacity", "Edema", "Consolidation", "Pneumonia",
            "Atelectasis", "Pneumothorax", "Pleural Effusion",
            "Pleural Other", "Fracture", "Support Devices",
        ]
        for idx in sorted(idx_counts.keys()):
            name = disease_names_kb[idx] if idx < len(disease_names_kb) else f"idx{idx}"
            pct = 100.0 * idx_counts[idx] / n_total
            print(f"  [{idx:2d}] {name:20s}: {idx_counts[idx]:4d} ({pct:5.1f}%)")

    # Compute NLG metrics
    logger.info("Computing NLG metrics...")
    nlg_metrics = compute_all_metrics(all_ref_texts, all_gen_texts)

    # Compute clinical metrics via CheXbert
    logger.info("Computing clinical metrics via CheXbert...")
    ref_labels = chexbert.extract_labels(all_ref_texts)
    gen_labels = chexbert.extract_labels(all_gen_texts)

    disease_names = [
        "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Lesion",
        "Lung Opacity", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
        "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
    ]
    clinical_metrics = compute_clinical_metrics(ref_labels, gen_labels, disease_names)

    # Combine results
    results = {
        "checkpoint": checkpoint_path,
        "ablation": config.ablation.__dict__ if hasattr(config, 'ablation') else {},
        "nlg_metrics": nlg_metrics,
        "clinical_metrics": {
            "macro_f1": clinical_metrics["macro_f1"],
            "macro_precision": clinical_metrics["macro_precision"],
            "macro_recall": clinical_metrics["macro_recall"],
            "per_disease": clinical_metrics["per_disease"],
        },
        "num_samples": len(all_ref_texts),
    }

    # Print results
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    print("\nNLG Metrics:")
    for k, v in nlg_metrics.items():
        print(f"  {k:20s}: {v:.4f}")
    print(f"\nClinical Metrics (Macro):")
    print(f"  {'F1':20s}: {clinical_metrics['macro_f1']:.4f}")
    print(f"  {'Precision':20s}: {clinical_metrics['macro_precision']:.4f}")
    print(f"  {'Recall':20s}: {clinical_metrics['macro_recall']:.4f}")
    print("="*60)

    # Save results
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Causal-CFG model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ablation_config", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="iu_xray",
                        choices=["iu_xray", "mimic_cxr"])
    # IU X-Ray args
    parser.add_argument("--test_json", type=str, default="./data/processed/test.json")
    parser.add_argument("--image_root", type=str, default="./data/iu_xray/images")
    # MIMIC-CXR args
    parser.add_argument("--mimic_json", type=str,
                        default="./data/mimic_cxr/mimic_ammrg_annotation.json")
    parser.add_argument("--mimic_image_root", type=str,
                        default="/root/autodl-tmp/physionet.org/files/mimic-cxr-jpg/2.0.0/images300")
    # Common
    parser.add_argument("--output", type=str, default="./outputs/eval_results.json")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        ablation_config_path=args.ablation_config,
        test_json=args.test_json,
        image_root=args.image_root,
        output_path=args.output,
        device=args.device,
        max_samples=args.max_samples,
        dataset=args.dataset,
        mimic_json=args.mimic_json,
        mimic_image_root=args.mimic_image_root,
    )


if __name__ == "__main__":
    main()
