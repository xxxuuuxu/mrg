"""Ablation study runner for Causal-CFG.

Runs training and evaluation for each ablation configuration:
  - baseline: Encoder-Decoder only (no B, C, D)
  - ablation_a: Remove Module B (no RAG)
  - ablation_b: Remove Module C (no contrastive decoding)
  - ablation_c: Remove Module D (no RL)
  - full: All modules enabled
"""

import argparse
import subprocess
import sys
from pathlib import Path


ABLATION_CONFIGS = {
    "full": None,
    "baseline": "configs/ablation_baseline.yaml",
    "no_rag": "configs/ablation_a.yaml",
    "no_contrastive": "configs/ablation_b.yaml",
    "no_rl": "configs/ablation_c.yaml",
}


def run_command(cmd, desc=""):
    """Run a shell command and check for errors."""
    print(f"\n{'='*60}")
    print(f"Running: {desc}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"ERROR: {desc} failed with code {result.returncode}")
        return False
    return True


def run_ablation(
    name: str,
    ablation_config: str,
    base_config: str = "configs/default.yaml",
    device: str = "cuda",
    skip_train: bool = False,
    skip_eval: bool = False,
    max_eval_samples: int = None,
):
    """Run a single ablation experiment (train + evaluate)."""
    print(f"\n{'#'*60}")
    print(f"# Ablation: {name}")
    print(f"{'#'*60}")

    output_dir = f"./outputs/ablation_{name}"
    checkpoint = f"{output_dir}/best_model.pt"

    train_args = [
        sys.executable, "train.py",
        "--config", base_config,
        "--device", device,
    ]
    if ablation_config:
        train_args.extend(["--ablation_config", ablation_config])

    # Override output directory (via config flag or env)
    # Since our train.py doesn't support --output override directly,
    # we modify the base config approach — just use the same output dir
    # and mark which ablation it is. For now, train with default output.

    eval_args = [
        sys.executable, "evaluate.py",
        "--checkpoint", checkpoint,
        "--config", base_config,
        "--device", device,
        "--output", f"{output_dir}/eval_results.json",
    ]
    if ablation_config:
        eval_args.extend(["--ablation_config", ablation_config])
    if max_eval_samples:
        eval_args.extend(["--max_samples", str(max_eval_samples)])

    success = True
    if not skip_train:
        success = run_command(train_args, f"Training {name}")
    if success and not skip_eval:
        success = run_command(eval_args, f"Evaluating {name}")

    return success


def main():
    parser = argparse.ArgumentParser(description="Run Causal-CFG ablation study")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ablations", type=str, nargs="+",
                        default=["baseline", "no_rag", "no_contrastive", "no_rl", "full"],
                        help="Which ablation configs to run")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training, only run evaluation")
    parser.add_argument("--skip_eval", action="store_true",
                        help="Skip evaluation, only run training")
    parser.add_argument("--max_eval_samples", type=int, default=None,
                        help="Limit evaluation samples for quick testing")
    args = parser.parse_args()

    results = {}
    for name in args.ablations:
        if name not in ABLATION_CONFIGS:
            print(f"Warning: Unknown ablation '{name}', skipping")
            continue

        success = run_ablation(
            name=name,
            ablation_config=ABLATION_CONFIGS[name],
            base_config=args.config,
            device=args.device,
            skip_train=args.skip_train,
            skip_eval=args.skip_eval,
            max_eval_samples=args.max_eval_samples,
        )
        results[name] = "SUCCESS" if success else "FAILED"

    print(f"\n{'='*60}")
    print("Ablation Study Results:")
    print('='*60)
    for name, status in results.items():
        print(f"  {name:20s}: {status}")


if __name__ == "__main__":
    main()
