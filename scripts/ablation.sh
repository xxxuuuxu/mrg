#!/bin/bash
# Run full ablation study
set -e
echo "Running Causal-CFG ablation study..."
python ablation.py \
    --config configs/default.yaml \
    --device cuda \
    --ablations baseline no_rag no_contrastive no_rl full
echo "Ablation study complete."
