#!/bin/bash
# Train Causal-CFG (Phase 1: Supervised Pre-training)
set -e
echo "Starting Causal-CFG Phase 1 training..."
python train.py \
    --config configs/default.yaml \
    --device cuda
echo "Training complete."
