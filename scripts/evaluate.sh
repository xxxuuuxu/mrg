#!/bin/bash
# Evaluate Causal-CFG model
set -e
if [ -z "$1" ]; then
    echo "Usage: ./scripts/evaluate.sh <checkpoint_path>"
    echo "Example: ./scripts/evaluate.sh outputs/best_model.pt"
    exit 1
fi

echo "Evaluating model: $1"
python evaluate.py \
    --checkpoint "$1" \
    --config configs/default.yaml \
    --device cuda
echo "Evaluation complete."
