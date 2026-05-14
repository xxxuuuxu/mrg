#!/bin/bash
# Build RAG knowledge base triplets
set -e
echo "Building knowledge base triplets..."
python src/data/kb_constructor.py \
    --processed_dir ./data/processed \
    --output_dir ./data/kb \
    --device cuda
echo "Knowledge base construction complete."
