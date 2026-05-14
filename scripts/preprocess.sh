#!/bin/bash
# Preprocess IU X-Ray dataset
set -e
echo "Preprocessing IU X-Ray..."
python src/data/preprocess.py \
    --raw_dir ./data/iu_xray \
    --output_dir ./data/processed \
    --tokenizer_name bert-base-uncased \
    --max_seq_len 256
echo "Preprocessing complete."
