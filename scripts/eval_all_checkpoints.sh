#!/bin/bash
# 批量评测所有 training checkpoint
# 用法: bash scripts/eval_all_checkpoints.sh

CONFIG="configs/mimic_cxr.yaml"
MIMIC_JSON="/root/autodl-tmp/mrg/data/mimic_cxr/mimic_ammrg_annotation.json"
MIMIC_IMAGE_ROOT="/root/autodl-tmp/physionet.org/files/mimic-cxr-jpg/2.0.0/images300"
CHECKPOINT_DIR="./outputs/mimic_cxr"
OUTPUT_DIR="./outputs/mimic_cxr/eval"
DEVICE="cuda"
MAX_SAMPLES=200  # 快速评测用 200, 完整评测改成空白或删掉这行

mkdir -p "$OUTPUT_DIR"

echo "============================================"
echo "Batch evaluation of all checkpoints"
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo "============================================"

for ckpt in "$CHECKPOINT_DIR"/checkpoint_epoch*.pt; do
    if [ ! -f "$ckpt" ]; then
        echo "No checkpoints found in $CHECKPOINT_DIR"
        exit 1
    fi

    fname=$(basename "$ckpt" .pt)
    output="$OUTPUT_DIR/${fname}.json"

    echo ""
    echo ">>> Evaluating: $fname"
    python evaluate.py \
        --checkpoint "$ckpt" \
        --config "$CONFIG" \
        --dataset mimic_cxr \
        --mimic_json "$MIMIC_JSON" \
        --mimic_image_root "$MIMIC_IMAGE_ROOT" \
        --output "$output" \
        --device "$DEVICE" \
        ${MAX_SAMPLES:+--max_samples $MAX_SAMPLES}

    echo ">>> Saved: $output"
done

echo ""
echo "============================================"
echo "All evaluations complete."
echo "Results in: $OUTPUT_DIR"
echo ""
echo "Quick summary (BLEU-4 / ROUGE-L / Clin-F1):"
for f in "$OUTPUT_DIR"/checkpoint_epoch*.json; do
    fname=$(basename "$f" .json)
    bleu4=$(python -c "import json; d=json.load(open('$f')); print(f\"{d['nlg_metrics'].get('bleu_4',0):.4f}\")")
    rouge=$(python -c "import json; d=json.load(open('$f')); print(f\"{d['nlg_metrics'].get('rouge_l_f1',0):.4f}\")")
    clin=$(python -c "import json; d=json.load(open('$f')); print(f\"{d['clinical_metrics'].get('macro_f1',0):.4f}\")")
    echo "  $fname  BLEU-4=$bleu4  ROUGE-L=$rouge  Clin-F1=$clin"
done
