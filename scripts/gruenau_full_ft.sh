#!/bin/bash
# Gruenau FULL fine-tuning run: QLoRA on all 908 train papers (3 epochs), then
# eval on 100 dev papers (JSON repair enabled, 1500 new tokens). GPU-only —
# burns NO SAIA daily quota. Pilot verdict (50-example run): 20/25 unparseable
# outputs = underfit; the full dataset is the designed remedy.
# Run on gruenau:  nohup bash sft/code/scripts/gruenau_full_ft.sh > sft_full.log 2>&1 &
set -u
WORK="${WORK:-/vol/tmp/bekerlen/BiodiversityExtraction}"
SFT="$WORK/sft"
CODE="$SFT/code"
VENV="$SFT/venv"
PY="$VENV/bin/python"

free_gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$free_gpu
echo "$(date -u +%FT%TZ) full fine-tuning on GPU $free_gpu"

echo "=== [1/2] train QLoRA on full 908 ==="
cd "$CODE"
"$PY" scripts/finetune_lora_sft.py \
  --data "$SFT/data/train_full_908.jsonl" \
  --out "$SFT/out/full_908_adapter" \
  --epochs 3

echo "=== [2/2] eval on 100 dev papers ==="
"$PY" scripts/eval_finetuned_dev.py \
  --root "$CODE" \
  --adapter "$SFT/out/full_908_adapter" \
  --limit 100 \
  --max-new 1500

echo "$(date -u +%FT%TZ) === GRUENAU FULL FT DONE ==="
