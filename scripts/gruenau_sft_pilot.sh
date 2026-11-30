#!/bin/bash
# Gruenau SFT pilot: setup venv, train QLoRA on the 50-paper pilot set, then
# evaluate on 25 dev papers. Idempotent: finished steps are skipped.
# Run on gruenau:  nohup bash gruenau_sft_pilot.sh > sft_pilot_setup.log 2>&1 &
set -u
WORK="${WORK:-/vol/tmp/bekerlen/BiodiversityExtraction}"
SFT="$WORK/sft"
CODE="$SFT/code"
VENV="$SFT/venv"
mkdir -p "$CODE" "$SFT/out"

PY="$VENV/bin/python"
PIP="$VENV/bin/pip"

echo "=== [0/4] data layout ==="
mkdir -p "$SFT/data/marker_dev" "$SFT/data/gold" "$CODE/data/parsed_text/dev_full" "$CODE/data/gold" "$CODE/src/evaluation"
[ -s "$SFT/data/gold/dev.jsonl" ] || cp "$CODE/dev_gold.jsonl" "$SFT/data/gold/dev.jsonl"
[ -s "$CODE/data/gold/dev_100_ids.txt" ] || cp "$CODE/dev_100_ids.txt" "$CODE/data/gold/dev_100_ids.txt"
# route_text reads <id>.txt from dev_full; marker markdown is the paper text source
for f in "$SFT/data/marker_dev/"*.md; do
  id=$(basename "$f" .md)
  [ -s "$CODE/data/parsed_text/dev_full/$id.txt" ] || cp "$f" "$CODE/data/parsed_text/dev_full/$id.txt"
done
[ -s "$CODE/best_run_predictions.jsonl" ] || cp "$CODE/best_run_predictions.jsonl" "$CODE/best_run_predictions.jsonl"

echo "=== [1/4] venv + deps ==="
if [ ! -x "$PY" ]; then
  python3 -m venv "$VENV"
  "$PIP" install --upgrade pip >/dev/null
fi
"$PY" -c "import torch, transformers, peft, trl, datasets, accelerate, bitsandbytes" 2>/dev/null || \
  "$PIP" install torch transformers accelerate peft trl datasets bitsandbytes sentencepiece

echo "=== [2/4] model download (Qwen2.5-7B-Instruct) ==="
"$PY" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B-Instruct")
print("model present")
PY

free_gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$free_gpu
echo "using GPU $free_gpu"
echo "=== [3/4] train QLoRA on pilot_50 ==="
if [ ! -f "$SFT/out/pilot_adapter/adapter_model.safetensors" ]; then
  cd "$CODE"
  "$PY" scripts/finetune_lora_sft.py \
    --data "$SFT/data/train_pilot_50.jsonl" \
    --out "$SFT/out/pilot_adapter" \
    --epochs 3
else
  echo "adapter exists, skip training"
fi

echo "=== [4/4] eval on 25 dev papers ==="
if [ ! -f "$SFT/out/ft_eval/metrics.json" ]; then
  cd "$CODE"
  "$PY" scripts/eval_finetuned_dev.py \
    --root "$CODE" \
    --adapter "$SFT/out/pilot_adapter" \
    --limit 25
else
  echo "eval exists, skip"
fi

echo "=== SFT PILOT DONE ==="
echo "results: $SFT/out/ft_eval/metrics.json"
