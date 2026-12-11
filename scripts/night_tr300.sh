#!/bin/bash
# Train-300 lanes: the two flagship 1-call recipes on 300 representative Train papers
# with --knn-exclude-self (leak-free: the paper itself is never one of its few-shots).
#
# Purpose: decide per-field C1 rules AWAY from Dev-100 (Dev-100 stays the final check).
# The evaluation is fixed BEFORE the run (see docs/pipeline_fields_and_errors.md 5.7):
#   scripts/holdout_train_check.py  ->  per leaderboard field P / R / F1 of
#   DeepSeek, Qwen, out-of-fold stacker and every combiner, plus the share of errors
#   both runs make the same way.
#
#   SIDE=ds bash scripts/night_tr300.sh   # SAIA / DeepSeek-4.1, 300 calls
#   SIDE=hu bash scripts/night_tr300.sh   # HU bridge / Qwen3.6-27B, 300 calls
#
# Start times are UTC and can be overridden: the DS lane starts after the SAIA reset of
# the following day (default 2026-12-12 23:20), the HU lane after the R21 night lanes
# (default 2026-12-12 10:30). The DS lane writes the joint report at its end.
# Sample: outputs/trainval_300/trainval_ids.txt (scripts/make_train_sample.py, seed 42,
# stratified by bibtex_type, the earlier Holdout-50 excluded).
# Logs: outputs/catchup_queue/tr300_<side>_queue.log, tr300_<side>_run.log
set -u
SIDE="${SIDE:-ds}"
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1
LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
IDS="$PROJ/outputs/trainval_300/trainval_ids.txt"
QLOG="$LOG_DIR/tr300_${SIDE}_queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

[ -f .env ] && set -a && source .env && set +a
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

if [ "$SIDE" = "ds" ]; then
  START_UTC="${R_TR300_UTC:-2026-12-12 23:20}"
  PROVIDER="saia"; MODEL="deepseek-v4.1-flash-1017"; RPM=20
  FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --level-systematics-v2 --log-quote-drops
         --log-label-features --knn-exclude-near-dup 0.95)
  RUN_DIR="outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_nd95_lvlsys2_tr_tr300"
  OTHER_DIR="outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_nd95_lvlsys2_tr_tr300"
else
  START_UTC="${R_TR300_UTC_HU:-2026-12-12 10:30}"
  PROVIDER="hu"; MODEL="hu-reasoning"; RPM=15
  FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate --eco-type-land-rule
         --service-sharpen --habitat-all --level-systematics-v2 --log-quote-drops
         --log-label-features --knn-exclude-near-dup 0.95)
  RUN_DIR="outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_nd95_lvlsys2_tr_tr300"
  OTHER_DIR=""
fi
[ -f "$IDS" ] || { log "!! sample ids missing: $IDS - aborting"; exit 1; }

# --- 1. wait for the start time --------------------------------------------------
start_s=$(date -u -d "$START_UTC" +%s)
while [ "$(date -u +%s)" -lt "$start_s" ]; do
  log "waiting for $START_UTC UTC"
  sleep 1800
done

# --- 2. never overlap with other LLM work of ours ---------------------------------
if [ "$SIDE" = "ds" ]; then
  for _ in $(seq 1 72); do
    if pgrep -f "llm_rag_sections.py --provider saia" > /dev/null 2>&1; then
      log "another SAIA run is active - waiting 5 min"; sleep 300
    else
      break
    fi
  done
else
  for _ in $(seq 1 72); do
    if tmux has-session -t bio_r21_hu0 2>/dev/null || tmux has-session -t bio_r21_hu1 2>/dev/null; then
      log "R21 HU lanes still running - waiting 15 min"; sleep 900
    else
      break
    fi
  done
fi

log "HEAD $(git rev-parse --short HEAD) | $PROVIDER/$MODEL | papers: $(wc -l < "$IDS")"
RLOG="$LOG_DIR/tr300_${SIDE}_run.log"
log ">>> START Train-300 $SIDE"
$PY -u src/models/architectures/llm_rag_sections.py \
  --provider "$PROVIDER" --model "$MODEL" --rpm "$RPM" \
  --split train --ids-file "$IDS" --knn-exclude-self --run-tag tr300 \
  "${FLAGS[@]}" >> "$RLOG" 2>&1
rc=$?
log "<<< END Train-300 $SIDE (exit $rc)"

# --- 3. joint pre-registered report (DS lane finishes last) -----------------------
if [ "$SIDE" = "ds" ] && [ $rc -eq 0 ]; then
  n_hu=$(cat "$OTHER_DIR"/*_predictions.jsonl 2>/dev/null | wc -l)
  if [ "${n_hu:-0}" -ge "$(wc -l < "$IDS")" ]; then
    $PY scripts/holdout_train_check.py --ds "$RUN_DIR" --hu "$OTHER_DIR" \
      --out-dir outputs/trainval_300 >> "$LOG_DIR/tr300_report.log" 2>&1 \
      && log "pre-registered report written: outputs/trainval_300/holdout_train_check.md" \
      || log "!! report script failed - see outputs/catchup_queue/tr300_report.log"
  else
    log "!! HU Train-300 run incomplete ($n_hu papers) - joint report NOT written"
  fi
fi
log "lane finished"
