#!/bin/bash
# ======================================================================================
# Night runner: self-consistency (3 decoding seeds -> majority vote -> fusion scoring)
# ======================================================================================
# WHAT IT DOES
#   1. Waits until the next 01:30 UTC (so it shares the SAIA rate limit with the two
#      already-running night runners at 01:00/01:30 in an orderly way; total calls of the
#      evening stay below 500).
#   2. Runs the production 1-call DeepSeek-4.1 recipe three times with decoding seeds
#      42/43/44 and temperature 0.7 (seed 42 at T=0 would be greedy and identical three
#      times, which makes a vote meaningless). Each run writes its own checkpoint, so a
#      restart after an interruption never repeats finished papers.
#   3. Builds the majority vote (>= 2/3 per label) over habitat + biodiversity_level and
#      substitutes it into the Phase-9 flagship and the g10_7 fusion, then scores both on
#      Dev-100 (the '-' collective convention is applied to the flagship variant).
#   4. Writes everything to outputs/selfconsistency/ (report, metrics, predictions, zip).
#
# BUDGET: 3 runs x 100 papers x 1 call = 300 SAIA calls (hard cap below; the script
# aborts before starting if the cap would be exceeded).
#
# PREREQUISITES on lenlenovo: SAIA_API_KEY exported (or in .env), a synced repo (.venv).
#
# USAGE
#   nohup scripts/night_selfconsistency.sh >/dev/null 2>&1 &
#   tail -f outputs/selfconsistency/night_selfconsistency.log
# ======================================================================================
set -u

REPO_DIR="$HOME/Home/BiodiversityExtraction2026-2027"
cd "$REPO_DIR" || exit 1

# API key: prefer the environment, fall back to the repo .env (never committed).
if [ -f .env ]; then
  # shellcheck disable=SC1091
  source .env
fi
if [ -z "${SAIA_API_KEY:-}" ]; then
  echo "ERROR: SAIA_API_KEY is not set (env or .env). Aborting before the wait." >&2
  exit 2
fi

PYTHON_BIN=".venv/bin/python"
[ -f "$PYTHON_BIN" ] || PYTHON_BIN="python3"
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"

OUT_DIR="$REPO_DIR/outputs/selfconsistency"
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/night_selfconsistency.log"

TARGET_HHMM="0130"          # UTC wall-clock target
PROVIDER="saia"
MODEL="deepseek-v4.1-flash-1017"
MODEL_SLUG="deepseek-v4.1-flash-1017"
TEMP="0.7"                  # >0 is required for independent samples
RPM="10"
SEEDS=(42 43 44)
MAX_CALLS=300               # 3 seeds x 100 papers x 1 call
BASE_RUN_ID="llm_rag_sections_${PROVIDER}_${MODEL_SLUG}_autoparser_ctaxa_v4_biknn_lvlsys2"

log() { local msg="$(date -u +'%FT%TZ') $*"; echo "$msg"; echo "$msg" >> "$LOG"; }

log "=== SELF-CONSISTENCY NIGHT RUNNER armed (host $(hostname)) ==="
log "target: next ${TARGET_HHMM} UTC | seeds ${SEEDS[*]} | T=$TEMP | budget $MAX_CALLS calls"

# ---------------------------------------------------------------- wait until 01:30 UTC
if [ "${NSC_NO_WAIT:-0}" = "1" ]; then
  log "NSC_NO_WAIT=1 — skipping the wait (test mode)"
  target_epoch=$(date -u +%s)
else
now_epoch=$(date -u +%s)
today_target=$(date -u -d "today ${TARGET_HHMM:0:2}:${TARGET_HHMM:2:2}:00" +%s)
if [ "$today_target" -le "$now_epoch" ]; then
  target_epoch=$(date -u -d "tomorrow ${TARGET_HHMM:0:2}:${TARGET_HHMM:2:2}:00" +%s)
else
  target_epoch=$today_target
fi
wait_sec=$((target_epoch - now_epoch))
log "sleeping ${wait_sec}s until $(date -u -d @${target_epoch} +'%FT%TZ')"
# Sleep in 15-minute chunks so the log shows heartbeats and the process stays inspectable.
while [ "$(date -u +%s)" -lt "$target_epoch" ]; do
  remain=$((target_epoch - $(date -u +%s)))
  chunk=$(( remain < 900 ? remain : 900 ))
  sleep "$chunk"
  log "waiting... ${remain}s remaining"
done
log "target reached — starting the three seed runs"
fi

# ------------------------------------------------------------------------ budget guard
n_papers=$(wc -l < data/gold/dev_100_ids.txt | tr -d ' ')
planned=$((n_papers * ${#SEEDS[@]}))
if [ "$planned" -gt "$MAX_CALLS" ]; then
  log "ERROR: planned $planned calls exceed the $MAX_CALLS cap — aborting."
  exit 3
fi
log "budget check OK: $n_papers papers x ${#SEEDS[@]} seeds = $planned calls"

# ---------------------------------------------------------------------------- 3 runs
for seed in "${SEEDS[@]}"; do
  tag="sc${seed}"
  run_log="$OUT_DIR/run_${tag}.log"
  log ">>> seed ${seed}: $MODEL ($PROVIDER), T=$TEMP, rpm=$RPM, run-tag $tag"
  "$PYTHON_BIN" -u src/models/architectures/llm_rag_sections.py \
    --provider "$PROVIDER" --model "$MODEL" --rpm "$RPM" \
    --auto-parser --clean-taxa --v4-prompt --bilingual-knn --level-systematics-v2 \
    --temperature "$TEMP" --sampling-seed "$seed" --run-tag "$tag" \
    >> "$run_log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then
    log "[WARN] seed ${seed} exited with code $rc (checkpoint kept, inspect $run_log)"
  else
    log "<<< seed ${seed} finished"
  fi
done

# ------------------------------------------------------------------------- vote + score
RUN_DIRS=()
for seed in "${SEEDS[@]}"; do
  RUN_DIRS+=("outputs/architectures/${BASE_RUN_ID}_sc${seed}")
done

log ">>> majority vote + Dev-100 scoring"
"$PYTHON_BIN" -u scripts/self_consistency_vote.py \
  --runs "${RUN_DIRS[@]}" \
  --fields habitat,biodiversity_level --min-votes 2 \
  --base-predictions "outputs/architectures/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm/ds41_phase9_qfallback_svcgate_mbhmt90k_sc3of3_ecoterm_predictions.jsonl" \
  --base-predictions-label flagship \
  --base-predictions "outputs/codabench_submissions/g10_7_fusion_dash.jsonl" \
  --base-predictions-label fusion \
  --apply-dash-convention --save-zip \
  --output-dir outputs/selfconsistency \
  >> "$OUT_DIR/vote.log" 2>&1
vote_rc=$?
if [ $vote_rc -ne 0 ]; then
  log "[ERROR] vote step failed with code $vote_rc (see $OUT_DIR/vote.log)"
else
  log "<<< vote + scoring finished (see vote.log, self_consistency_report.txt)"
fi

# ------------------------------------------------------------------------ summary file
{
  echo "# Self-consistency night run — summary"
  echo
  echo "- finished (UTC): $(date -u +'%FT%TZ')"
  echo "- host: $(hostname)"
  echo "- model: $PROVIDER / $MODEL | temperature=$TEMP | seeds: ${SEEDS[*]} | rpm=$RPM"
  echo "- vote: habitat,biodiversity_level, min 2/3"
  echo "- budget: $planned SAIA calls (cap $MAX_CALLS)"
  echo "- run dirs:"
  for d in "${RUN_DIRS[@]}"; do echo "  - $d"; done
  echo
  echo '```'
  cat "$OUT_DIR/self_consistency_report.txt" 2>/dev/null || echo "report missing"
  echo '```'
} > "$OUT_DIR/night_selfconsistency_summary.md"

log "=== DONE ==="
