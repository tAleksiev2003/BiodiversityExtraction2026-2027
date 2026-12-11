#!/bin/bash
# Combined level arm on Dev-100: R13 v3 + R15 (the clean test of the level rule).
#
# Why a second level arm: R15 only APPENDS its composition rule. On the standard
# lvlsys2 recipe the R13 v2 sentence "frequently CO-OCCUR - label BOTH" stays in the
# prompt, so the 01:30-UTC "R15 only" arm (_lcomp) measures a push and a brake at the
# same time. This arm replaces the push sentence first (R13 v3) and adds R15 on top,
# while the R21 lane "lvlsys3" measures v3 alone. Reading order: v3 alone -> v3 + R15
# -> (R15 on v2).
#
#   SIDE=hu bash scripts/night_lcompv3.sh    # Qwen, waits for the R21 HU lanes
#   SIDE=ds bash scripts/night_lcompv3.sh    # DeepSeek, before the Train-300 DS lane
#
# The Dev result is a hypothesis only (Dev-100 is the final check). The decision arm is
# the Train-300 arm `lcompv3` in scripts/night_tr300_arms.sh.
# Logs: outputs/catchup_queue/lcompv3_<side>_queue.log, lcompv3_<side>_run.log
set -u
SIDE="${SIDE:-hu}"
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1
LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
QLOG="$LOG_DIR/lcompv3_${SIDE}_queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

[ -f .env ] && set -a && source .env && set +a
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

if [ "$SIDE" = "ds" ]; then
  START_UTC="${R_LCV3_UTC:-2026-12-12 23:15}"
  PROVIDER="saia"; MODEL="deepseek-v4.1-flash-1017"; RPM=20
  FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn
         --level-systematics-v3 --level-composition-rule)
else
  START_UTC="${R_LCV3_UTC_HU:-2026-12-12 04:30}"
  PROVIDER="hu"; MODEL="hu-reasoning"; RPM=15
  FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate
         --eco-type-land-rule --service-sharpen --habitat-all
         --level-systematics-v3 --level-composition-rule)
fi

# --- 1. wait for the start time ---------------------------------------------------
start_s=$(date -u -d "$START_UTC" +%s)
while [ "$(date -u +%s)" -lt "$start_s" ]; do
  log "waiting for $START_UTC UTC"
  sleep 1800
done

# --- 2. never run beside another run of the same provider -------------------------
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

log "HEAD $(git rev-parse --short HEAD) | $PROVIDER/$MODEL | Dev-100 arm: R13 v3 + R15"
log ">>> START lcompv3 $SIDE"
$PY -u src/models/architectures/llm_rag_sections.py \
  --provider "$PROVIDER" --model "$MODEL" --rpm "$RPM" \
  --split dev "${FLAGS[@]}" --log-quote-drops --log-label-features \
  >> "$LOG_DIR/lcompv3_${SIDE}_run.log" 2>&1
log "<<< END lcompv3 $SIDE (exit $?)"
log "lane finished"
