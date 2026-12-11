#!/bin/bash
# Train-300 decision arms: the counter-check for the prompt rules, away from Dev-100.
#
# The baseline Train-300 run (scripts/night_tr300.sh) repeats the two flagship 1-call
# recipes. These arms change ONE rule family each on the same 300 papers:
#   lvlsys3  R13 v3 alone (the "label BOTH" push sentence replaced)
#   lcompv3  R13 v3 + R15 (the clean combined level rule; Dev analogue: night_lcompv3.sh)
#   nbst     the dynamic calibration line (counts of the three kNN neighbours' labels)
#   flood    R16 floodplain rule (ecosystem_type)
# Everything else stays on the provider's flagship base recipe, so each arm differs by
# one factor. All arms use the same leakage guards as the baseline:
# --knn-exclude-self and --knn-exclude-near-dup 0.95 (measured: 0 of 300 papers have a
# >=0.95 twin in title space, 1 of 300 in first-page space), and they log the label
# features (quote, position, prompt membership) so the same runs double as training
# data for a learned label filter at no extra call cost.
#
#   SIDE=hu ARMS="lvlsys3 lcompv3 nbst flood" bash scripts/night_tr300_arms.sh
#   SIDE=ds ARMS="lcompv3" bash scripts/night_tr300_arms.sh   # one arm per SAIA night
#
# Budget: HU has no known daily quota (a 300-paper arm takes about 6-8 h, so four arms
# run as one chain). SAIA allows at most about 500 calls per night while the 300-call
# daytime reserve stays intact - hence one DS arm per night, after that night's SAIA
# reset. The DS arms are ordered by the Dev read-out of the same rule.
# Logs: outputs/catchup_queue/tr300arms_<side>_queue.log and ..._<arm>.log
set -u
SIDE="${SIDE:-hu}"
ARMS="${ARMS:-lvlsys3 lcompv3}"
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1
LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
IDS="$PROJ/outputs/trainval_300/trainval_ids.txt"
QLOG="$LOG_DIR/tr300arms_${SIDE}_queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

[ -f .env ] && set -a && source .env && set +a
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
[ -f "$IDS" ] || { log "!! sample ids missing: $IDS - aborting"; exit 1; }

if [ "$SIDE" = "ds" ]; then
  START_UTC="${R_ARMS_UTC:-2026-12-13 23:20}"
  PROVIDER="saia"; MODEL="deepseek-v4.1-flash-1017"; RPM=20
  BASE=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --level-systematics-v2)
else
  START_UTC="${R_ARMS_UTC_HU:-2026-12-12 16:30}"
  PROVIDER="hu"; MODEL="hu-reasoning"; RPM=15
  BASE=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate
        --eco-type-land-rule --service-sharpen --habitat-all --level-systematics-v2)
fi
COMMON=(--split train --ids-file "$IDS" --knn-exclude-self --knn-exclude-near-dup 0.95
        --log-quote-drops --log-label-features)

# The v3 arms replace the v2 level-systematics flag instead of adding to it: the prompt
# builder tests v2 before v3, so passing both would silently keep v2.
NO_V2=()
for f in "${BASE[@]}"; do
  [ "$f" = "--level-systematics-v2" ] && continue
  NO_V2+=("$f")
done

# --- 1. wait for the start time ---------------------------------------------------
start_s=$(date -u -d "$START_UTC" +%s)
while [ "$(date -u +%s)" -lt "$start_s" ]; do
  log "waiting for $START_UTC UTC"
  sleep 1800
done

# --- 2. the baseline Train-300 run of this provider must be finished ---------------
for _ in $(seq 1 96); do
  if pgrep -f "llm_rag_sections.py.*trainval_300" > /dev/null 2>&1; then
    log "a Train-300 run is still active - waiting 10 min"; sleep 600
  else
    break
  fi
done

# --- 3. run the arms one after another --------------------------------------------
log "HEAD $(git rev-parse --short HEAD) | $PROVIDER/$MODEL | arms: $ARMS | papers: $(wc -l < "$IDS")"
for ARM in $ARMS; do
  case "$ARM" in
    lvlsys3) FLAGS=("${NO_V2[@]}" --level-systematics-v3) ;;
    lcompv3) FLAGS=("${NO_V2[@]}" --level-systematics-v3 --level-composition-rule) ;;
    nbst)    FLAGS=("${BASE[@]}" --neighbor-stats) ;;
    flood)   FLAGS=("${BASE[@]}" --floodplain-rule) ;;
    *)       log "!! unknown arm $ARM - skipped"; continue ;;
  esac
  log ">>> START Train-300 arm $ARM"
  $PY -u src/models/architectures/llm_rag_sections.py \
    --provider "$PROVIDER" --model "$MODEL" --rpm "$RPM" \
    "${FLAGS[@]}" "${COMMON[@]}" --run-tag "tr300_${ARM}" \
    >> "$LOG_DIR/tr300arms_${SIDE}_${ARM}.log" 2>&1
  log "<<< END Train-300 arm $ARM (exit $?)"
done
log "lane finished"
