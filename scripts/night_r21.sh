#!/bin/bash
# R21 night queue: the new OFAT flags from the 2026-12-11 external-analysis triage.
#
# One lane = one tmux session. Each lane waits until the armed fixes runner
# (scripts/night_runner_fixes.sh, 01:30 UTC) has passed its "no other LLM run active"
# gate, then runs its list serially. Every run changes exactly ONE factor against the
# provider's lvlsys2 baseline (OFAT; flags are adopted per provider, never globally).
#
#   SIDE=ds  bash scripts/night_r21.sh   # SAIA / DeepSeek-4.1, rpm 20, SAIA budget!
#   SIDE=hu  LANE=0 bash scripts/night_r21.sh   # HU bridge / Qwen3.6-27B, lane 0
#   SIDE=hu  LANE=1 bash scripts/night_r21.sh   # HU bridge / Qwen3.6-27B, lane 1
#
# Runs (tag -> flag):
#   knnrt   --knn-real-text          few-shot neighbours over real Train text instead of titles
#   lvlsys3 --level-systematics-v3   R13 without the "CO-OCCUR - label BOTH" push
#   trc     --taxa-rank-convention   R7b: taxa at the rank the document uses
#   stq     --shared-taxa-quote      R2b: several taxa entries may share one list quote
#   fss     --field-specific-selfcheck  S5 drops ungrounded level/eco labels, re-scans taxa
#   rat     --rules-after-text       R1-R4 + R8 repeated after the document text
#   nbst    --neighbor-stats         label counts of the retrieved neighbours
#
# Budget control: R21_DS_RUNS (default "knnrt lvlsys3") = 2 x 100 SAIA calls tonight;
# the other DS counterparts go into the next night. Override with R21_DS_RUNS="...".
# Logs: outputs/catchup_queue/r21_<side><lane>_queue.log and r21_<tag>_<side>.log
# Done markers: outputs/catchup_queue/done_r21_<tag>_<side>  (restartable).
set -u
SIDE="${SIDE:-ds}"
LANE="${LANE:-0}"
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1
LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
TAGME="r21_${SIDE}${LANE}"
QLOG="$LOG_DIR/${TAGME}_queue.log"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

[ -f .env ] && set -a && source .env && set +a
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

# When to start even if the fixes runner never reports (GNU date; UTC).
FALLBACK_UTC="${R21_FALLBACK_UTC:-$([ "$SIDE" = "ds" ] && echo "2026-12-12 06:30" || echo "2026-12-12 02:45")}"
deadline=$(date -u -d "$FALLBACK_UTC" +%s)

declare -A EXTRA=(
  [knnrt]="--knn-real-text"
  [lvlsys3]="--level-systematics-v3"
  [trc]="--taxa-rank-convention"
  [stq]="--shared-taxa-quote"
  [fss]="--field-specific-selfcheck"
  [rat]="--rules-after-text"
  [nbst]="--neighbor-stats"
)
if [ "$SIDE" = "ds" ]; then
  RUNS="${R21_DS_RUNS:-knnrt lvlsys3}"
  PROVIDER="saia"; MODEL="deepseek-v4.1-flash-1017"; RPM=20
  BASE=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --log-quote-drops)
  BASELINE="outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2"
else
  if [ "$LANE" = "1" ]; then RUNS="${R21_HU_RUNS:-fss rat nbst}"; else RUNS="${R21_HU_RUNS:-knnrt lvlsys3 trc stq}"; fi
  PROVIDER="hu"; MODEL="hu-reasoning"; RPM=15
  BASE=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate --eco-type-land-rule
        --service-sharpen --habitat-all --log-quote-drops)
  BASELINE="outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_lvlsys2"
fi

# --- 1. wait until the fixes runner has passed its gate ------------------------
# DS: the fixes runner's own two SAIA runs must be finished (marker), otherwise this
#     lane would race them for the same daily SAIA budget.
# HU: it is enough that the fixes runner has STARTED (its gate only looks for running
#     llm_rag_sections processes at 01:30 UTC); the bridge takes up to 3 parallel runs.
while true; do
  if [ "$SIDE" = "ds" ]; then
    [ -f "$LOG_DIR/done_fix_flood_ds" ] && { log "fixes DS runs finished - starting"; break; }
  else
    { [ -f "$LOG_DIR/done_fix_lcomp_ds" ] || grep -q ">>> START fix_lcomp_ds" "$LOG_DIR/fixes_night_runner.log" 2>/dev/null; } \
      && { log "fixes runner has started - starting HU lane $LANE"; break; }
  fi
  if [ "$(date -u +%s)" -ge "$deadline" ]; then log "fallback time $FALLBACK_UTC reached - starting anyway"; break; fi
  log "waiting for the fixes runner (fallback $FALLBACK_UTC)"
  sleep 900
done

# --- 2. never overlap with another SAIA run of ours ---------------------------
if [ "$SIDE" = "ds" ]; then
  for _ in $(seq 1 48); do
    if pgrep -f "llm_rag_sections.py --provider saia" > /dev/null 2>&1; then
      log "another SAIA run is active - waiting 5 min"; sleep 300
    else
      break
    fi
  done
fi

log "HEAD $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD 2>/dev/null) | runs: $RUNS"

# --- 3. run serially -----------------------------------------------------------
for tag in $RUNS; do
  [ -n "${EXTRA[$tag]:-}" ] || { log "!! unknown run tag $tag - skipped"; continue; }
  if [ -f "$LOG_DIR/done_r21_${tag}_${SIDE}" ]; then log "SKIP $tag (done marker present)"; continue; fi
  LEVEL="--level-systematics-v2"
  [ "$tag" = "lvlsys3" ] && LEVEL=""
  RLOG="$LOG_DIR/r21_${tag}_${SIDE}.log"
  log ">>> START $tag ($PROVIDER/$MODEL ${EXTRA[$tag]})"
  # shellcheck disable=SC2086
  $PY -u src/models/architectures/llm_rag_sections.py \
    --provider "$PROVIDER" --model "$MODEL" --rpm "$RPM" --split dev \
    "${BASE[@]}" $LEVEL "${EXTRA[$tag]}" >> "$RLOG" 2>&1
  rc=$?
  log "<<< END $tag (exit $rc)"
  [ $rc -eq 0 ] && touch "$LOG_DIR/done_r21_${tag}_${SIDE}"
done

# --- 4. per-field report against the baseline ---------------------------------
RUN_DIRS=""
for tag in $RUNS; do
  case "$tag" in
    knnrt) s="_knnrt" ;; lvlsys3) s="lvlsys3" ;; trc) s="_trc" ;; stq) s="_stq" ;;
    fss) s="_fss" ;; rat) s="_rat" ;; nbst) s="_nbst" ;; *) s="" ;;
  esac
  if [ "$tag" = "lvlsys3" ]; then
    d="${BASELINE%_lvlsys2}_lvlsys3"
  else
    # The pipeline builds the run id from a fixed suffix order in which the new OFAT
    # tags precede the level flag: <base>_knnrt_lvlsys2, <base>_trc_lvlsys2, ...
    d="${BASELINE%_lvlsys2}${s}_lvlsys2"
  fi
  [ -d "$d" ] && RUN_DIRS="$RUN_DIRS $d"
done
if [ -n "$RUN_DIRS" ]; then
  # shellcheck disable=SC2086
  $PY scripts/ofat_report.py --baseline "$BASELINE" --runs $RUN_DIRS \
    --out "$LOG_DIR/${TAGME}_summary.md" >> "$QLOG" 2>&1
  log "summary written: outputs/catchup_queue/${TAGME}_summary.md"
fi
log "lane finished"
