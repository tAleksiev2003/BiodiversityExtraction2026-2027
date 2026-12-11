#!/bin/bash
# Night runner R18 — per-field VOLUME calibration prompt rule (`--volume-calibration`).
#
# History: the first version of this runner lived only on lenlenovo (agent-scp copy)
# and was launched without setsid; its parent shell died, leaving an orphan `sleep`
# with no payload behind it, so the two R18 runs never executed. This version is the
# tracked, restartable one: it waits for the next 01:45 UTC window, then for an idle
# host (including the R19 runner, so the two queues never overlap), then runs both
# providers in parallel.
#
# What it does
#   1. Waits until the next 01:45 UTC window (today if it is still ahead, else tomorrow).
#   2. Waits until no other run/runner is active: llm_rag_sections.py, night_r19.sh,
#      night_runner_fixes.sh, night_selfconsistency.sh.
#   3. Pulls code (GitHub), sources .env, checks the parser caches and SAIA_API_KEY.
#   4. Runs the R18 OFAT on both providers against their no-flag baselines
#      (DS 0.6102 / Qwen 0.6163; 200 calls, 100 of them on SAIA):
#         DS-4.1 + --volume-calibration     -> ..._biknn_volcal
#         Qwen3.6-27B + --volume-calibration -> ..._svcg_ectl_svs_haball_volcal
#   5. Appends both C1 / C1+C2b / Micro scores + deltas to r18_night_summary.md.
#
# Start (detached, survives logout and parent-shell death):
#   ssh lennard@100.102.148.9 'cd ~/Home/BiodiversityExtraction2026-2027 && \
#     setsid nohup bash scripts/night_r18.sh > outputs/catchup_queue/r18_night_nohup.log 2>&1 < /dev/null &'
set -u
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1

LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
QLOG="$LOG_DIR/r18_night_runner.log"
SUMMARY="$LOG_DIR/r18_night_summary.md"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

# --- 1. wait until the next 01:45 UTC window ---------------------------------
GRACE_HOURS=4   # a window missed by minutes keeps the current night open (no 24h slip)
while true; do
  now_s=$(date -u +%s)
  target_s=$(date -u -d "today 01:45" +%s 2>/dev/null)
  if [ -z "${target_s:-}" ]; then
    target_s=$(date -u -j -f "%Y-%m-%d %H:%M" "$(date -u +%Y-%m-%d) 01:45" +%s)
  fi
  if [ "$target_s" -le "$now_s" ]; then
    minutes_late=$(( (now_s - target_s) / 60 ))
    if [ $(( now_s - target_s )) -le $(( GRACE_HOURS * 3600 )) ]; then
      log "window passed ${minutes_late} min ago, treating the current night as open"
      break
    fi
    target_s=$(date -u -d "tomorrow 01:45" +%s)
  fi
  remaining=$(( target_s - now_s ))
  if [ "$remaining" -le 60 ]; then
    log "window reached ($(date -u +%FT%TZ)), starting"
    break
  fi
  log "waiting for 01:45 UTC ($(( remaining / 60 )) min left)"
  # Never overshoot the window: sleep at most 15 min and at most (remaining - 60s).
  nap=$(( remaining - 60 ))
  [ "$nap" -gt 900 ] && nap=900
  [ "$nap" -lt 30 ] && nap=30
  sleep "$nap"
done

# --- 2. wait for an idle host (R19 first, then R18) --------------------------
for _ in $(seq 1 48); do   # at most 12h of extra waiting
  busy=""
  pgrep -f "llm_rag_sections.py"          > /dev/null 2>&1 && busy="llm_rag_sections"
  pgrep -f "night_r19.sh"                 > /dev/null 2>&1 && busy="$busy night_r19"
  pgrep -f "night_runner_fixes.sh"        > /dev/null 2>&1 && busy="$busy night_runner_fixes"
  pgrep -f "night_selfconsistency.sh"     > /dev/null 2>&1 && busy="$busy night_selfconsistency"
  if [ -n "$busy" ]; then
    log "host busy ($busy), waiting 15 min"
    sleep 900
  else
    break
  fi
done

# --- 3. sync code + environment ---------------------------------------------
if git rev-parse --git-dir > /dev/null 2>&1; then
  git fetch github --quiet 2>>"$QLOG" || log "git fetch github failed (continuing)"
  git merge --ff-only github/lennard_testing --quiet 2>>"$QLOG" || log "ff-merge failed (continuing with local HEAD)"
  log "HEAD $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
fi
[ -f .env ] && set -a && source .env && set +a
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

# --- 4. preflight ------------------------------------------------------------
n_marker=$(ls data/parsed_text/marker_dev/*.md 2>/dev/null | wc -l)
if [ "$n_marker" -lt 100 ]; then
  log "!! parser caches incomplete (need marker>=100) — aborting"
  exit 1
fi
if [ -z "${SAIA_API_KEY:-}" ]; then
  log "!! SAIA_API_KEY missing after sourcing .env — aborting"
  exit 1
fi

DS_BASE="outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn"
HU_BASE="outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball"

run_one() {
  local tag="$1" provider="$2" model="$3" rpm="$4"; shift 4
  if [ -f "$LOG_DIR/done_${tag}" ]; then
    log "SKIP $tag (done marker present)"
    return 0
  fi
  log ">>> START $tag ($provider/$model $*)"
  # shellcheck disable=SC2086
  $PY -u src/models/architectures/llm_rag_sections.py \
    --provider "$provider" --model "$model" --rpm "$rpm" --split dev "$*" \
    >> "$LOG_DIR/${tag}.log" 2>&1
  local rc=$?
  log "<<< END $tag (exit $rc)"
  [ $rc -eq 0 ] && touch "$LOG_DIR/done_${tag}"
  return $rc
}

# 2 runs x 100 papers = 200 calls (100 SAIA / 100 HU bridge), both at once.
run_one r18_ds_volcal saia deepseek-v4.1-flash-1017 20 \
  --auto-parser --clean-taxa --v4-prompt --bilingual-knn --volume-calibration &
run_one r18_hu_volcal hu hu-reasoning 15 \
  --auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate \
  --eco-type-land-rule --service-sharpen --habitat-all --volume-calibration &
wait

# --- 5. summary --------------------------------------------------------------
log "building summary $SUMMARY"
"$PY" - "$SUMMARY" "$DS_BASE" "$HU_BASE" <<'PYEOF' | tee -a "$QLOG"
import glob, json, sys
from datetime import datetime, timezone
from pathlib import Path

summary_path, ds_base, hu_base = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
root = Path("outputs/architectures")
DS = "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn"
HU = "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball"
RUNS = {
    "DS + --volume-calibration":   (root / f"{DS}_volcal",  Path(ds_base)),
    "Qwen + --volume-calibration": (root / f"{HU}_volcal",  Path(hu_base)),
}

def scores_of(model_id):
    d = root / model_id
    if not d.exists():
        return None
    rip = glob.glob(str(d / "*_run_info.json"))
    if not rip:
        return None
    return json.load(open(rip[0])).get("summary_scores", {})

lines = [
    "# Night-run summary — R18 volume calibration (both providers)",
    "",
    f"Generated: {datetime.now(timezone.utc).isoformat()} (UTC), host lenlenovo, Dev-100.",
    "",
    "| run | C1 | C1+C2b | Micro | base C1 | d C1 | d C1+C2b |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
missing = []
for label, (run_dir, base_dir) in RUNS.items():
    got, base = scores_of(run_dir.name), scores_of(Path(base_dir).name)
    if got is None or base is None:
        missing.append(label)
        lines.append(f"| {label} | — | — | — | — | — | — |")
        continue
    lines.append(
        f"| {label} | {got['c1_macro_f1']:.4f} | {got['c2b_macro_f1']:.4f} | {got['micro_f1']:.4f} | "
        f"{base['c1_macro_f1']:.4f} | {got['c1_macro_f1'] - base['c1_macro_f1']:+.4f} | "
        f"{got['c2b_macro_f1'] - base['c2b_macro_f1']:+.4f} |"
    )
lines += ["", f"Baselines: DS `{Path(ds_base).name}` · HU `{Path(hu_base).name}`.",
          "Missing runs (not yet finished at summary time): " + (", ".join(missing) if missing else "none")]
summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PYEOF

log "=== NIGHT R18 DONE ==="
