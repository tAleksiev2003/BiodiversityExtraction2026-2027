#!/bin/bash
# Night runner R19 — the two failure-direction prompt flags of 2026-12-11.
#
# What it does
#   1. Waits until the next 01:45 UTC window (today if it is still ahead, else
#      tomorrow), then until the host is idle: no llm_rag_sections.py run and no
#      other night runner (fixes/self-consistency) is active. This keeps SAIA/HU
#      quota free and prevents two runners from starting at the same moment.
#   2. Pulls the code (Gitea mirror first, GitHub fallback) and sources .env.
#   3. Runs the 2x2 OFAT matrix on the fixed Dev-100 split (4 x 100 papers = 400
#      calls; 200 on SAIA, 200 via the HU bridge — the agreed night budget):
#         DS-4.1 + --taxa-verbatim-first   (_taxv)    #3
#         DS-4.1 + --negative-few-shots    (_negfs)   #1
#         Qwen3.6-27B + --taxa-verbatim-first
#         Qwen3.6-27B + --negative-few-shots
#      Each run changes exactly ONE prompt flag against its provider's existing
#      no-flag baseline (OFAT; flags are adopted per provider, never globally):
#         DS baseline:  llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn
#                       C1 0.6102 / C1+C2b 0.4715 / Micro 0.4901
#         HU baseline:  llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball
#                       C1 0.6163 / C1+C2b 0.4946 / Micro 0.4791
#      One SAIA + one HU run run in parallel per pair (separate endpoints, rpm 10 each).
#   4. Writes outputs/catchup_queue/r19_night_summary.md with C1 / C1+C2b / Micro,
#      the targeted fields (taxa.scientific_name for #3; biodiversity_level and
#      ecosystem_service for #1) and the deltas.
#
# Start (detached, survives logout and parent-shell death):
#   ssh lennard@100.102.148.9 'cd ~/Home/BiodiversityExtraction2026-2027 && \
#     setsid nohup bash scripts/night_r19.sh > outputs/catchup_queue/r19_night_nohup.log 2>&1 < /dev/null &'
# Logs:   outputs/catchup_queue/r19_night_runner.log (runner)
#         outputs/catchup_queue/r19_*.log             (per-run)
set -u
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1

LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
QLOG="$LOG_DIR/r19_night_runner.log"
SUMMARY="$LOG_DIR/r19_night_summary.md"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

# --- 1. wait until the next 01:45 UTC window ---------------------------------
TARGET_H=1
TARGET_M=45
GRACE_HOURS=4   # a window missed by minutes keeps the current night open (no 24h slip)
while true; do
  now_s=$(date -u +%s)
  target_s=$(date -u -d "today ${TARGET_H}:${TARGET_M}" +%s 2>/dev/null)
  if [ -z "${target_s:-}" ]; then
    # BSD date fallback (macOS): not expected on lenlenovo, but keep it working.
    target_s=$(date -u -j -f "%Y-%m-%d %H:%M" "$(date -u +%Y-%m-%d) ${TARGET_H}:${TARGET_M}" +%s)
  fi
  if [ "$target_s" -le "$now_s" ]; then
    minutes_late=$(( (now_s - target_s) / 60 ))
    if [ $(( now_s - target_s )) -le $(( GRACE_HOURS * 3600 )) ]; then
      log "window passed ${minutes_late} min ago, treating the current night as open"
      break
    fi
    target_s=$(date -u -d "tomorrow ${TARGET_H}:${TARGET_M}" +%s)
  fi
  remaining=$(( target_s - now_s ))
  # Once inside the window, do not sleep again.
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

# --- 2. wait for the host to be idle ----------------------------------------
# Other runners/chats are active tonight (self-consistency seeds 42-44, then the
# fixes runner with 4 x 100 calls). Only start when nothing else is using a
# provider, otherwise the SAIA quota and the rpm limits are shared by 3 jobs.
for _ in $(seq 1 48); do   # at most 12h of extra waiting
  busy=""
  pgrep -f "llm_rag_sections.py"          > /dev/null 2>&1 && busy="llm_rag_sections"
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
  # The Gitea mirror (remote `origin`) is down; GitHub holds the same branch.
  git fetch github --quiet 2>>"$QLOG" || log "git fetch github failed (continuing)"
  git merge --ff-only github/lennard_testing --quiet 2>>"$QLOG" || log "ff-merge failed (continuing with local HEAD)"
  log "HEAD $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
fi
[ -f .env ] && set -a && source .env && set +a
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

# --- 4. preflight ------------------------------------------------------------
n_marker=$(ls data/parsed_text/marker_dev/*.md 2>/dev/null | wc -l)
n_grobid=$(ls data/parsed_text/grobid_dev/*.tei.xml 2>/dev/null | wc -l)
log "caches: marker=$n_marker grobid=$n_grobid"
if [ "$n_marker" -lt 100 ] || [ "$n_grobid" -lt 91 ]; then
  log "!! parser caches incomplete (need marker>=100, grobid>=91) — aborting"
  exit 1
fi
if [ -z "${SAIA_API_KEY:-}" ]; then
  log "!! SAIA_API_KEY missing after sourcing .env — aborting"
  exit 1
fi

# OFAT baselines already on disk (same recipe WITHOUT the new flag).
DS_BASE="outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn"
HU_BASE="outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball"

# Recipe: 1-call Qwen/DS share of the flagship (AutoParser + v4 prompt + bilingual
# kNN retrieval). No other flag is touched, so each run is a clean OFAT.
DS_FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn)
HU_FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate \
          --eco-type-land-rule --service-sharpen --habitat-all)

SAIA_MODEL="deepseek-v4.1-flash-1017"
HU_MODEL="hu-reasoning"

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

# 4 runs x 100 papers = 400 calls (200 SAIA / 200 HU bridge), two at a time.
run_one r19_ds_taxv   saia "$SAIA_MODEL" 10 "${DS_FLAGS[@]}" --taxa-verbatim-first &
run_one r19_hu_taxv   hu   "$HU_MODEL"   10 "${HU_FLAGS[@]}" --taxa-verbatim-first &
wait
run_one r19_ds_negfs  saia "$SAIA_MODEL" 10 "${DS_FLAGS[@]}" --negative-few-shots &
run_one r19_hu_negfs  hu   "$HU_MODEL"   10 "${HU_FLAGS[@]}" --negative-few-shots &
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

# (label, run dir, baseline dir, targeted fields)
RUNS = {
    "#3 DS + --taxa-verbatim-first":  (root / f"{DS}_taxv",  Path(ds_base), ["taxa.scientific_name", "taxa.german_name"]),
    "#3 Qwen + --taxa-verbatim-first":(root / f"{HU}_taxv",  Path(hu_base), ["taxa.scientific_name", "taxa.german_name"]),
    "#1 DS + --negative-few-shots":   (root / f"{DS}_negfs", Path(ds_base), ["biodiversity_level", "ecosystem_service.category"]),
    "#1 Qwen + --negative-few-shots": (root / f"{HU}_negfs", Path(hu_base), ["biodiversity_level", "ecosystem_service.category"]),
}

def metrics_of(model_id):
    """Reads (summary scores, field F1) from a run directory, or None."""
    d = root / model_id
    if not d.exists():
        return None
    scores, fields = None, {}
    rip = glob.glob(str(d / "*_run_info.json"))
    if rip:
        scores = json.load(open(rip[0])).get("summary_scores", {})
    mip = glob.glob(str(d / "*_metrics.json"))
    if mip:
        fields = json.load(open(mip[0])).get("fields", {})
    if scores is None and not fields:
        return None
    return scores, fields

lines = [
    "# Night-run summary — R19 prompt OFATs (taxa verbatim first / negative few-shots)",
    "",
    f"Generated: {datetime.now(timezone.utc).isoformat()} (UTC), host lenlenovo, Dev-100.",
    "",
    "Each row changes exactly one prompt flag against its provider's existing no-flag baseline",
    "(OFAT). Flags are adopted per provider, never globally.",
    "",
    "| run | C1 | C1+C2b | Micro | targeted field F1 (base) | base C1 | d C1 | d C1+C2b | d field |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
missing = []
for label, (run_dir, base_dir, fields) in RUNS.items():
    got = metrics_of(run_dir.name)
    base = metrics_of(Path(base_dir).name)
    if got is None or base is None:
        missing.append(label)
        lines.append(f"| {label} | — | — | — | — | — | — | — | — |")
        continue
    s, f = got
    bs, bf = base
    field_f1 = float(f.get(fields[0], {}).get("f1", 0.0))
    base_field = float(bf.get(fields[0], {}).get("f1", 0.0))
    lines.append(
        f"| {label} | {s['c1_macro_f1']:.4f} | {s['c2b_macro_f1']:.4f} | {s['micro_f1']:.4f} | "
        f"{field_f1:.4f} ({base_field:.4f}) | {bs['c1_macro_f1']:.4f} | "
        f"{s['c1_macro_f1'] - bs['c1_macro_f1']:+.4f} | "
        f"{s['c2b_macro_f1'] - bs['c2b_macro_f1']:+.4f} | {field_f1 - base_field:+.4f} |"
    )

lines += [
    "",
    f"Baselines: DS `{Path(ds_base).name}` · HU `{Path(hu_base).name}`.",
    "Missing runs (not yet finished at summary time): " + (", ".join(missing) if missing else "none"),
    "",
    "Verdict rule: adopt a flag for a provider only when its C1 (or the targeted field) improves",
    "beyond noise and the other fields do not regress; otherwise record the delta and drop it.",
]
summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PYEOF

log "=== NIGHT R19 DONE ==="
