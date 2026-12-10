#!/bin/bash
# Night runner for the two prompt-OFAT rules (failure-analysis fixes 3+4).
#
# What it does
#   1. Waits until 01:30 UTC (SAIA quota/off-peak window) and until no other
#      llm_rag_sections.py run is active on this host.
#   2. Pulls the code (Gitea mirror first, GitHub fallback) and sources .env.
#   3. Runs the 2x2 OFAT matrix on the fixed Dev-100 split (4 x 100 papers = 400
#      calls; 200 on SAIA, 200 via the HU bridge — the agreed night budget):
#         DS-4.1 + --level-composition-rule   (_lcomp)
#         DS-4.1 + --floodplain-rule          (_flood)
#         Qwen3.6-27B + --level-composition-rule
#         Qwen3.6-27B + --floodplain-rule
#      Each run changes exactly ONE prompt rule against its provider's existing
#      no-flag baseline (OFAT; flags are adopted per provider, never globally):
#         DS baseline:  llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2
#         HU baseline:  llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_lvlsys2
#   4. Writes outputs/catchup_queue/fixes_night_summary.md with C1 / C1+C2b /
#      Micro, the targeted field (level / ecosystem_type) and the deltas.
#
# Start (detached, survives logout):
#   ssh lennard@100.102.148.9 'cd ~/Home/BiodiversityExtraction2026-2027 && \
#     nohup bash scripts/night_runner_fixes.sh > outputs/catchup_queue/fixes_night_nohup.log 2>&1 &'
# Logs:   outputs/catchup_queue/fixes_night_runner.log (runner)
#         outputs/catchup_queue/fix_*.log             (per-run)
set -u
PROJ="${PROJ:-$HOME/Home/BiodiversityExtraction2026-2027}"
cd "$PROJ" || exit 1

LOG_DIR="$PROJ/outputs/catchup_queue"
mkdir -p "$LOG_DIR"
QLOG="$LOG_DIR/fixes_night_runner.log"
SUMMARY="$LOG_DIR/fixes_night_summary.md"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$QLOG"; }

# --- 1. wait until 01:30 UTC -------------------------------------------------
TARGET_H=1
TARGET_M=30
while true; do
  now_s=$(date -u +%s)
  target_s=$(date -u -d "today ${TARGET_H}:${TARGET_M}" +%s 2>/dev/null)
  if [ -z "${target_s:-}" ]; then
    # BSD date fallback (macOS): not expected on lenlenovo, but keep it working.
    target_s=$(date -u -j -f "%Y-%m-%d %H:%M" "$(date -u +%Y-%m-%d) ${TARGET_H}:${TARGET_M}" +%s)
  fi
  if [ "$target_s" -le "$now_s" ]; then
    target_s=$(date -u -d "tomorrow ${TARGET_H}:${TARGET_M}" +%s)
  fi
  remaining=$(( target_s - now_s ))
  # Once inside the window, do not sleep again.
  if [ "$remaining" -le 60 ]; then
    log "window reached ($(date -u +%FT%TZ)), starting"
    break
  fi
  log "waiting for 01:30 UTC ($(( remaining / 60 )) min left)"
  sleep 900
done

# --- 2. wait for other LLM runs to finish (Var2 runner etc.) -----------------
for _ in $(seq 1 48); do   # at most 12h of extra waiting
  if pgrep -f "llm_rag_sections.py" > /dev/null 2>&1; then
    log "another llm_rag_sections.py run is active, waiting 15 min"
    sleep 900
  else
    break
  fi
done

# --- 3. sync code + environment ---------------------------------------------
if git rev-parse --git-dir > /dev/null 2>&1; then
  git fetch --all --quiet 2>>"$QLOG" || log "git fetch failed (continuing)"
  git pull --ff-only --quiet 2>>"$QLOG" || log "git pull failed (continuing with local HEAD)"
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
DS_BASE="outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2"
HU_BASE="outputs/architectures/llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_lvlsys2"

# Recipe: 1-call Qwen/DS share of the flagship (AutoParser + v4 prompt + bilingual
# kNN retrieval + level systematics v2), i.e. the cheapest stack where the two new
# rules can act. The HU side additionally carries the service/eco/habitat flags
# because that is the recipe the open-weights pipeline actually ships.
DS_FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --level-systematics-v2)
HU_FLAGS=(--auto-parser --clean-taxa --v4-prompt --bilingual-knn --service-gate \
          --eco-type-land-rule --service-sharpen --habitat-all --level-systematics-v2)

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

# 4 runs x 100 papers = 400 calls (200 SAIA / 200 HU bridge).
run_one fix_lcomp_ds saia "$SAIA_MODEL" 20 "${DS_FLAGS[@]}" --level-composition-rule || true
run_one fix_flood_ds saia "$SAIA_MODEL" 20 "${DS_FLAGS[@]}" --floodplain-rule || true
run_one fix_lcomp_hu hu   "$HU_MODEL"   15 "${HU_FLAGS[@]}" --level-composition-rule || true
run_one fix_flood_hu hu   "$HU_MODEL"   15 "${HU_FLAGS[@]}" --floodplain-rule || true

# --- 5. summary --------------------------------------------------------------
log "building summary $SUMMARY"
"$PY" - "$SUMMARY" "$DS_BASE" "$HU_BASE" <<'PYEOF' | tee -a "$QLOG"
import glob, json, sys
from datetime import datetime, timezone
from pathlib import Path

summary_path, ds_base, hu_base = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
root = Path("outputs/architectures")

RUNS = {
    "DS + level-composition-rule": (root / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_lcomp", ds_base, "biodiversity_level"),
    "DS + floodplain-rule":        (root / "llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_flood", ds_base, "ecosystem_type.term"),
    "HU + level-composition-rule": (root / "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_lvlsys2_lcomp", hu_base, "biodiversity_level"),
    "HU + floodplain-rule":        (root / "llm_rag_sections_hu_hu-reasoning_autoparser_ctaxa_v4_biknn_svcg_ectl_svs_haball_lvlsys2_flood", hu_base, "ecosystem_type.term"),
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
    return scores, fields

lines = [
    "# Night-run summary — prompt OFATs (level-composition rule / floodplain rule)",
    "",
    f"Generated: {datetime.now(timezone.utc).isoformat()} (UTC), host lenlenovo, Dev-100.",
    "",
    "Each row changes exactly one prompt rule against its provider's existing no-flag baseline",
    "(OFAT). Flags are adopted per provider, never globally.",
    "",
    "| run | C1 | C1+C2b | Micro | targeted field F1 | base C1 | d C1 | d C1+C2b | d field |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
missing = []
for label, (run_dir, base_dir, field) in RUNS.items():
    got = metrics_of(run_dir.name)
    base = metrics_of(Path(base_dir).name)
    if got is None or base is None:
        missing.append(label)
        lines.append(f"| {label} | — | — | — | — | — | — | — | — |")
        continue
    s, f = got
    bs, bf = base
    field_f1 = float(f.get(field, {}).get("f1", 0.0))
    base_field = float(bf.get(field, {}).get("f1", 0.0))
    lines.append(
        f"| {label} | {s['c1_macro_f1']:.4f} | {s['c2b_macro_f1']:.4f} | {s['micro_f1']:.4f} | "
        f"{field_f1:.4f} | {bs['c1_macro_f1']:.4f} | "
        f"{s['c1_macro_f1'] - bs['c1_macro_f1']:+.4f} | "
        f"{s['c2b_macro_f1'] - bs['c2b_macro_f1']:+.4f} | {field_f1 - base_field:+.4f} |"
    )

lines += [
    "",
    f"Baselines: DS `{Path(ds_base).name}` · HU `{Path(hu_base).name}`.",
    "Missing runs (not yet finished at summary time): " + (", ".join(missing) if missing else "none"),
    "",
    "Verdict rule: adopt a rule for a provider only when its C1 (or the targeted field) improves",
    "beyond noise and the other fields do not regress; otherwise record the delta and drop it.",
]
summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
PYEOF

log "=== NIGHT FIXES DONE ==="
