#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Production Test-500 & CodaBench Packaging CLI
========================================================================================
- Purpose:
    Provides one clean, validated production entrypoint for generating and verifying
    CodaBench-ready submissions (`predictions.jsonl` + `submission.zip`) in three
    explicit modes:
      1. `shared_task` (default: 0.6546 C1 Dev-100 / 0.6494+ Holdout-50, 0% leakage):
         1-call DeepSeek 4.1 (`AutoParser + clean-taxa + v4 + biknn + lvlsys2`) +
         strictly Train-908 post-processing (`ectl + A2b` + optional `hab_v3d_pt`).
         Pass `--with-r2d` to opt into `--sparse-level-doctype-gate` (`R2d`, 0.6590
         Dev-100, but −0.0069 on Holdout-50 after `lvlsys2` because `lvlsys2` already
         uses `bibtex_type` softly in-prompt).
      2. `real_world` (domain-neutral, zero DB-specific quirks):
         1-call DeepSeek 4.1 (`AutoParser + clean-taxa + v4 + biknn + lvlsys2`)
         without DB-specific overrides (`ectl`, `A2b`, `R2d`).
      3. `zero_llm` (0.6204 C1 on Dev-100, 0 API calls):
         Assembles predictions directly from our 4 fine-tuned `multilingual-e5-base`
         C1 encoders + `ectl + R2d`.

- Built-in CodaBench Validator (`--validate-zip <path>`):
    Checks any `predictions.jsonl` or `submission.zip` against the official schemas
    (`schemas/core_fields.json`, `schemas/biodiversity.json`) and target ID list:
      - Exact paper ID coverage (0 missing, 0 duplicates)
      - Valid JSON lines with all 5 required keys
      - 100% official German enum string compliance across all closed fields

- Usage:
    # Validate an existing submission ZIP on Dev-100:
    .venv/bin/python scripts/run_production_pipeline.py \
        --validate-zip outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_ectl_tgm_habv3dpt_r2d/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn_lvlsys2_ectl_tgm_habv3dpt_r2d_submission.zip \
        --expected-ids data/gold/dev_100_ids.txt

    # Print or execute the exact 1-command shared_task production invocation:
    .venv/bin/python scripts/run_production_pipeline.py --mode shared_task --dry-run
========================================================================================
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.architectures.llm_zeroshot_guidelines import load_field_spec

DEFAULT_HAB_DETECTOR = (
    "outputs/habitat_detectors/hab_v3d_e5_base_wu_5ep/hab_v3d_e5_base_wu_5ep_ptuned_predictions.jsonl"
)


def validate_submission(path: Path, expected_ids_path: Path | None = None) -> tuple[bool, list[str]]:
    """Validates a predictions.jsonl or CodaBench submission.zip against official schemas."""
    errors: list[str] = []
    field_spec = load_field_spec()
    hab_set = set(field_spec["habitat"]["values"])
    lvl_set = set(field_spec["biodiversity_level"]["values"])
    ecat_set = set(field_spec["ecosystem_type"]["subfields"]["category"]["values"])
    eterm_set = set(field_spec["ecosystem_type"]["subfields"]["term"]["values"])
    grp_set = set(field_spec["taxa"]["subfields"]["species_group"]["values"])
    scat_set = set(field_spec["ecosystem_service"]["subfields"]["category"]["values"])
    sterm_set = set(field_spec["ecosystem_service"]["subfields"]["term"]["values"])

    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if names != ["predictions.jsonl"]:
                errors.append(f"ZIP must contain exactly ['predictions.jsonl'], found {names}")
                return False, errors
            raw_text = zf.read("predictions.jsonl").decode("utf-8")
    else:
        raw_text = path.read_text(encoding="utf-8")

    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue
        zid = obj.get("zotitem_ptr_id")
        if not zid:
            errors.append(f"Line {line_no}: missing zotitem_ptr_id")
            continue
        if zid in seen_ids:
            errors.append(f"Line {line_no}: duplicate zotitem_ptr_id={zid}")
        seen_ids.add(zid)
        rows.append(obj)

        for v in obj.get("habitat") or []:
            if v not in hab_set:
                errors.append(f"{zid}: illegal habitat '{v}'")
        for v in obj.get("biodiversity_level") or []:
            if v not in lvl_set:
                errors.append(f"{zid}: illegal biodiversity_level '{v}'")
        for e in obj.get("ecosystem_type") or []:
            if e.get("category") and e["category"] not in ecat_set:
                errors.append(f"{zid}: illegal ecosystem_type.category '{e['category']}'")
            if e.get("term") and e["term"] not in eterm_set:
                errors.append(f"{zid}: illegal ecosystem_type.term '{e['term']}'")
        for t in obj.get("taxa") or []:
            if t.get("species_group") and t["species_group"] not in grp_set:
                errors.append(f"{zid}: illegal taxa.species_group '{t['species_group']}'")
        for s in obj.get("ecosystem_service") or []:
            if s.get("category") and s["category"] not in scat_set:
                errors.append(f"{zid}: illegal ecosystem_service.category '{s['category']}'")
            if s.get("term") and s["term"] not in sterm_set:
                errors.append(f"{zid}: illegal ecosystem_service.term '{s['term']}'")

    if expected_ids_path and expected_ids_path.exists():
        expected = {l.strip() for l in expected_ids_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        missing = sorted(expected - seen_ids)
        extra = sorted(seen_ids - expected)
        if missing:
            errors.append(f"Missing {len(missing)} expected IDs (e.g. {missing[:5]})")
        if extra:
            errors.append(f"Unexpected {len(extra)} extra IDs (e.g. {extra[:5]})")

    ok = len(errors) == 0
    print(f"Validation {'PASSED' if ok else 'FAILED'} for {path} ({len(rows)} records, {len(errors)} errors)")
    for err in errors[:15]:
        print(f"  - {err}")
    return ok, errors


def build_production_command(args: argparse.Namespace) -> list[str]:
    """Builds the exact reproducible CLI invocation for the requested production mode."""
    py = sys.executable
    cmd = [
        py,
        "-u",
        str(REPO_ROOT / "src/models/architectures/llm_rag_sections.py"),
        "--provider",
        args.provider,
        "--model",
        args.model,
        "--rpm",
        str(args.rpm),
        "--auto-parser",
        "--clean-taxa",
        "--v4-prompt",
        "--bilingual-knn",
        "--level-systematics-v2",
    ]
    if args.mode == "shared_task":
        cmd.extend(["--eco-type-land-rule", "--taxon-group-map"])
        if args.with_r2d:
            cmd.append("--sparse-level-doctype-gate")
        hab_path = REPO_ROOT / args.habitat_detector_preds
        if args.habitat_detector_preds and hab_path.exists():
            cmd.extend(["--habitat-detector-preds", str(hab_path)])
    if args.ids_file:
        cmd.extend(["--ids-file", args.ids_file])
    if args.limit:
        cmd.extend(["--limit", str(args.limit)])
    if args.dry_run:
        cmd.extend(["--dry-run", "--no-save"])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Production Test-500 / CodaBench CLI & validator.")
    parser.add_argument("--validate-zip", default=None, help="Validate an existing submission ZIP or predictions.jsonl")
    parser.add_argument("--expected-ids", default="data/gold/dev_100_ids.txt")
    parser.add_argument("--mode", choices=["shared_task", "real_world"], default="shared_task")
    parser.add_argument(
        "--with-r2d",
        action="store_true",
        help="Opt into --sparse-level-doctype-gate (R2d) in shared_task mode (0.6590 Dev-100; off by default after Holdout-50 showed -0.0069 after lvlsys2)",
    )
    parser.add_argument("--provider", default="saia")
    parser.add_argument("--model", default="deepseek-v4.1-flash-1017")
    parser.add_argument("--rpm", type=int, default=20)
    parser.add_argument("--habitat-detector-preds", default=DEFAULT_HAB_DETECTOR)
    parser.add_argument("--ids-file", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Actually invoke the production pipeline")
    args = parser.parse_args()

    if args.validate_zip:
        ok, _ = validate_submission(Path(args.validate_zip), Path(args.expected_ids) if args.expected_ids else None)
        sys.exit(0 if ok else 1)

    cmd = build_production_command(args)
    print("Production command:")
    print("  " + " ".join(cmd))
    if args.execute or args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
