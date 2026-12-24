#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Guideline-Anchored Full-Text Auditor for `biodiversity_level`
========================================================================================
- Purpose:
    Generalizable, zero-overfitting Stage-2 auditor targeting the single largest
    remaining C1 bottleneck in the 0.7503 flagship (`biodiversity_level` = 0.638 vs.
    `habitat` = 0.864, `eco_cat` = 0.853, `species_group` = 0.730).

    Uses the exact 7 official German biodiversity-level definitions (from the shared
    task schema & ecological annotation guidelines) over full-document context
    (GROBID -> Marker OCR quality-fallback, References stripped, `[DOCUMENT CHAPTER
    OUTLINE]` TOC for long reports/books, 64k Head+Mid+Tail) with verbatim quote
    verification.

    Designed to participate cleanly in symmetric 2/N consensus voting alongside the
    Stage-1 runs (no Dev tuning, no per-paper rules).

- Usage:
    .venv/bin/python scripts/biodiversity_level_guideline_auditor.py \
      --base-preds outputs/v2_new/g10_v2new_flagship_07503_predictions.jsonl \
      --provider saia --model deepseek-v4.1-flash-1017 \
      --out-prefix outputs/v2_new/g10_v2new_flagship_lvl_guideline_auditor
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hierarchical_ecoterm_and_level_refiner import (
    load_best_paper_text,
    strip_references_and_hmt,
    verify_quote_in_text,
)
from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id
from src.models.architectures.llm_zeroshot_guidelines import (
    OpenAICompatClient,
    PROVIDERS,
    extract_json_block,
    load_field_spec,
)

LEVEL_GUIDELINE_DEFINITIONS = """
Official `biodiversity_level` values (ONLY use these exact 7 German strings):
1. "Artenvielfalt":
   - HOW MANY species / species diversity metrics: species richness (Artenzahl, Artenreichtum),
     Shannon / Simpson / alpha / gamma diversity, species counts, species-area curves, or
     explicit assessment of species diversity across sites/treatments/time.
2. "Zusammensetzung der Artengemeinschaft":
   - WHICH species make up the community: community composition (Artenspektrum, Artengemeinschaft,
     Zönose), species turnover / beta-diversity, ordination (NMDS, PCA, CCA, RDA, PERMANOVA),
     shifts in species identity or relative abundances/dominance structure, indicator species assemblages.
3. "Funktionelle Diversität":
   - Diversity of functional traits, functional groups, ecological guilds, trophic groups/levels,
     trait-based metrics (CWM, FRic, FEve, FDiv, Rao's Q), or functional roles in ecosystem processes
     (e.g. pollinators, decomposers, feeding guilds, life-history traits).
4. "Genetische Diversität":
   - Within-species genetic variation: alleles, haplotypes, heterozygosity, microsatellites, SNPs,
     AFLP, population genetics, genetic differentiation (F_ST), inbreeding, gene flow, genetic structure.
   - NOTE: Pure DNA metabarcoding used ONLY to identify species names without analyzing intraspecific
     genetic diversity is NOT "Genetische Diversität".
5. "Habitatdiversität":
   - Diversity of habitats, biotopes, microhabitats, or landscape heterogeneity / habitat mosaic
     (Lebensraumvielfalt, Biotopvielfalt, Habitatheterogenität, landscape diversity indices).
6. "Strukturelle Diversität":
   - Physical / spatial / vertical / horizontal structural complexity of vegetation, forest stands,
     soil, or aquatic habitats (e.g., canopy/layering structure, deadwood/Totholz, age/DBH classes,
     stand structure, riverbed hydromorphology, structural heterogeneity).
7. "Phylogenetische Diversität":
   - Evolutionary / phylogenetic relatedness across taxa: Faith's PD, MPD, MNTD, phylogenetic
     beta-diversity, phylogenetic trees used to quantify biodiversity.
""".strip()


class _MockLevelClient:
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps({
            "biodiversity_level": [
                {"value": "Artenvielfalt", "quote": "mock quote species richness"}
            ]
        })


def build_prompts(doc_text: str) -> tuple[str, str]:
    sys_prompt = (
        "You are an expert biodiversity annotator extracting `biodiversity_level` from a "
        "scientific paper, book chapter, or environmental report.\n"
        "Your task: Identify ALL aspects of biodiversity (`biodiversity_level`) that are "
        "actually investigated, measured, modeled, or substantively assessed in this document.\n"
        "Strict guideline rules:\n"
        "1. Distinguish carefully between 'Artenvielfalt' (HOW MANY species — richness/diversity "
        "indices) and 'Zusammensetzung der Artengemeinschaft' (WHICH species — community "
        "composition, turnover, ordination, relative abundance structure). Many ecological "
        "studies analyze BOTH — include both when both are substantively analyzed.\n"
        "2. Do NOT over-emit: if a study only measures abiotic variables, policy/management "
        "without analyzing a biodiversity dimension, or only mentions a term in passing or in "
        "the references, return an empty list `[]` or omit that label.\n"
        "3. Every returned label MUST be backed by a short verbatim evidence quote from the "
        "document text (copied directly, 5-25 words).\n"
        "4. Return ONLY valid JSON with exact schema:\n"
        '   {"biodiversity_level": [{"value": "<exact allowed German label>", "quote": "<short verbatim quote>"}]}\n\n'
        + LEVEL_GUIDELINE_DEFINITIONS
    )
    user_prompt = (
        "--- DOCUMENT TEXT (Head+Mid+Tail + Chapter Outline, References stripped) ---\n"
        f"{doc_text}\n"
        "--- END DOCUMENT ---\n\n"
        "Return ONLY the JSON object."
    )
    return sys_prompt, user_prompt


def main() -> None:
    ap = argparse.ArgumentParser(description="Guideline-Anchored Full-Text Auditor for biodiversity_level")
    ap.add_argument("--base-preds", required=True, help="Input predictions JSONL")
    ap.add_argument("--provider", default="saia", choices=list(PROVIDERS.keys()))
    ap.add_argument("--model", default="deepseek-v4.1-flash-1017")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (writes _checkpoint.jsonl, _predictions.jsonl, .zip)")
    ap.add_argument("--max-chars", type=int, default=64000)
    ap.add_argument("--rpm", type=int, default=18)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    spec = load_field_spec()
    allowed_levels = set(spec["biodiversity_level"]["values"])

    base_by_id = load_jsonl_by_id(args.base_preds)
    doc_ids = sorted(base_by_id.keys())

    out_ckpt = Path(f"{args.out_prefix}_checkpoint.jsonl")
    out_preds = Path(f"{args.out_prefix}_predictions.jsonl")
    out_zip = Path(f"{args.out_prefix}.zip")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict[str, Any]] = {}
    if out_ckpt.exists():
        with open(out_ckpt, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        if "zotitem_ptr_id" in r:
                            done[r["zotitem_ptr_id"]] = r
                    except json.JSONDecodeError:
                        continue
        print(f"Resuming from checkpoint: {len(done)}/{len(doc_ids)} already done.")

    client = (
        _MockLevelClient()
        if args.dry_run
        else OpenAICompatClient(provider=args.provider, model=args.model, temperature=0.0, rpm=args.rpm)
    )

    t0 = time.time()
    for idx, doc_id in enumerate(doc_ids, 1):
        if doc_id in done:
            continue
        base_rec = json.loads(json.dumps(base_by_id[doc_id]))
        cur_lvls = sorted(set(base_rec.get("biodiversity_level") or []))
        raw_text, src_tag = load_best_paper_text(REPO_ROOT / "data", doc_id)
        doc_text = strip_references_and_hmt(raw_text, max_chars=args.max_chars)
        sys_p, usr_p = build_prompts(doc_text)

        new_lvls = list(cur_lvls)
        try:
            raw_resp = client.chat(sys_p, usr_p)
            parsed = extract_json_block(raw_resp)
            if isinstance(parsed, dict) and isinstance(parsed.get("biodiversity_level"), list):
                cand: list[str] = []
                for item in parsed["biodiversity_level"]:
                    if isinstance(item, dict):
                        v = (item.get("value") or item.get("level") or "").strip()
                        q = (item.get("quote") or "").strip()
                    elif isinstance(item, str):
                        v, q = item.strip(), ""
                    else:
                        v, q = "", ""
                    if v in allowed_levels and v not in cand:
                        if args.dry_run or not q or verify_quote_in_text(q, doc_text, min_ratio=0.70):
                            cand.append(v)
                new_lvls = sorted(cand)
        except Exception as e:
            print(f"[{idx:3d}/{len(doc_ids)}] {doc_id} WARN error={e!r} -> keeping base levels")

        base_rec["biodiversity_level"] = new_lvls
        done[doc_id] = base_rec
        with open(out_ckpt, "a", encoding="utf-8") as f:
            f.write(json.dumps(base_rec, ensure_ascii=False) + "\n")

        added = sorted(set(new_lvls) - set(cur_lvls))
        dropped = sorted(set(cur_lvls) - set(new_lvls))
        print(
            f"[{idx:3d}/{len(doc_ids)}] {doc_id} | src={src_tag} | "
            f"base={len(cur_lvls)} -> new={len(new_lvls)} | +{added} -{dropped}",
            flush=True,
        )

    with open(out_preds, "w", encoding="utf-8") as f:
        for doc_id in doc_ids:
            f.write(json.dumps(done[doc_id], ensure_ascii=False) + "\n")
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_preds, arcname="predictions.jsonl")

    elapsed = time.time() - t0
    print(f"\nDONE in {elapsed:.1f}s -> {out_preds} & {out_zip}")

    dev_set = set(doc_ids)
    for label, gpath in [
        ("v1_old   (dev.jsonl)       ", REPO_ROOT / "data/gold/dev.jsonl"),
        ("v2_new   (dev_new.jsonl)   ", REPO_ROOT / "data/gold/dev_new.jsonl"),
        ("v2_merged(dev_merged.jsonl)", REPO_ROOT / "data/gold/dev_merged.jsonl"),
    ]:
        if gpath.exists():
            gold = load_jsonl_by_id(gpath)
            res = evaluate_predictions(gold, done, filter_ids=dev_set)
            fl = res["fields"]
            print(
                f"  {label} | C1={res['c1_macro_f1']:.4f} | C1+C2b={res['c2b_macro_f1']:.4f} "
                f"| hab={fl['habitat']['f1']:.3f} lvl={fl['biodiversity_level']['f1']:.3f} "
                f"eco={fl['ecosystem_type.category']['f1']:.3f}/{fl['ecosystem_type.term']['f1']:.3f} "
                f"spg={fl['taxa.species_group']['f1']:.3f}"
            )


if __name__ == "__main__":
    main()
