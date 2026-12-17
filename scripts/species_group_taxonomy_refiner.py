#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Biological Taxonomy Auditor & Refiner for `taxa.species_group`
========================================================================================
- Purpose:
    Generalizable, zero-overfitting Stage-2 refiner targeting the largest remaining C1
    classification bottleneck on dense full-document biodiversity papers:
    `taxa.species_group` (16 official biological taxonomy classes).

    Addresses systematic taxonomy confusions observed across LLMs without any Dev-specific
    rules:
      - `Gefäßpflanzen` (vascular plants: angiosperms, conifers, ferns, grasses, trees)
        vs. `Andere Pflanzen` (algae / Phytoplankton / Characeae / macroalgae / generic plants)
        vs. `Moose` (bryophytes, Sphagnum, liverworts)
        vs. `Flechten` (lichens)
      - `Insekten` (Hexapoda/Insecta) vs. `Andere Wirbellose` (spiders, mollusks, crustaceans,
        worms, nematodes, zooplankton)
      - `Pilze` (fungi, mycorrhiza) vs. `Bakterien` (bacteria, cyanobacteria, microbiome)
        vs. `Archaeen` vs. `Protisten` / `Protozoen`

- Input & Context:
    Reuses OCR Quality-Fallback (GROBID -> Marker -> Full) + Reference stripping +
    `[DOCUMENT CHAPTER OUTLINE]` TOC for long documents (>60k chars) + 48k Head+Mid+Tail.

- Output:
    Writes checkpointed refined predictions JSONL + CodaBench ZIP and automatically runs
    dual evaluation on `dev.jsonl` (`v1_old`), `dev_new.jsonl` (`v2_new`), and
    `dev_merged.jsonl` (`v2_merged`).
========================================================================================
"""

from __future__ import annotations

import argparse
import json
import re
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

SPECIES_GROUP_DEFINITIONS = """
Official `taxa.species_group` taxonomy (ONLY use these exact 16 German strings):
1. "Gefäßpflanzen": Vascular plants ONLY — flowering plants (Angiosperms, grasses, herbs, shrubs, broadleaved trees), conifers (Gymnosperms), ferns (Pteridophyta), horsetails, clubmosses. Do NOT put algae, mosses, or lichens here!
2. "Andere Pflanzen": Non-vascular plants / algae NOT covered by Moose or Flechten — green/red/brown algae, diatoms (Kieselalgen/Bacillariophyta), Characeae (Armleuchteralgen), phytoplankton, macroalgae, or explicitly generic non-specified plant/flora references where vascular vs. non-vascular is unclear.
3. "Moose": Bryophytes (Laubmoose, Lebermoose, Hornmoose, Sphagnum / Torfmoose).
4. "Flechten": Lichens (Lichenes, Krusten-/Blatt-/Strauchflechten).
5. "Pilze": Fungi (macrofungi, microfungi, mycorrhiza, yeasts, fungal pathogens, Pilzarten).
6. "Bakterien": Bacteria (including cyanobacteria / Blaualgen, soil/gut bacterial microbiome, actinobacteria).
7. "Archaeen": Archaea (Archaebacteria, methanogens, Thaumarchaeota, etc.).
8. "Protisten": Protists (eukaryotic microbes such as amoebae, flagellates, ciliates, oomycetes, dinoflagellates when framed as protists).
9. "Protozoen": Protozoa (heterotrophic unicellular eukaryotes, testate amoebae, ciliates, foraminifera when framed as protozoa).
10. "Insekten": Insects (Hexapoda/Insecta ONLY: beetles/Coleoptera, butterflies/moths/Lepidoptera, bees/wasps/ants/Hymenoptera, flies/midges/Diptera, dragonflies/Odonata, grasshoppers/Orthoptera, true bugs/Hemiptera, mayflies/stoneflies/caddisflies/EPT).
11. "Andere Wirbellose": Non-insect invertebrates — spiders/mites/ticks (Arachnida), crustaceans/zooplankton (Crustacea, Copepoda, Cladocera/Daphnia), mollusks (snails, mussels, Bivalvia, Gastropoda), worms (earthworms/Annelida, Nematoda), springtails (Collembola when non-insect soil fauna), millipedes/centipedes, corals/cnidarians, echinoderms.
12. "Fische": Fish (Osteichthyes, Chondrichthyes, Agnatha, freshwater & marine fish species).
13. "Amphibien und Reptilien": Amphibians (frogs, toads, newts, salamanders) and reptiles (lizards, snakes, turtles).
14. "Vögel": Birds (Aves, breeding birds, waterbirds, raptors, songbirds).
15. "Säugetiere": Mammals (Mammalia: bats, rodents, ungulates, carnivores, marine mammals, livestock if studied ecologically).
16. "Andere": Organisms that clearly do not fit any of the 15 groups above (e.g., viruses/bacteriophages, generic "soil microbes/microorganisms" where bacteria vs. fungi are not distinguished, or broad unspecified "wildlife/fauna/biota").
""".strip()


class _MockSpeciesClient:
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps({
            "species_groups": [
                {"group": "Gefäßpflanzen", "quote": "mock quote for vascular plants"}
            ]
        })


def build_prompts(doc_text: str, current_groups: list[str]) -> tuple[str, str]:
    sys_prompt = (
        "You are an expert biodiversity & taxonomy annotator auditing `taxa.species_group` "
        "for a scientific paper or report.\n"
        "Your task: Identify ALL taxonomic groups that are actually studied, sampled, monitored, "
        "assessed, or substantively analyzed in this document.\n"
        "Strict rules:\n"
        "1. Only include groups actually investigated or substantively discussed in the study's "
        "ecosystem/data — do NOT include groups mentioned only as passing background analogies or "
        "exclusively in bibliography/references.\n"
        "2. Strictly respect biological taxonomy boundaries (especially: algae/phytoplankton -> "
        "'Andere Pflanzen', bryophytes/Sphagnum -> 'Moose', lichens -> 'Flechten', vascular plants -> "
        "'Gefäßpflanzen'; spiders/mollusks/crustaceans/worms -> 'Andere Wirbellose' NOT 'Insekten').\n"
        "3. Audit the Stage-1 candidate list critically: KEEP valid groups, CORRECT misclassified "
        "groups (e.g. if Stage-1 put mosses/algae into 'Gefäßpflanzen' when no vascular plants were "
        "studied, move them to 'Moose'/'Andere Pflanzen'), DROP unsupported hallucinations, and ADD "
        "genuinely studied groups that Stage-1 missed.\n"
        "4. Every returned group MUST include a short verbatim evidence quote from the document.\n"
        "5. Return ONLY valid JSON with schema:\n"
        '   {"species_groups": [{"group": "<exact allowed German label>", "quote": "<short verbatim quote>"}]}\n\n'
        + SPECIES_GROUP_DEFINITIONS
    )
    user_prompt = (
        f"Stage-1 candidate `taxa.species_group`: {json.dumps(current_groups, ensure_ascii=False)}\n\n"
        "--- DOCUMENT TEXT (Head+Mid+Tail, References stripped) ---\n"
        f"{doc_text}\n"
        "--- END DOCUMENT ---\n\n"
        "Return ONLY the JSON object."
    )
    return sys_prompt, user_prompt


def _extract_existing_groups(rec: dict[str, Any]) -> list[str]:
    groups = []
    seen = set()
    for t in rec.get("taxa") or []:
        g = (t.get("species_group") or "").strip() if isinstance(t, dict) else ""
        if g and g not in seen:
            seen.add(g)
            groups.append(g)
    return sorted(groups)


def _apply_refined_groups(base_rec: dict[str, Any], refined_groups: list[str]) -> dict[str, Any]:
    """Updates `taxa` to match `refined_groups` while preserving scientific/german names for kept groups."""
    out = json.loads(json.dumps(base_rec))
    refined_set = set(refined_groups)
    old_taxa = out.get("taxa") or []
    new_taxa: list[dict[str, Any]] = []
    covered: set[str] = set()
    for t in old_taxa:
        if not isinstance(t, dict):
            continue
        g = (t.get("species_group") or "").strip()
        if g in refined_set:
            new_taxa.append(t)
            covered.add(g)
    for g in sorted(refined_set - covered):
        new_taxa.append({"species_group": g, "scientific_name": None, "german_name": None})
    out["taxa"] = new_taxa
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Biological Taxonomy Auditor for taxa.species_group")
    ap.add_argument("--base-preds", required=True, help="Input predictions JSONL")
    ap.add_argument("--provider", default="saia", choices=list(PROVIDERS.keys()))
    ap.add_argument("--model", default="deepseek-v4.1-flash-1017")
    ap.add_argument("--out-prefix", required=True, help="Output prefix (writes _checkpoint.jsonl, _predictions.jsonl, .zip)")
    ap.add_argument("--max-chars", type=int, default=48000)
    ap.add_argument("--rpm", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    spec = load_field_spec()
    allowed_groups = set(spec["taxa"]["subfields"]["species_group"]["values"])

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
        _MockSpeciesClient()
        if args.dry_run
        else OpenAICompatClient(provider=args.provider, model=args.model, temperature=0.0, rpm=args.rpm)
    )

    t0 = time.time()
    for idx, doc_id in enumerate(doc_ids, 1):
        if doc_id in done:
            continue
        base_rec = base_by_id[doc_id]
        cur_groups = _extract_existing_groups(base_rec)
        raw_text, src_tag = load_best_paper_text(REPO_ROOT / "data", doc_id)
        doc_text = strip_references_and_hmt(raw_text, max_chars=args.max_chars)
        sys_p, usr_p = build_prompts(doc_text, cur_groups)

        refined_groups = list(cur_groups)
        raw_resp = ""
        try:
            raw_resp = client.chat(sys_p, usr_p)
            parsed = extract_json_block(raw_resp)
            if isinstance(parsed, dict) and isinstance(parsed.get("species_groups"), list):
                cand = []
                for item in parsed["species_groups"]:
                    if isinstance(item, dict):
                        g = (item.get("group") or item.get("species_group") or item.get("value") or "").strip()
                        q = (item.get("quote") or "").strip()
                    elif isinstance(item, str):
                        g, q = item.strip(), ""
                    else:
                        g, q = "", ""
                    if g in allowed_groups and g not in cand:
                        if args.dry_run or not q or verify_quote_in_text(q, doc_text, min_ratio=0.72) or g in cur_groups:
                            cand.append(g)
                refined_groups = sorted(cand)
        except Exception as e:
            print(f"[{idx:3d}/{len(doc_ids)}] {doc_id} WARN error={e!r} -> keeping base groups")

        updated = _apply_refined_groups(base_rec, refined_groups)
        done[doc_id] = updated
        with open(out_ckpt, "a", encoding="utf-8") as f:
            f.write(json.dumps(updated, ensure_ascii=False) + "\n")

        added = sorted(set(refined_groups) - set(cur_groups))
        dropped = sorted(set(cur_groups) - set(refined_groups))
        print(
            f"[{idx:3d}/{len(doc_ids)}] {doc_id} | src={src_tag} | "
            f"base={len(cur_groups)} -> new={len(refined_groups)} | +{added} -{dropped}",
            flush=True,
        )

    # Write final sorted predictions + ZIP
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
