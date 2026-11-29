#!/usr/bin/env python3
"""
========================================================================================
EXECUTIVE SUMMARY: Evidence-Decoder pilot (two-stage architecture, Dev-25 subset)
========================================================================================
- Concept & Goal:
    Tests whether separating GROUNDING from CLASSIFICATION can label biodiversity
    papers more reliably than our single-call pipeline. Stage A (LLM, 1 call per
    paper) extracts verbatim evidence spans WITHOUT labels. Stage B (local, zero
    LLM) decodes labels from those spans by matching them against the label
    conventions of the most similar training papers. Hypothesis: the LLM is good at
    finding evidence but unreliable at respecting the database's label conventions;
    conventions are better applied mechanically from train gold statistics.
- How It Works:
    Stage A: replicates the AutoParser route of our pipeline (GROBID text unless
    GROBID finds <=3 body divs or keeps <65% of the raw text, then Marker), caps at
    16k characters, and asks the model ONLY for evidence spans: {"paper_id": ...,
    "spans": [{"type": "habitat|species|ecosystem_type|service|level", "quote":
    "...", "note": "..."}]}. Strict JSON, temperature 0, code fences stripped.
    Checkpointed after every paper (spans.jsonl, resume-safe).
    Stage B: builds a query from the spans (each quote weighted by its type
    frequency), retrieves the top-3 train papers with TF-IDF char n-grams
    (char_wb, 3-5, same style as our bilingual-knn) over the cached train texts,
    and decodes labels from the neighbours' gold labels: habitat = union with >=2/3
    neighbour agreement, biodiversity_level = union with >=1 support, ecosystem_type
    = category/term pairs by neighbour majority, ecosystem_service = union only when
    >=2/3 neighbours have services, taxa.species_group = majority, taxa names = from
    the most-similar neighbour restricted to the predicted group.
- Results on Dev Set:
    See outputs/evidence_decoder/report.md and docs/evidence_decoder_pilot.md
    (this pilot runs on a fixed 25-paper subset, so numbers are not directly
    comparable with full-100 leaderboard rows).
- Usage:
    Stage A (local, needs the HU bridge on 127.0.0.1:4000 or a tunnel):
        python3 scripts/evidence_decoder.py stage-a --limit 25
    Stage B + evaluation (on lenlenovo, needs train caches + gold):
        python3 scripts/evidence_decoder.py stage-b
    Both modes are independent; spans.jsonl is the hand-over file.
========================================================================================
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs/evidence_decoder"
SPANS_FILE = OUT_DIR / "spans.jsonl"
SEED = 42
N_PILOT = 25
MAX_CHARS = 16000
BRIDGE_URL = "http://127.0.0.1:4000/v1"
BRIDGE_KEY = "not-needed"
BRIDGE_MODEL = "hu-reasoning"
SPAN_TYPES = ("habitat", "species", "ecosystem_type", "service", "level")

STAGE_A_PROMPT = """You are an ecologist reading a biodiversity paper. Extract verbatim EVIDENCE from the text below — do NOT label or classify anything.

Find spans for these evidence types:
- habitat: passages naming the study region, ecosystem or habitat types of the study
- species: passages naming organisms studied (scientific or common names)
- ecosystem_type: passages describing the biotope classification of the study area
- service: passages about ecosystem services the study examines or measures
- level: passages about which levels of biodiversity the study examines (species richness, community composition, habitat diversity, functional traits, genetics, structure, phylogeny)

Rules:
- Every quote must be copied VERBATIM from the text (3 to 60 words, no "...").
- Extract only what the text supports. Quality over quantity; an empty spans list is valid.
- Answer with ONE JSON object only, no markdown, no code fences: {"paper_id": "<id>", "spans": [{"type": "...", "quote": "...", "note": "<max 8 words why>"}]}
"""


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------- Stage A input


def route_text(zot_id: str) -> tuple[str, str]:
    """Replicates the AutoParser route and returns (router_choice, capped_text)."""
    py_candidates = [
        REPO_ROOT / f"data/parsed_text/dev_full/{zot_id}.txt",
        REPO_ROOT / f"data/parsed_text/dev/{zot_id}.txt",
    ]
    py_text = ""
    for cand in py_candidates:
        if cand.exists():
            py_text = cand.read_text(errors="ignore")
            break

    grobid_path = REPO_ROOT / f"data/parsed_text/grobid_dev/{zot_id}.tei.xml"
    marker_path = REPO_ROOT / f"data/parsed_text/marker_dev/{zot_id}.md"

    g_divs, g_text = 0, ""
    if grobid_path.exists():
        g_xml = grobid_path.read_text(errors="ignore")
        g_divs = len(re.findall(r"<div[\s>]", g_xml))
        g_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", g_xml)).strip()

    use_marker = g_divs <= 3 or (len(g_text) / max(1, len(py_text))) < 0.65
    if use_marker and marker_path.exists():
        return "marker", marker_path.read_text(errors="ignore")[:MAX_CHARS]
    if g_text:
        return "grobid", g_text[:MAX_CHARS]
    if marker_path.exists():  # scan fallback: no GROBID file at all
        return "marker", marker_path.read_text(errors="ignore")[:MAX_CHARS]
    return "none", py_text[:MAX_CHARS]


def call_bridge(text: str, paper_id: str, base_url: str, model: str) -> dict:
    """Single Stage-A LLM call; returns the parsed JSON object (raises on failure)."""
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "user", "content": f"paper_id: {paper_id}\n\n{STAGE_A_PROMPT}\n\n## Text\n<<<\n{text}\n>>>"}
            ],
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {BRIDGE_KEY}"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.load(resp)
    raw = body["choices"][0]["message"]["content"] or ""
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        raise ValueError(f"no JSON object in model answer: {raw[:200]!r}")
    obj = json.loads(match.group(0))
    obj["paper_id"] = paper_id  # trust the id we sent, not the model
    return obj


def stage_a(args: argparse.Namespace) -> None:
    """Extracts evidence spans for the pilot papers (checkpointed, resume-safe)."""
    ids = [line.strip() for line in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if line.strip()]
    pilot = sorted(random.Random(SEED).sample(ids, min(N_PILOT, len(ids))))
    done: set[str] = set()
    if SPANS_FILE.exists():
        for line in SPANS_FILE.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["paper_id"])
    todo = [z for z in pilot if z not in done][: args.limit] if args.limit else [z for z in pilot if z not in done]
    print(f"pilot papers: {len(pilot)} | already done: {len(done)} | to process: {len(todo)}")

    for i, zid in enumerate(todo, 1):
        router, text = route_text(zid)
        if len(text.strip()) < 200:
            print(f"[{i}/{len(todo)}] {zid}: no usable text ({router}), empty spans")
            with SPANS_FILE.open("a") as fh:
                fh.write(json.dumps({"paper_id": zid, "router": router, "spans": []}) + "\n")
            continue
        try:
            obj = call_bridge(text, zid, args.base_url, args.model)
            obj["router"] = router
            with SPANS_FILE.open("a") as fh:
                fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(todo)}] {zid}: {len(obj.get('spans', []))} spans via {router}")
        except Exception as exc:  # noqa: BLE001 — pilot: log and continue, checkpoint keeps the rest
            print(f"[{i}/{len(todo)}] {zid}: FAILED {type(exc).__name__}: {str(exc)[:120]}")
        time.sleep(1)


# ---------------------------------------------------------------- Stage B decode


def load_train_docs() -> tuple[list[str], list[str]]:
    """Loads the cached train texts; ids come from the '<id>_p2.txt' file names."""
    train_dir = REPO_ROOT / "data/parsed_text/train"
    ids, docs = [], []
    for path in sorted(glob.glob(str(train_dir / "*.txt"))):
        ids.append(Path(path).name.split("_")[0])
        docs.append(Path(path).read_text(errors="ignore")[:12000])
    return ids, docs


def decode(neighbours: list[dict], span_types: Counter) -> dict:
    """Applies the Stage-B label rules to the gold labels of the top-3 neighbours."""
    from collections import Counter as C  # local import keeps the module header lean

    n = len(neighbours)
    pred: dict = {"habitat": [], "biodiversity_level": [], "ecosystem_type": [], "taxa": [], "ecosystem_service": []}

    # habitat: union with >=2/3 neighbour agreement
    hab_votes = C(h for nb in neighbours for h in (nb.get("habitat") or []))
    pred["habitat"] = sorted(h for h, c in hab_votes.items() if c * 3 >= 2 * n)

    # biodiversity_level: union with >=1 support (recall-first, our weakest field)
    lvl_votes = C(l for nb in neighbours for l in (nb.get("biodiversity_level") or []))
    pred["biodiversity_level"] = sorted(lvl_votes)

    # ecosystem_type: category/term pairs by neighbour majority
    pair_votes = C(
        (str(e.get("category") or "").strip(), str(e.get("term")).strip() if e.get("term") else None)
        for nb in neighbours
        for e in (nb.get("ecosystem_type") or [])
    )
    pred["ecosystem_type"] = [
        {"category": cat, "term": term} for (cat, term), c in pair_votes.items() if c * 3 >= 2 * n and cat
    ]

    # ecosystem_service: union only when >=2/3 of the neighbours have any services
    neigh_with_services = sum(1 for nb in neighbours if nb.get("ecosystem_service"))
    if neigh_with_services * 3 >= 2 * n:
        pairs = C(
            (str(e.get("category") or "").strip(), str(e.get("term")).strip() if e.get("term") else None)
            for nb in neighbours
            for e in (nb.get("ecosystem_service") or [])
        )
        pred["ecosystem_service"] = [
            {"category": cat, "term": term} for (cat, term), c in pairs.items() if c >= 1 and cat
        ]

    # taxa: species_group by majority; names from the most-similar neighbour
    grp_votes = C(g for nb in neighbours for t in (nb.get("taxa") or []) for g in [t.get("species_group")] if g)
    top1 = neighbours[0]
    taxa_out = []
    for grp, c in grp_votes.most_common():
        if c * 3 < 2 * n:
            continue
        names = [
            (str(t.get("scientific_name") or "").strip() or None, str(t.get("german_name") or "").strip() or None)
            for t in (top1.get("taxa") or [])
            if t.get("species_group") == grp
        ]
        sci = next((s for s, _ in names if s), None)
        ger = next((g for _, g in names if g), None)
        taxa_out.append({"species_group": grp, "scientific_name": sci, "german_name": ger, "collective_term": False})
    pred["taxa"] = taxa_out
    return pred


def stage_b(args: argparse.Namespace) -> None:
    """Decodes labels from the spans and writes predictions + metrics + report."""
    sys.path.insert(0, str(REPO_ROOT))
    from src.evaluation.evaluator import evaluate_predictions, load_jsonl_by_id  # noqa: E402
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
    from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402
    import numpy as np  # noqa: E402
    from collections import Counter as C  # noqa: E402

    gold = load_jsonl_by_id(REPO_ROOT / "data/gold/dev.jsonl")
    train_gold = load_jsonl_by_id(REPO_ROOT / "data/gold/train.jsonl")
    dev_ids = [l.strip() for l in (REPO_ROOT / "data/gold/dev_100_ids.txt").read_text().splitlines() if l.strip()]
    pilot = sorted(random.Random(SEED).sample(dev_ids, min(N_PILOT, len(dev_ids))))

    spans: dict[str, dict] = {}
    for line in SPANS_FILE.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            spans[obj["paper_id"]] = obj
    todo = [z for z in pilot if z in spans]
    print(f"spans available for {len(todo)}/{len(pilot)} pilot papers")

    # Best-run predictions for the like-for-like comparison (same subset).
    best_path = glob.glob(
        str(REPO_ROOT / "outputs/architectures/llm_rag_sections_saia_deepseek-v4.1-flash-1017_autoparser_ctaxa_v4_biknn/*_predictions.jsonl")
    )
    best = load_jsonl_by_id(Path(best_path[0])) if best_path else {}

    # TF-IDF char-n-gram index over the train texts (bilingual-knn style).
    train_ids, train_docs = load_train_docs()
    vec = TfidfVectorizer(max_features=20000, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    matrix = vec.fit_transform(train_docs)

    predictions = {}
    for zid in todo:
        obj = spans[zid]
        quotes, weights = [], []
        type_counts = C(s.get("type") for s in obj.get("spans", []))
        for s in obj.get("spans", []):
            q = str(s.get("quote") or "").strip()
            if len(q.split()) >= 3:
                quotes.append(q)
                weights.append(1 + type_counts.get(s.get("type"), 0))
        if quotes:
            query = " ".join(q for q, w in zip(quotes, weights) for _ in range(w))
            sims = cosine_similarity(vec.transform([query]), matrix).ravel()
            top_idx = np.argsort(-sims)[:3]
            neighbours = [train_gold.get(train_ids[int(i)], {}) for i in top_idx]
        else:
            neighbours = []
        pred = decode(neighbours, type_counts) if neighbours else {
            k: ([] if k != "taxa" else []) for k in ("habitat", "biodiversity_level", "ecosystem_type", "taxa", "ecosystem_service")
        }
        pred["zotitem_ptr_id"] = zid
        predictions[zid] = pred

    ids_set = set(todo)
    mine = evaluate_predictions(gold, predictions, filter_ids=ids_set)
    best_run = evaluate_predictions(gold, best, filter_ids=ids_set)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "predictions.jsonl").open("w") as fh:
        for zid in todo:
            fh.write(json.dumps(predictions[zid], ensure_ascii=False) + "\n")
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(
            {"pilot_papers": todo, "decoder": mine, "best_run_same_subset": best_run, "generated_utc": utc()},
            ensure_ascii=False,
            indent=2,
        )
    )
    print("\n=== decoder vs best run (same 25 papers) ===")
    print("%-26s %8s %8s %8s" % ("field", "decoder", "best run", "delta"))
    for f in mine["fields"]:
        d, b = mine["fields"][f]["f1"], best_run["fields"][f]["f1"]
        print("%-26s %8.3f %8.3f %+8.3f" % (f, d, b, d - b))
    print("C1      %.4f vs %.4f" % (mine["c1_macro_f1"], best_run["c1_macro_f1"]))
    print("C1+C2b  %.4f vs %.4f" % (mine["c2b_macro_f1"], best_run["c2b_macro_f1"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evidence-Decoder pilot (Stage A local LLM / Stage B local decode)")
    parser.add_argument("mode", choices=["stage-a", "stage-b"])
    parser.add_argument("--limit", type=int, default=None, help="Stage A: process at most N new papers")
    parser.add_argument("--resume", action="store_true", default=True, help="Stage A: skip papers already in spans.jsonl (default)")
    parser.add_argument("--base-url", default=BRIDGE_URL, help="OpenAI-compatible endpoint for Stage A")
    parser.add_argument("--model", default=BRIDGE_MODEL, help="Model id for Stage A")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "stage-a":
        stage_a(args)
    else:
        stage_b(args)


if __name__ == "__main__":
    main()
