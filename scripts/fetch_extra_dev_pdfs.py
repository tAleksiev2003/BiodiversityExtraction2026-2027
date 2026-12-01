#!/usr/bin/env python3
"""
Fetch PDFs for the 800 extra gold dev records (course-provided gold, PDFs not
officially distributed). Pipeline: Semantic Scholar title match -> DOI +
openAccessPdf -> polite download. Separately stored (NOT in the official data
repo). Resume-safe via manifest; rate-limit aware (S2 public API ~100 req/5 min).
"""
from __future__ import annotations

import difflib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path("/Users/lennard/Code/biodiversity-extra-pdfs")
PDF_DIR = OUT / "pdfs"
GOLD = Path("/Users/lennard/Code/BiodiversityExtraction2026-2027-data/data/gold/dev.jsonl")
VALID = Path("/Users/lennard/Code/BiodiversityExtraction2026-2027-data/data/gold/dev_100_ids.txt")
SLEEP_LOOKUP = 3.2          # respect S2 public rate limits
SLEEP_DOWNLOAD = 2.0
MAX_BACKOFF = 90

PDF_DIR.mkdir(parents=True, exist_ok=True)


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


UNPAYWALL_EMAIL = "lennard.beker@student.tu-berlin.de"


def fetch_json(url: str, attempts: int = 5) -> dict | list | None:
    """Returns None on persistent throttling — callers must treat None as retryable."""
    delay = 8
    for _ in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"bio-extraction-research/1.0 ({UNPAYWALL_EMAIL})"})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 504):
                print(f"    rate-limited ({e.code}), waiting {delay}s …", flush=True)
                time.sleep(delay)
                delay = min(delay * 2, MAX_BACKOFF)
            else:
                print(f"    HTTP {e.code}", flush=True)
                return None
        except Exception as e:
            print(f"    {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    return None


def crossref_match(title: str, year) -> dict | None:
    """Crossref title search -> best-matching work with DOI. Generous polite limits."""
    q = urllib.parse.quote(title)
    u = f"https://api.crossref.org/works?query.title={q}&rows=3&mailto={UNPAYWALL_EMAIL}"
    res = fetch_json(u)
    if not res:
        return None
    items = (res.get("message") or {}).get("items") or []
    best = None
    best_ratio = 0.0
    for it in items:
        t = " ".join((it.get("title") or [""])[0].split()) if it.get("title") else ""
        ratio = difflib.SequenceMatcher(None, norm_title(title), norm_title(t)).ratio()
        if ratio > best_ratio:
            best, best_ratio = it, ratio
    if best is None or best_ratio < 0.80:
        return None
    year_ok = True
    try:
        cy = (best.get("issued", {}).get("date-parts") or [[None]])[0][0]
        year_ok = cy is None or str(cy) == str(year) or abs(int(cy) - int(year)) <= 1
    except Exception:
        pass
    if not year_ok:
        return None
    return {"doi": best.get("DOI"), "ratio": round(best_ratio, 2)}


def unpaywall_oa(doi: str) -> str | None:
    u = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={UNPAYWALL_EMAIL}"
    res = fetch_json(u)
    if not res:
        return None
    loc = res.get("best_oa_location") or {}
    return loc.get("url_for_pdf") or loc.get("url")


def download(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "bio-extraction-research/1.0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            data = r.read()
        if data[:4] != b"%PDF":
            return False
        dest.write_bytes(data)
        return True
    except Exception:
        return False


def main() -> None:
    valid = {l.strip() for l in VALID.read_text().splitlines() if l.strip()}
    records = []
    for line in GOLD.read_text().splitlines():
        if line.strip():
            o = json.loads(line)
            zid = o.get("zotitem_ptr_id") or o.get("id")
            if zid not in valid:
                records.append((zid, o))
    print(f"extra gold records: {len(records)}")

    manifest_path = OUT / "manifest.jsonl"
    done: dict[str, dict] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                o = json.loads(line)
                done[o["id"]] = o
    print(f"already processed: {len(done)}")

    stats = {"matched": 0, "downloaded": 0, "no_match": 0, "no_oa": 0, "dl_fail": 0, "skipped": 0}
    out = manifest_path.open("a", encoding="utf-8")
    try:
        for i, (zid, rec) in enumerate(records, 1):
            if zid in done and done[zid].get("status") in ("downloaded", "no_match", "no_oa", "dl_fail"):
                stats["skipped"] += 1
                continue
            title = (rec.get("bibtex_title") or "").strip()
            year = rec.get("bibtex_year") or rec.get("start_year") or ""
            if not title:
                continue
            entry = {"id": zid, "title": title[:160], "year": str(year)}
            # chain: Crossref title->DOI (generous limits), then Unpaywall DOI->OA PDF
            xref = crossref_match(title, year)
            if xref is None:
                entry["status"] = "no_match"
                stats["no_match"] += 1
            else:
                entry["doi"] = xref["doi"]
                oa = unpaywall_oa(xref["doi"])
                entry["oa_url"] = oa
                if oa:
                    dest = PDF_DIR / f"{zid}.pdf"
                    if dest.exists() or download(oa, dest):
                        entry["status"] = "downloaded"
                        entry["bytes"] = dest.stat().st_size if dest.exists() else 0
                        stats["downloaded"] += 1
                    else:
                        entry["status"] = "dl_fail"
                        stats["dl_fail"] += 1
                    time.sleep(SLEEP_DOWNLOAD)
                else:
                    entry["status"] = "no_oa"
                    stats["no_oa"] += 1
                stats["matched"] += 1
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            if i % 25 == 0:
                print(f"[{i}/{len(records)}] {stats}", flush=True)
            time.sleep(SLEEP_LOOKUP if entry.get("status") != "lookup_error_retryable" else 12)
    finally:
        out.close()
    print("FINAL:", stats)


if __name__ == "__main__":
    main()


def recovery_pass() -> None:
    """Second pass: smarter fetch for dl_fail/no_match entries recorded in the manifest."""
    import urllib.parse as up
    manifest = OUT / "manifest.jsonl"
    rows = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    by_id = {r["id"]: r for r in rows}
    stats = {"recovered": 0, "still_fail": 0, "s2_matched": 0, "s2_oa": 0}
    for idx, r in enumerate(rows, 1):
        zid = r["id"]
        dest = PDF_DIR / f"{zid}.pdf"
        if dest.exists():
            continue
        # (a) dl_fail: retry unpaywall but only accept url_for_pdf; S2 as second chance
        if r.get("status") == "dl_fail" and r.get("doi"):
            oa = unpaywall_oa(r["doi"])
            ufp = None
            if oa:
                u = fetch_json(f"https://api.unpaywall.org/v2/{up.quote(r['doi'])}?email={UNPAYWALL_EMAIL}")
                loc = (u or {}).get("best_oa_location") or {}
                ufp = loc.get("url_for_pdf")
            for url in filter(None, (ufp, (by_id[zid].get("s2_oa") if isinstance(by_id[zid].get("s2_oa"), str) else None))):
                if url and download(url, dest):
                    r["status"], r["recovered_via"] = "downloaded", url[:120]
                    stats["recovered"] += 1
                    break
            else:
                # S2 openAccessPdf as third chance for dl_fail
                q = up.quote(r["title"])
                s2 = fetch_json(f"https://api.semanticscholar.org/graph/v1/paper/search/match?query={q}&fields=title,externalIds,openAccessPdf")
                m = ((s2 or {}).get("data") or [None])[0]
                oa2 = ((m or {}).get("openAccessPdf") or {}).get("url") if m else None
                if oa2 and download(oa2, dest):
                    r["status"], r["recovered_via"] = "downloaded", oa2[:120]
                    r["s2_oa"] = oa2[:200]
                    stats["recovered"] += 1
                else:
                    stats["still_fail"] += 1
            time.sleep(SLEEP_DOWNLOAD)
        # (b) no_match: S2 retry with backoff-friendly pacing
        elif r.get("status") == "no_match":
            q = up.quote(r["title"])
            s2 = fetch_json(f"https://api.semanticscholar.org/graph/v1/paper/search/match?query={q}&fields=title,externalIds,openAccessPdf")
            m = ((s2 or {}).get("data") or [None])[0]
            if m and difflib.SequenceMatcher(None, norm_title(r["title"]), norm_title(m.get("title") or "")).ratio() >= 0.80:
                ext = m.get("externalIds") or {}
                r["doi"] = ext.get("DOI") or r.get("doi")
                oa2 = (m.get("openAccessPdf") or {}).get("url")
                stats["s2_matched"] += 1
                if oa2 and download(oa2, dest):
                    r["status"], r["s2_oa"] = "downloaded", oa2[:200]
                    stats["recovered"] += 1
                else:
                    r["status"], r["s2_oa"] = "no_oa_s2", (oa2 or "")[:200]
                    stats["s2_oa"] += 1
            time.sleep(max(SLEEP_LOOKUP, 4))
        if idx % 50 == 0:
            print(f"[{idx}/{len(rows)}] {stats}", flush=True)
            manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
    manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n")
    print("RECOVERY FINAL:", stats)


if __name__ == "__main__":
    main()
    recovery_pass()
