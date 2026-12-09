#!/usr/bin/env python3
"""
refine_corpus_pages.py
======================
Re-applies the page-level cleaning filters (src/data/page_filters.py) to the committed
data/domain_corpus/*.txt files, so the corpus deliverable matches the improved
data_pipeline.py without re-downloading ~9,000 PDF pages.

* Reports page / char / file counts before and after every cleaning step, combined with
  the original extraction numbers in results/corpus_statistics.json (raw PDF pages).
* --apply rewrites data/domain_corpus/*.txt with only the kept pages and writes
  data/generation/page_map.json (old page index -> new page index) so the page
  provenance of the instruction dataset stays valid.

Usage:
    python scripts/refine_corpus_pages.py            # dry run, prints stats
    python scripts/refine_corpus_pages.py --apply    # rewrite corpus + stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.page_filters import clean_pages, iter_pages  # noqa: E402

CORPUS = ROOT / "data" / "domain_corpus"
STATS = ROOT / "results" / "corpus_statistics.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    docs = {p.name: list(iter_pages(p.read_text(encoding="utf-8"))) for p in sorted(CORPUS.glob("*.txt"))}
    keep, steps = clean_pages(docs, already_length_filtered=True)

    orig = json.loads(STATS.read_text(encoding="utf-8"))
    raw_pages = orig["total_pages_extracted"]
    raw_chars = orig["total_chars_before_cleaning"]
    # The committed corpus is already length-filtered (<100 chars) by data_pipeline.py;
    # restate the raw extraction as step 0 so the table starts at the PDFs.
    table = [{"step": "0_raw_extraction", "pdfs": orig["total_pdfs_valid"], "txt_files": orig["total_pdfs_valid"],
              "pages": raw_pages, "chars": raw_chars}]
    first = steps[0]
    table.append({"step": "1a_length_filter_<100_chars", "txt_files": first["txt_files"], "pages": first["pages"],
                  "chars": first["chars"], "removed_pages": {"short": raw_pages - first["pages"]}})
    for s in steps[1:]:
        name = "1b_toc_boilerplate_filter" if s["step"].startswith("1_") else s["step"]
        table.append({**s, "step": name})

    prev = None
    for row in table:
        if prev is not None:
            row["pages_removed"] = prev["pages"] - row["pages"]
            row["chars_removed"] = prev["chars"] - row["chars"]
        prev = row
    biggest = max(table[1:], key=lambda r: r["pages_removed"])

    print(f"{'step':32s} {'files':>5s} {'pages':>7s} {'-pages':>7s} {'chars':>12s}")
    for r in table:
        print(f"{r['step']:32s} {r['txt_files']:5d} {r['pages']:7d} {r.get('pages_removed', 0):7d} {r['chars']:12,d}")
    print("Largest page reduction:", biggest["step"])

    per_doc = {d: {"pages_before": len(docs[d]), "pages_after": len(keep[d])} for d in docs}
    print(json.dumps(per_doc, indent=1))

    if args.apply:
        page_map = {}
        for d, idx in keep.items():
            (CORPUS / d).write_text("\n\n".join(docs[d][i] for i in idx), encoding="utf-8")
            page_map[d] = {str(old): new for new, old in enumerate(idx)}
        (ROOT / "data" / "generation").mkdir(parents=True, exist_ok=True)
        (ROOT / "data" / "generation" / "page_map.json").write_text(json.dumps(page_map), encoding="utf-8")
        orig["page_level_cleaning"] = {
            "method": "src/data/page_filters.py (length<100 chars, TOC dot-leader pages, exact SHA-256 + "
                      "normalized-text SHA-256 near-dup, langdetect per page)",
            "steps": table,
            "largest_page_reduction_step": biggest["step"],
            "per_document": per_doc,
        }
        final = table[-1]
        orig["final_corpus_pages"] = final["pages"]
        orig["final_corpus_size_chars"] = final["chars"]
        orig["final_corpus_chars_on_disk_with_separators"] = sum(
            (CORPUS / d).stat().st_size for d in docs)  # bytes, UTF-8
        STATS.write_text(json.dumps(orig, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Corpus rewritten; stats saved to", STATS)


if __name__ == "__main__":
    main()
