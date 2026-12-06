"""
page_filters.py
===============
Page-level cleaning filters shared by data_pipeline.py (fresh run from PDFs) and
scripts/refine_corpus_pages.py (re-applies the same filters to the committed corpus).

All three Part A Step 1 filters operate on individual PDF pages so that corpus statistics
can be reported as page counts before/after every step:

1. Length / boilerplate filter
   - drop pages with < MIN_PAGE_CHARS characters (blank pages, chapter dividers);
     100 chars ~ 15-20 words, i.e. less than two sentences -> no usable Q&A content.
   - drop table-of-contents pages (>= 3 dot-leader runs); they only list headings and
     page numbers and would otherwise leak "1.2.3 Topic . . . . 45" noise into the dataset.
2. Deduplication
   - exact: SHA-256 of the page text (global across all documents);
   - near-duplicate: SHA-256 of the page after lower-casing and stripping digits,
     punctuation and whitespace. This catches pages that repeat with only page numbers,
     running headers or table values changed (e.g. EC2 instance-spec tables that repeat
     for every instance family). Exact hashing alone found 0 duplicates because every
     page carries a different page number.
3. Language filter
   - langdetect (Google language-detection port, seeded for determinism) on EVERY page
     (the earlier version only sampled the first 5 pages of large manuals);
     a page is dropped when the most likely language is not English.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, Iterable, List, Tuple

MIN_PAGE_CHARS = 100
DOT_LEADER = re.compile(r"(?:\. ){4,}|\.{5,}")

try:
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except ImportError:  # pragma: no cover
    _HAS_LANGDETECT = False


def is_too_short(page: str) -> bool:
    return len(page.strip()) < MIN_PAGE_CHARS


def is_toc_page(page: str) -> bool:
    return len(DOT_LEADER.findall(page)) >= 3


def exact_hash(page: str) -> str:
    return hashlib.sha256(page.encode("utf-8")).hexdigest()


def normalized_hash(page: str) -> str:
    return hashlib.sha256(re.sub(r"[\d\W_]+", "", page.lower()).encode("utf-8")).hexdigest()


def is_english(page: str) -> bool:
    if not _HAS_LANGDETECT:
        raise RuntimeError("pip install langdetect==1.0.9")
    try:
        return detect(page[:2000]) == "en"
    except LangDetectException:
        return True  # no alphabetic signal (pure numbers/code) -> keep, nothing to judge


def _stats(docs: Dict[str, List[str]]) -> Dict[str, int]:
    return {
        "txt_files": sum(1 for p in docs.values() if p),
        "pages": sum(len(p) for p in docs.values()),
        "chars": sum(len(x) for p in docs.values() for x in p),
    }


def clean_pages(docs: Dict[str, List[str]], already_length_filtered: bool = False
                ) -> Tuple[Dict[str, List[int]], List[Dict]]:
    """
    docs: {doc_name: [page_text, ...]}
    Returns ({doc_name: kept original page indices}, step_stats list).
    Order: length/boilerplate -> dedup (exact + normalized) -> language.
    """
    steps: List[Dict] = []
    keep = {d: list(range(len(p))) for d, p in docs.items()}

    def view() -> Dict[str, List[str]]:
        return {d: [docs[d][i] for i in idx] for d, idx in keep.items()}

    steps.append({"step": "0_input", **_stats(view())})

    removed = {"short": 0, "toc": 0}
    for d in keep:
        new = []
        for i in keep[d]:
            pg = docs[d][i]
            if not already_length_filtered and is_too_short(pg):
                removed["short"] += 1
            elif is_toc_page(pg):
                removed["toc"] += 1
            else:
                new.append(i)
        keep[d] = new
    steps.append({"step": "1_length_and_toc_filter", **_stats(view()), "removed_pages": removed})

    seen_exact, seen_norm = set(), set()
    removed = {"exact_duplicate": 0, "near_duplicate": 0}
    for d in keep:
        new = []
        for i in keep[d]:
            pg = docs[d][i]
            he, hn = exact_hash(pg), normalized_hash(pg)
            if he in seen_exact:
                removed["exact_duplicate"] += 1
            elif hn in seen_norm:
                removed["near_duplicate"] += 1
            else:
                seen_exact.add(he)
                seen_norm.add(hn)
                new.append(i)
        keep[d] = new
    steps.append({"step": "2_deduplication", **_stats(view()), "removed_pages": removed})

    removed = {"non_english": 0}
    for d in keep:
        new = []
        for i in keep[d]:
            if is_english(docs[d][i]):
                new.append(i)
            else:
                removed["non_english"] += 1
        keep[d] = new
    steps.append({"step": "3_language_filter", **_stats(view()), "removed_pages": removed})
    return keep, steps


def iter_pages(text: str) -> Iterable[str]:
    """Pages in domain_corpus/*.txt are separated by a blank line (see data_pipeline.py)."""
    return text.split("\n\n")
