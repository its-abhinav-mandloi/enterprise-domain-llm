#!/usr/bin/env python3
"""
Part A Step 1 data pipeline: download -> extract page-by-page -> clean -> domain_corpus/*.txt.

Cleaning is page-level (src/data/page_filters.py) so page/char/file counts can be reported
before and after every step:
  1. length (<100 chars) + table-of-contents filter
  2. exact SHA-256 + normalised-text SHA-256 near-duplicate removal (global)
  3. langdetect language filter on every page

The instruction dataset (Part B1) is NOT built here any more; see
scripts/select_generation_windows.py -> LLM generation -> scripts/build_instruction_dataset.py
-> scripts/audit_instruction_dataset.py.
"""

import os
import re
import json
import csv
import hashlib
import random
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

warnings.filterwarnings("ignore")

import fitz  # pymupdf
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data.page_filters import clean_pages, MIN_PAGE_CHARS  # page-level length/TOC, dedup, language

# ── Paths (portable relative to repository root) ─────────────────────────────
BASE = Path(__file__).resolve().parent
RAW_PDF_DIR = BASE / "data" / "raw_pdfs"
EXTRACTED_DIR = BASE / "data" / "extracted_text"
CORPUS_DIR = BASE / "data" / "domain_corpus"
RESULTS_DIR = BASE / "results"

for d in [RAW_PDF_DIR, EXTRACTED_DIR, CORPUS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── PDF METADATA ─────────────────────────────────────────────────────────────
PDF_SOURCES = {
    "bash_manual.pdf":         "https://www.gnu.org/software/bash/manual/bash.pdf",
    "aws_ec2_userguide.pdf":   "https://docs.aws.amazon.com/pdfs/AWSEC2/latest/UserGuide/ec2-ug.pdf",
    "redhat_sysadmin.pdf":     "https://access.redhat.com/documentation/en-us/red_hat_enterprise_linux/9/pdf/configuring_basic_system_settings/red_hat_enterprise_linux-9-configuring_basic_system_settings-en-us.pdf",
    "postgresql_manual.pdf":   "https://www.postgresql.org/files/documentation/pdf/17/postgresql-17-A4.pdf",
    "ubuntu_server_guide.pdf": "https://assets.ubuntu.com/v1/f954307f-ubuntu-server-guide.pdf",
    "gcc_manual.pdf":          "https://gcc.gnu.org/onlinedocs/gcc.pdf",
}
FAILED_DOWNLOADS = [
    {"url": "https://nginx.org/en/docs/nginx.pdf", "reason": "HTML response returned, not a valid PDF"},
]

# ── 1. TEXT EXTRACTION ───────────────────────────────────────────────────────
def extract_pdf(pdf_path: Path, out_dir: Path) -> Dict:
    """Extract text from PDF, page by page, return stats."""
    doc = fitz.open(str(pdf_path))
    pages_text = []
    total_chars = 0
    for page in doc:
        text = page.get_text("text")
        pages_text.append(text)
        total_chars += len(text)
    out_path = out_dir / (pdf_path.stem + ".txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n--- PAGE BREAK ---\n\n".join(pages_text))
    doc.close()
    return {
        "filename": pdf_path.name,
        "txt_file": out_path.name,
        "pages": len(pages_text),
        "chars_raw": total_chars,
        "pages_text": pages_text,
    }

print("=" * 60)
print("STEP 1: DOWNLOADING (IF MISSING) & EXTRACTING TEXT FROM PDFs")
print("=" * 60)

def ensure_pdfs_downloaded(pdf_sources: Dict[str, str], dest_dir: Path) -> None:
    """Download any missing source PDFs from their official URLs for fresh-clone reproducibility."""
    import urllib.request
    for pdf_name, url in pdf_sources.items():
        pdf_path = dest_dir / pdf_name
        if not pdf_path.exists():
            print(f"  Downloading {pdf_name} from {url} ...")
            try:
                urllib.request.urlretrieve(url, str(pdf_path))
            except Exception as exc:
                print(f"  WARNING: Failed to download {pdf_name}: {exc}")

ensure_pdfs_downloaded(PDF_SOURCES, RAW_PDF_DIR)

extraction_results = []
for pdf_name in PDF_SOURCES:
    pdf_path = RAW_PDF_DIR / pdf_name
    if not pdf_path.exists():
        print(f"  SKIP (not found): {pdf_name}")
        continue
    result = extract_pdf(pdf_path, EXTRACTED_DIR)
    extraction_results.append(result)
    print(f"  {result['filename']}: {result['pages']} pages, {result['chars_raw']:,} chars")

total_pdfs_valid = len(extraction_results)
total_pages = sum(r["pages"] for r in extraction_results)
total_chars_before = sum(r["chars_raw"] for r in extraction_results)
print(f"\nTotal: {total_pdfs_valid} PDFs, {total_pages:,} pages, {total_chars_before:,} chars\n")


# ── 2. CLEANING (page level) ─────────────────────────────────────────────────
print("=" * 60)
print("STEP 2: CLEANING CORPUS (page level)")
print("=" * 60)

def normalize_whitespace(text: str) -> str:
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

docs = {r["filename"]: [normalize_whitespace(p) for p in r["pages_text"]] for r in extraction_results}
keep, steps = clean_pages(docs)

prev = None
for st in steps:
    if prev is not None:
        st["pages_removed"] = prev["pages"] - st["pages"]
        st["chars_removed"] = prev["chars"] - st["chars"]
    prev = st
    print(f"  {st['step']:28s} files={st['txt_files']}  pages={st['pages']:6d}  chars={st['chars']:,}"
          + (f"  (-{st['pages_removed']} pages)" if "pages_removed" in st else ""))
greatest_stage = max(steps[1:], key=lambda s: s["pages_removed"])["step"]
print(f"\nGreatest page reduction at: {greatest_stage}")

cleaned_results = []
for result in extraction_results:
    fname = result["filename"]
    pages = [docs[fname][i] for i in keep[fname]]
    status = "included" if pages else "excluded"
    if pages:
        (CORPUS_DIR / (Path(fname).stem + "_clean.txt")).write_text("\n\n".join(pages), encoding="utf-8")
    cleaned_results.append({"filename": fname, "url": PDF_SOURCES.get(fname, ""), "pages": result["pages"],
                            "pages_after_cleaning": len(pages), "chars": sum(len(p) for p in pages),
                            "status": status})
    print(f"  {fname}: {result['pages']} -> {len(pages)} pages [{status}]")


# ── 3. CORPUS STATISTICS ─────────────────────────────────────────────────────
final = steps[-1]
stats = {
    "total_pdfs_attempted": len(PDF_SOURCES) + len(FAILED_DOWNLOADS),
    "total_pdfs_valid": total_pdfs_valid,
    "failed_downloads": FAILED_DOWNLOADS,
    "total_pages_extracted": total_pages,
    "total_chars_before_cleaning": total_chars_before,
    "min_page_chars": MIN_PAGE_CHARS,
    "page_level_cleaning": {"steps": steps, "largest_page_reduction_step": greatest_stage},
    "final_corpus_pages": final["pages"],
    "final_corpus_size_chars": final["chars"],
    "greatest_reduction_stage": greatest_stage,
    "sources": cleaned_results,
}
json_path = RESULTS_DIR / "corpus_statistics.json"
json_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
with open(RESULTS_DIR / "corpus_statistics.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["step", "txt_files", "pages", "chars", "pages_removed", "chars_removed"],
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(steps)
print(f"\nSaved: {json_path} and corpus_statistics.csv")
print("Next (Part B1): python scripts/select_generation_windows.py")
