#!/usr/bin/env python3
"""
select_generation_windows.py
============================
Part B1 helper: choose the corpus pages that the instruction dataset is generated from.

Why: the instruction dataset must be grounded in a broad slice of the corpus (course
requirement: at least 300 PDF pages used when creating the dataset), not just the first
few chapters of each manual. This script

  * splits each cleaned corpus file in data/domain_corpus/ back into its pages
    (data_pipeline.py joins pages with a blank line),
  * drops pages that are useless for Q&A: tables of contents (dot leaders), index pages,
    legal notices and near-empty pages,
  * samples windows of 3 consecutive content pages, stratified evenly across each manual
    (fixed seed), with more windows for the manuals closest to the V5 helpdesk use case,
  * writes one JSONL record per window to data/generation/windows.jsonl, and the filled
    prompt (prompts/instruction_generation_prompt.txt) for each window to
    data/generation/prompts/<window_id>.txt so the exact LLM input is auditable.

Usage:  python scripts/select_generation_windows.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "domain_corpus"
OUT_DIR = ROOT / "data" / "generation"
PROMPT_TEMPLATE = ROOT / "prompts" / "instruction_generation_prompt.txt"

SEED = 42
PAGES_PER_WINDOW = 3
PAIRS_PER_WINDOW = 2
MAX_WINDOW_CHARS = 7000

# Windows per manual. Weighted toward the sources that match the V5 helpdesk use case
# (Ubuntu Server, RHEL, EC2); GCC is the least helpdesk-relevant so it gets the fewest.
ALLOCATION = {
    "ubuntu_server_guide_clean.txt": ("Ubuntu Server Guide", 22),
    "redhat_sysadmin_clean.txt": ("RHEL 9 - Configuring basic system settings", 18),
    "aws_ec2_userguide_clean.txt": ("Amazon EC2 User Guide", 22),
    "postgresql_manual_clean.txt": ("PostgreSQL 17 Documentation", 18),
    "bash_manual_clean.txt": ("GNU Bash Reference Manual", 14),
    "gcc_manual_clean.txt": ("GCC Manual", 10),
}

DOT_LEADER = re.compile(r"(?:\. ){4,}|\.{5,}")
LEGAL = re.compile(r"legal notice|creative commons|trademark|all rights reserved|copyright ©", re.I)


def is_content_page(page: str) -> bool:
    if len(page) < 900:
        return False
    if len(DOT_LEADER.findall(page)) >= 3:  # table of contents
        return False
    if LEGAL.search(page[:600]):
        return False
    lines = [l for l in page.splitlines() if l.strip()]
    if not lines:
        return False
    # Index pages: mostly short "term, 123" lines
    numeric_tail = sum(1 for l in lines if re.search(r",\s*\d+(?:,\s*\d+)*\s*$", l))
    if numeric_tail / len(lines) > 0.3:
        return False
    alpha = sum(c.isalpha() for c in page) / max(len(page), 1)
    return alpha > 0.55


def main() -> None:
    rnd = random.Random(SEED)
    template = PROMPT_TEMPLATE.read_text(encoding="utf-8")
    (OUT_DIR / "prompts").mkdir(parents=True, exist_ok=True)
    windows = []
    summary = {}
    for fname, (label, n_windows) in ALLOCATION.items():
        pages = (CORPUS / fname).read_text(encoding="utf-8").split("\n\n")
        good = [i for i, p in enumerate(pages) if is_content_page(p)]
        # candidate window starts: 3 consecutive content pages
        good_set = set(good)
        starts = [i for i in good if all((i + k) in good_set for k in range(PAGES_PER_WINDOW))]
        # stratify: split the manual into n_windows equal strata, pick one start per stratum
        chosen = []
        for s in range(n_windows):
            lo = s * len(starts) // n_windows
            hi = max(lo + 1, (s + 1) * len(starts) // n_windows)
            stratum = [x for x in starts[lo:hi] if all(abs(x - c) >= PAGES_PER_WINDOW for c in chosen)]
            if stratum:
                chosen.append(rnd.choice(stratum))
        for start in sorted(chosen):
            ids = list(range(start, start + PAGES_PER_WINDOW))
            text = "\n\n".join(pages[i] for i in ids)[:MAX_WINDOW_CHARS]
            wid = f"{fname.split('_clean')[0]}_p{start:04d}"
            windows.append({"window_id": wid, "source": fname, "source_label": label,
                            "pages": ids, "chars": len(text), "text": text})
            prompt = template.format(n_pairs=PAIRS_PER_WINDOW, source_label=label, source_file=fname,
                                     page_ids=", ".join(map(str, ids)), text=text)
            (OUT_DIR / "prompts" / f"{wid}.txt").write_text(prompt, encoding="utf-8")
        summary[fname] = {"pages_in_file": len(pages), "content_pages": len(good),
                          "windows": len(chosen), "pages_used": len(chosen) * PAGES_PER_WINDOW}

    with open(OUT_DIR / "windows.jsonl", "w", encoding="utf-8") as f:
        for w in windows:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
    total_pages = sum(len(w["pages"]) for w in windows)
    summary["_total"] = {"windows": len(windows), "distinct_pages_used": total_pages,
                         "target_pairs": len(windows) * PAIRS_PER_WINDOW}
    (OUT_DIR / "window_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
