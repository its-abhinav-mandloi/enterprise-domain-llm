#!/usr/bin/env python3
"""
build_instruction_dataset.py
============================
Part B1: assemble the final instruction dataset from the LLM-generated pairs.

Pipeline
  1. data/generation/windows.jsonl     <- scripts/select_generation_windows.py
     (104 windows x 3 consecutive content pages = 312 corpus pages, seed 42)
  2. data/generation/prompts/<id>.txt  <- exact LLM input (prompts/instruction_generation_prompt.txt)
  3. data/generation/raw/<id>.json     <- LLM output (2 pairs per window)
  4. this script: attach provenance, filter, de-duplicate, stratified 80/20 split (seed 42)
  5. scripts/audit_instruction_dataset.py -> quality gates (>=30 words, no template >20%,
     no lifted text, factual/procedural/comparative coverage)

Outputs: data/instruction_dataset.jsonl, data/train.jsonl, data/eval.jsonl,
         results/instruction_dataset_stats.json
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "generation"
SEED = 42
MIN_WORDS = 30
VALID_TYPES = {"factual", "procedural", "comparative", "troubleshooting", "conceptual"}

# Windows whose passage turned out to be low-value reference material (PEM certificate
# dumps, document-history and release-note tables). Spot-check showed the generated pairs
# are trivia rather than helpdesk knowledge, so they are excluded.
EXCLUDED_WINDOWS = {
    "aws_ec2_userguide_p1915",  # PEM certificate blocks
    "aws_ec2_userguide_p4109",  # document history table
    "postgresql_manual_p2750",  # release notes
}


def main() -> None:
    windows = {json.loads(l)["window_id"]: json.loads(l)
               for l in (GEN / "windows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    page_map_path = GEN / "page_map.json"
    page_map = json.loads(page_map_path.read_text(encoding="utf-8")) if page_map_path.exists() else None

    rows, dropped = [], Counter()
    for wid, w in sorted(windows.items()):
        raw = GEN / "raw" / f"{wid}.json"
        if not raw.exists():
            dropped["missing_output"] += 1
            continue
        if wid in EXCLUDED_WINDOWS:
            dropped["excluded_window_pairs"] += 2
            continue
        pages = w["pages"]
        if page_map:  # indices in the refined corpus (after page-level cleaning)
            pages = [page_map[w["source"]][str(p)] for p in pages]
        for pair in json.loads(raw.read_text(encoding="utf-8")):
            inst = re.sub(r"\s+", " ", pair.get("instruction", "")).strip()
            resp = re.sub(r"\s+", " ", pair.get("response", "")).strip()
            qtype = pair.get("question_type", "").strip().lower()
            if not inst or not resp:
                dropped["empty"] += 1
                continue
            if len(resp.split()) < MIN_WORDS:
                dropped["response_under_30_words"] += 1
                continue
            if qtype not in VALID_TYPES:
                dropped["invalid_question_type"] += 1
                continue
            rows.append({"instruction": inst, "response": resp, "question_type": qtype,
                         "source": w["source"], "window_id": wid, "pages": pages})

    # de-duplicate on normalised instruction
    seen, unique = set(), []
    for r in rows:
        key = re.sub(r"\W+", " ", r["instruction"].lower()).strip()
        if key in seen:
            dropped["duplicate_instruction"] += 1
            continue
        seen.add(key)
        unique.append(r)

    # stratified 80/20 split by source document, fixed seed
    rnd = random.Random(SEED)
    by_src = defaultdict(list)
    for r in unique:
        by_src[r["source"]].append(r)
    train, eval_ = [], []
    for src in sorted(by_src):
        items = by_src[src][:]
        rnd.shuffle(items)
        k = round(len(items) * 0.8)
        train += items[:k]
        eval_ += items[k:]
    rnd.shuffle(train)
    rnd.shuffle(eval_)
    full = train + eval_

    def dump(path: Path, recs: list) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dump(ROOT / "data" / "instruction_dataset.jsonl", full)
    dump(ROOT / "data" / "train.jsonl", train)
    dump(ROOT / "data" / "eval.jsonl", eval_)

    n = len(full)
    resp_words = [len(r["response"].split()) for r in full]
    inst_words = [len(r["instruction"].split()) for r in full]
    pages_used = {(r["source"], p) for r in full for p in r["pages"]}
    template_text = (ROOT / "prompts" / "instruction_generation_prompt.txt").read_text(encoding="utf-8")
    stats = {
        "total_pairs": n,
        "train_pairs": len(train),
        "eval_pairs": len(eval_),
        "train_ratio": round(len(train) / n, 4),
        "eval_ratio": round(len(eval_) / n, 4),
        "random_seed": SEED,
        "split": "stratified by source document, 80/20",
        "generation_method": (
            "Synthetic generation with an external LLM (Claude) from 101 windows of 3 consecutive "
            "content pages sampled evenly across the 6 cleaned manuals (seed 42); exact prompt in "
            "prompts/instruction_generation_prompt.txt, filled prompts in data/generation/prompts/. "
            "Responses are 1-3 sentence paraphrases grounded only in the window text."),
        "prompt_template": template_text,
        "distinct_corpus_pages_used": len(pages_used),
        "windows_used": len({r["window_id"] for r in full}),
        "dropped": dict(dropped),
        "avg_instruction_words": round(sum(inst_words) / n, 1),
        "avg_response_words": round(sum(resp_words) / n, 1),
        "min_response_words": min(resp_words),
        "avg_tokens_per_example": "computed with the Qwen2.5 tokenizer in the Colab notebook (Part B1 cell)",
        "question_type_counts": dict(Counter(r["question_type"] for r in full).most_common()),
        "per_source_counts": dict(sorted(Counter(r["source"] for r in full).items())),
        "sample_pairs": [  # one per question type, for the 5-sample requirement
            next(r for r in full if r["question_type"] == t)
            for t in ("factual", "procedural", "comparative", "troubleshooting", "conceptual")
        ],
    }
    (ROOT / "results" / "instruction_dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("sample_pairs", "prompt_template")}, indent=2))


if __name__ == "__main__":
    main()
