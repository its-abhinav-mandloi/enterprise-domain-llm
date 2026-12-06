#!/usr/bin/env python3
"""
audit_instruction_dataset.py
============================
Quality gate for the Part B1 instruction dataset (instruction_dataset.jsonl).

Implements the checks the course team asked for:
  1. Minimum response length  -> every response must be >= 30 words.
  2. Template repetition       -> flag any instruction "template" used by > 20% of pairs.
  3. Lifted-text detection     -> share of each response's word 8-grams that appear
                                  verbatim in the cleaned corpus (domain_corpus/*.txt).
  4. Question-type coverage    -> factual / procedural / comparative / troubleshooting /
                                  conceptual, overall and per source document.
  5. Source + page coverage    -> pairs per source and number of distinct corpus pages
                                  the pairs are grounded in (needs a "pages" field).
  6. Duplicate instructions.
  7. Random spot-check sample  -> 15 random pairs printed for manual review.

Usage:
    python scripts/audit_instruction_dataset.py data/instruction_dataset.jsonl \
        --corpus data/domain_corpus --out results/dataset_quality/new_dataset

Exit code is 1 if any hard gate fails (min-length, template > 20%, lifted text),
so it can be used as a pre-training check.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

MIN_WORDS = 30
TEMPLATE_MAX_SHARE = 0.20
NGRAM = 8
LIFTED_THRESHOLD = 0.50  # >50% of a response's 8-grams copied verbatim -> "lifted"

SOURCE_NAMES = [
    "postgresql 17", "postgresql", "ubuntu server", "ubuntu", "red hat enterprise linux 9",
    "red hat enterprise linux", "rhel 9", "rhel", "aws ec2", "amazon ec2", "ec2",
    "gnu bash", "bash", "gcc",
]

TYPE_RULES = [
    ("comparative", r"\b(differ|difference|compare|comparison|versus|vs\.?|instead of|rather than|"
                    r"better|prefer|trade-?off|advantage|distinguish|which (?:one|option|should))\b"),
    ("troubleshooting", r"\b(error|fail|fails|failed|failing|cannot|can't|can not|unable|not working|"
                        r"won't|doesn't|does not|troubleshoot|stuck|broken|refus|denied|timeout|"
                        r"timed out|crash|hang|issue|problem|unreachable|lost|locked)\b"),
    ("procedural", r"^(how (?:do|can|should|would) (?:i|we|you|an?|the)|how to|what (?:are the )?steps|"
                   r"what is the (?:procedure|command|way)|which command|walk me through|show me how|"
                   r"what command)|\b(configure|set up|enable|disable|install|create|change|reset|"
                   r"remove|add|mount|restart|migrate|resize)\b"),
    ("conceptual", r"^(why|explain|describe|provide an overview|give an overview|summari[sz]e|what is the purpose|what is the role|what happens|"
                   r"how does|in what way)\b"),
    ("factual", r"^(what|which|when|where|who|is|are|does|do|can|how many|how much)\b"),
]


def words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_./-]+", s.lower())


def classify(instruction: str, declared: str | None) -> str:
    if declared:
        return declared.lower()
    s = instruction.strip().lower()
    for label, pat in TYPE_RULES:
        if re.search(pat, s):
            return label
    return "other"


def template_signature(rec: dict) -> str:
    """Mask the variable parts of an instruction so recurring phrasings collapse together."""
    s = rec["instruction"]
    topic = rec.get("topic")
    if topic and topic in s:
        s = s.replace(topic, "{T}")
    s = s.lower()
    for name in SOURCE_NAMES:
        s = s.replace(name, "{S}")
    s = re.sub(r"`[^`]*`", "{X}", s)
    s = re.sub(r"\"[^\"]*\"|'[^']*'", "{X}", s)
    s = re.sub(r"\d+", "{N}", s)
    # Template = opening phrase (first 4 tokens) + closing phrase (last 3 tokens)
    toks = s.split()
    return " ".join(toks[:4]) + " ... " + " ".join(toks[-3:]) if len(toks) > 7 else " ".join(toks)


def opening_signature(instruction: str) -> str:
    toks = instruction.lower().split()
    return " ".join(toks[:3])


def build_corpus_ngrams(corpus_dir: Path, sources: set[str]) -> dict[str, set[int]]:
    grams: dict[str, set[int]] = {}
    for path in sorted(corpus_dir.glob("*.txt")):
        if sources and path.name not in sources:
            continue
        w = words(path.read_text(encoding="utf-8", errors="ignore"))
        grams[path.name] = {hash(tuple(w[i:i + NGRAM])) for i in range(len(w) - NGRAM + 1)}
    return grams


def copied_share(text: str, gramset: set[int]) -> float:
    w = words(text)
    if len(w) < NGRAM:
        return 0.0
    g = [hash(tuple(w[i:i + NGRAM])) for i in range(len(w) - NGRAM + 1)]
    return sum(1 for x in g if x in gramset) / len(g)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--corpus", type=Path, default=Path("data/domain_corpus"))
    ap.add_argument("--out", type=Path, default=None, help="output prefix for .json/.md report")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    report: dict = {"dataset": str(args.dataset).replace("\\", "/"), "total_pairs": n}

    # 0. schema
    missing = [i for i, r in enumerate(rows) if not r.get("instruction") or not r.get("response")]
    report["rows_missing_instruction_or_response"] = len(missing)

    # 1. min length
    wc = [len(r["response"].split()) for r in rows]
    short = [i for i, c in enumerate(wc) if c < MIN_WORDS]
    report["response_words"] = {"min": min(wc), "mean": round(sum(wc) / n, 1), "max": max(wc)}
    report["responses_below_30_words"] = len(short)

    # 2. templates
    sig = Counter(template_signature(r) for r in rows)
    opening = Counter(opening_signature(r["instruction"]) for r in rows)
    top_t = [{"template": k, "count": v, "share": round(v / n, 3)} for k, v in sig.most_common(10)]
    top_o = [{"opening": k, "count": v, "share": round(v / n, 3)} for k, v in opening.most_common(10)]
    flagged = [t for t in top_t if t["share"] > TEMPLATE_MAX_SHARE]
    flagged_open = [t for t in top_o if t["share"] > TEMPLATE_MAX_SHARE]
    # Families of templates when a "topic" field exists (the old generator's 4 cycling phrasings)
    report["distinct_templates"] = len(sig)
    report["top_templates"] = top_t
    report["top_openings"] = top_o
    report["templates_over_20pct"] = flagged
    report["openings_over_20pct"] = flagged_open
    report["share_covered_by_top3_templates"] = round(sum(v for _, v in sig.most_common(3)) / n, 3)

    # 3. lifted text
    sources = {r.get("source", "") for r in rows}
    grams = build_corpus_ngrams(args.corpus, sources)
    all_grams = set().union(*grams.values()) if grams else set()
    shares = []
    for r in rows:
        gs = grams.get(r.get("source", ""), all_grams)
        shares.append(copied_share(r["response"], gs))
    lifted = [i for i, s in enumerate(shares) if s > LIFTED_THRESHOLD]
    report["verbatim_8gram_share"] = {
        "mean": round(sum(shares) / n, 3),
        "median": round(sorted(shares)[n // 2], 3),
        "responses_over_50pct_copied": len(lifted),
        "pct_responses_lifted": round(100 * len(lifted) / n, 1),
    }

    # 4. question types
    qt = [classify(r["instruction"], r.get("question_type")) for r in rows]
    report["question_types"] = dict(Counter(qt).most_common())
    per_src = defaultdict(Counter)
    for r, t in zip(rows, qt):
        per_src[r.get("source", "?")][t] += 1
    report["question_types_per_source"] = {k: dict(v) for k, v in sorted(per_src.items())}

    # 5. coverage
    report["pairs_per_source"] = dict(Counter(r.get("source", "?") for r in rows).most_common())
    pages = {(r.get("source"), p) for r in rows for p in r.get("pages", [])}
    report["distinct_grounding_pages"] = len(pages) if pages else "not recorded (no 'pages' field)"

    # 6. duplicates
    inst = Counter(r["instruction"].strip().lower() for r in rows)
    report["duplicate_instructions"] = sum(v - 1 for v in inst.values() if v > 1)

    # gates
    gates = {
        "min_30_words": len(short) == 0,
        "no_template_over_20pct": not flagged and not flagged_open,
        "no_lifted_responses": len(lifted) == 0,
        "has_factual_procedural_comparative": all(
            report["question_types"].get(t, 0) > 0 for t in ("factual", "procedural", "comparative")),
        "no_duplicate_instructions": report["duplicate_instructions"] == 0,
    }
    report["gates"] = gates
    report["all_gates_pass"] = all(gates.values())

    # 7. spot check
    rnd = random.Random(args.seed)
    sample_idx = sorted(rnd.sample(range(n), min(15, n)))
    report["spot_check"] = [
        {"idx": i, "type": qt[i], "words": wc[i], "copied_8gram_share": round(shares[i], 2),
         "instruction": rows[i]["instruction"], "response": rows[i]["response"]}
        for i in sample_idx
    ]

    # print summary
    print(f"Dataset: {args.dataset}  ({n} pairs)")
    print(f"Response words min/mean/max: {report['response_words']}  | <30 words: {len(short)}")
    print(f"Distinct templates: {len(sig)} | top-3 cover {report['share_covered_by_top3_templates']:.0%}")
    for t in top_t[:5]:
        print(f"   {t['share']:6.1%}  {t['template']}")
    print(f"Templates >20%: {len(flagged)} | openings >20%: {len(flagged_open)}")
    print(f"Verbatim 8-gram share: {report['verbatim_8gram_share']}")
    print(f"Question types: {report['question_types']}")
    print(f"Pairs per source: {report['pairs_per_source']}")
    print(f"Distinct grounding pages: {report['distinct_grounding_pages']}")
    print(f"Duplicate instructions: {report['duplicate_instructions']}")
    print("Gates:", gates, "=> ALL PASS" if report["all_gates_pass"] else "=> FAIL")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        md = [f"# Instruction Dataset Quality Audit — `{report['dataset']}`", "",
              f"- Pairs: **{n}**",
              f"- Response words (min / mean / max): {report['response_words']['min']} / "
              f"{report['response_words']['mean']} / {report['response_words']['max']}",
              f"- Responses < 30 words: **{len(short)}**",
              f"- Distinct instruction templates: {len(sig)}; top-3 templates cover "
              f"**{report['share_covered_by_top3_templates']:.0%}** of pairs",
              f"- Templates used by > 20% of pairs: **{len(flagged) + len(flagged_open)}**",
              f"- Mean share of response 8-grams copied verbatim from corpus: "
              f"**{report['verbatim_8gram_share']['mean']:.0%}**; responses > 50% copied: "
              f"**{len(lifted)} ({report['verbatim_8gram_share']['pct_responses_lifted']}%)**",
              f"- Question types: {report['question_types']}",
              f"- Pairs per source: {report['pairs_per_source']}",
              f"- Distinct corpus pages used for grounding: {report['distinct_grounding_pages']}",
              f"- Duplicate instructions: {report['duplicate_instructions']}", "",
              "## Gates", "", "| Gate | Result |", "| :-- | :--: |"]
        md += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in gates.items()]
        md += ["", "## Top instruction templates", "", "| Share | Template |", "| --: | :-- |"]
        md += [f"| {t['share']:.1%} | `{t['template']}` |" for t in top_t]
        md += ["", "## Spot-check (15 random pairs)", ""]
        for s in report["spot_check"]:
            md += [f"**[{s['idx']}] ({s['type']}, {s['words']} words, {s['copied_8gram_share']:.0%} copied)** "
                   f"{s['instruction']}", "", f"> {s['response']}", ""]
        args.out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
        print(f"Saved {args.out.with_suffix('.json')} and .md")

    return 0 if report["all_gates_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
