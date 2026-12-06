"""
test_dataset_quality.py
=======================
Guards for the rebuilt Part B1 dataset and the page-level cleaning filters.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.page_filters import clean_pages, is_toc_page, normalized_hash  # noqa: E402


def _rows(name):
    return [json.loads(l) for l in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def test_dataset_gates_pass():
    """audit_instruction_dataset.py exits 0 only if every quality gate passes."""
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "audit_instruction_dataset.py"),
                          str(ROOT / "data" / "instruction_dataset.jsonl"), "--corpus", str(ROOT / "data" / "domain_corpus")],
                         capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stdout[-2000:]


def test_dataset_size_split_and_provenance():
    full, train, ev = _rows("instruction_dataset.jsonl"), _rows("train.jsonl"), _rows("eval.jsonl")
    assert len(full) >= 50
    assert len(train) + len(ev) == len(full)
    assert abs(len(train) / len(full) - 0.8) < 0.02
    assert not {r["instruction"] for r in train} & {r["instruction"] for r in ev}, "train/eval leakage"
    pages = {(r["source"], p) for r in full for p in r["pages"]}
    assert len(pages) >= 300, "dataset must be grounded in >= 300 corpus pages"
    assert all(len(r["response"].split()) >= 30 for r in full)


def test_page_filters():
    toc = "1 Intro . . . . . . . 3\n2 Setup . . . . . . . 9\n3 Use . . . . . . . . 12"
    assert is_toc_page(toc)
    assert normalized_hash("Page 12\nSame text here.") == normalized_hash("Page 13\nSame text here!")
    body = "This paragraph explains how to configure the network interface on the server. " * 3
    docs = {"a.txt": [body + " 12", "short", toc, body + " 13"], "b.txt": [body.replace("server", "host")]}
    keep, steps = clean_pages(docs)
    assert keep["a.txt"] == [0]          # short, TOC and near-duplicate removed
    assert keep["b.txt"] == [0]
    assert [s["pages"] for s in steps] == [5, 3, 2, 2]
