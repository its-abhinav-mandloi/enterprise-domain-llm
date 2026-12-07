"""Build a review sheet for the manual dataset spot-check (B1).

For each of the 15 random pairs chosen by scripts/audit_instruction_dataset.py it prints the question, the
answer, where it came from, and the 3 source lines that share the most words with the answer, so a reviewer
can confirm the answer is grounded without opening the PDF. Fill in the verdict columns by hand.

    python scripts/make_spot_check_sheet.py            # -> results/dataset_quality/spot_check_sheet.md
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[a-z0-9_./:-]+")
STOP = set("the a an and or of to in on for is are be it its this that with as by from at can you your if then "
           "when which what how do does not use used so also into than more most only any each".split())


def words(s):
    return {w for w in WORD.findall(s.lower()) if w not in STOP and len(w) > 2}


def main():
    rows = [json.loads(l) for l in open(ROOT / "data/instruction_dataset.jsonl", encoding="utf-8")]
    audit = json.loads((ROOT / "results/dataset_quality/new_dataset_audit.json").read_text(encoding="utf-8"))
    out = ["# B1 spot-check sheet (15 random pairs, seed 42)", "",
           "For each pair, read the answer against the source lines, then fill in the verdict.",
           "**Grounded?** = every fact is in the source. **Correct?** = it answers the question. "
           "**Own words?** = paraphrased, not copied. **Action** = keep / edit / drop.",
           "", "To edit or drop a pair, change `data/generation/raw/<window>.json`, then run "
           "`python scripts/build_instruction_dataset.py` and `python scripts/audit_instruction_dataset.py "
           "data/instruction_dataset.jsonl --out results/dataset_quality/new_dataset_audit`.", "",
           "Page numbers in `data/generation/prompts/*.txt` are window page ids from before the final corpus "
           "refinement; the `pages` field in the dataset is remapped to the final corpus.", ""]
    summary = ["| # | Type | Source | Grounded? | Correct? | Own words? | Action |", "| --: | :-- | :-- | :-: | :-: | :-: | :-- |"]
    for n, s in enumerate(audit["spot_check"], 1):
        r = rows[s["idx"]]
        win = json.loads(next(l for l in open(ROOT / "data/generation/windows.jsonl", encoding="utf-8")
                              if f'"{r["window_id"]}"' in l))
        lines = [l.strip() for l in win["text"].splitlines() if len(l.strip()) > 25]
        aw = words(r["response"])
        best = sorted(lines, key=lambda l: -len(words(l) & aw))[:3]
        out += [f"## {n}. {r['instruction']}", "",
                f"*{r['question_type']}* · `{r['source']}` · window `{r['window_id']}` · dataset row {s['idx']}", "",
                f"**Answer:** {r['response']}", "", "**Closest source lines:**", ""]
        out += [f"> {b}" for b in best]
        out += ["", "**Grounded?** ☐  **Correct?** ☐  **Own words?** ☐  **Action:** ____  **Note:** ____", ""]
        summary.append(f"| {n} | {r['question_type']} | {r['source'].replace('_clean.txt', '')} | ☐ | ☐ | ☐ | |")
    out += ["## Summary (paste into the B1 ✍️ cell)", ""] + summary + ["", "Pairs edited: __ · dropped: __ · reason: ____"]
    dst = ROOT / "results/dataset_quality/spot_check_sheet.md"
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
