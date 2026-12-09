"""Put the Colab T4 run into the repo and export the submission HTML.

After "Run all" in Colab, download three files: the executed notebook (File > Download > .ipynb) and the two zips
the last cell downloads. Fill in the ✍️ cells (in Colab or locally) first, then run:

    python scripts/finalize_submission.py ~/Downloads/assignment_1B_colab_t4.ipynb \
        ~/Downloads/assignment_1B_results.zip ~/Downloads/assignment_1B_adapter.zip

It (1) checks that every code cell ran without errors and every ✍️ cell is filled in, (2) unpacks results/ and
models/lora_adapter/, (3) saves the notebook as notebooks/assignment_1B_colab_t4.ipynb and (4) exports
submission/assignment_1B.html. Pass --force to export even if checks fail.
"""
import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DST = ROOT / "notebooks/assignment_1B_colab_t4.ipynb"
HTML_DST = ROOT / "submission/assignment_1B.html"
# Opening words of each ✍️ prompt as shipped. Keep the bold heading if you like, but replace the prompt text
# under it with your analysis; if a prompt is still there, the cell counts as not filled in.
TEMPLATE_PROMPTS = [
    "which step removed the most pages and *why* (look at what th",
    "for each prompt, note what the base model gets right/wrong *",
    "why ~200 pairs suit a 1.5B model + T4 with 3 epochs (≈ numbe",
    "report the hyperparameters table above (batch 4 × grad-acc 4",
    "correctness, domain terminology (exact commands/paths from t",
    "which strategy would you deploy for the helpdesk assistant a",
    "throughput/latency change per prompt, whether outputs were i",
    "which configuration you would deploy for the helpdesk assist"
]


def src(cell):
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def check(nb):
    problems = []
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    not_run = sum(1 for c in code if not c.get("execution_count"))
    if not_run:
        problems.append(f"{not_run} of {len(code)} code cells were never run")
    for c in code:
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                problems.append(f"error output: {o.get('ename')}: {o.get('evalue', '')[:120]}")
    if not any("GPU: Tesla T4" in "".join(o.get("text", "")) for c in code for o in c.get("outputs", [])):
        problems.append("the setup cell does not show 'GPU: Tesla T4' (was the runtime a T4?)")
    for c in nb["cells"]:
        s = src(c)
        if c["cell_type"] == "markdown" and "✍️ **" in s:
            head = s.split("**")[1] if "**" in s else s[:40]
            n_words = len(re.findall(r"\w+", s))
            flat = " ".join(s.split())
            if any(f in flat for f in TEMPLATE_PROMPTS):
                problems.append(f"✍️ cell not filled in yet: {head}")
            elif "C1" in head and not 80 <= n_words <= 160:
                problems.append(f"C1 analysis is {n_words} words; the brief asks for ~100")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook"); ap.add_argument("results_zip"); ap.add_argument("adapter_zip")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    nb = json.loads(Path(a.notebook).read_text(encoding="utf-8"))
    problems = check(nb)
    for p in problems:
        print("CHECK:", p)
    if problems and not a.force:
        sys.exit("Fix the items above (or pass --force). Nothing was changed.")

    for z, inside in [(a.results_zip, "results/"), (a.adapter_zip, "models/lora_adapter/")]:
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names or any(not n.startswith(inside) or ".." in n for n in names):
                sys.exit(f"{z}: expected only files under {inside}")
            zf.extractall(ROOT)
            print(f"unpacked {len(names)} files from {Path(z).name}")

    # Colab stores widget state that nbconvert cannot render; drop it.
    nb.get("metadata", {}).pop("widgets", None)
    NB_DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("saved", NB_DST.relative_to(ROOT))
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(NB_DST),
                    "--output-dir", str(HTML_DST.parent), "--output", HTML_DST.stem], check=True)
    print("exported", HTML_DST.relative_to(ROOT))
    print("Next: update the status column in submission/rubric_compliance.md, commit and push.")


if __name__ == "__main__":
    main()
