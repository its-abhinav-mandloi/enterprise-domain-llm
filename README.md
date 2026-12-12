# Enterprise Domain-Specific LLM — Assignment 1B
## Variant V5: IT Helpdesk & Incident Resolution Assistant

**BITS Pilani — Group 92**

| Team Member | BITS ID |
| :--- | :--- |
| Ravi | `2025aa05029` |
| Pritish | `2025aa05686` |
| Siddarth | `2025aa05446` |
| Abhinav | `2025aa05473` |

End-to-end enterprise domain-specific LLM adaptation, LoRA/QLoRA fine-tuning, inference decoding optimization, speculative decoding, 4-bit quantization, and production cost benchmarking built for **Assignment 1B**.

---

## Key Project Specs

| Attribute | Configuration |
| :--- | :--- |
| **Domain Variant** | V5 — Enterprise IT Helpdesk & Incident Resolution Bot |
| **Base / Target Model** | `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` params, 28 layers, 1,536 hidden, 151,936 vocab) |
| **Speculative Draft Model** | `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` params, shared tokenizer) |
| **Fine-Tuning Adapter** | PEFT Adapter B — Balanced (`r=16, alpha=32, target_modules=["q_proj", "v_proj"], dropout=0.05`) |
| **Domain Corpus** | 6 official manuals (Ubuntu Server, AWS EC2, RHEL 9, PostgreSQL 17, Bash, GCC) — 9,239 PDF pages extracted → **8,692 clean pages** (16.55M chars) after page-level length/TOC, dedup and language filters |
| **Instruction Dataset** | **202** LLM-generated, corpus-grounded pairs from **303 distinct corpus pages** (`161` train / `41` eval, stratified 80/20, `seed=42`); all quality gates pass (`results/dataset_quality/new_dataset_audit.md`) |
| **Local Hardware** | Apple MacBook Air M4 (24 GB Unified Memory, PyTorch MPS) |
| **Submission notebook** | `notebooks/assignment_1B_colab_t4.ipynb` — runs **every part (A1→C3)** end-to-end on one Colab T4 so all numbers are comparable |

---

## Status

Full matrix: [`submission/rubric_compliance.md`](submission/rubric_compliance.md).

- **Part A1 — done.** Page-level cleaning: 9,239 raw pages → 9,197 (length < 100 chars) → 9,008 (TOC pages) →
  8,908 (exact + normalised-text dedup) → 8,692 (langdetect on every page). Stats per step in
  `results/corpus_statistics.json` / `.csv`.
- **Part B1 — done.** Dataset rebuilt (old extractive version kept in `data/legacy/`): 202 pairs,
  161 train / 41 eval (seed 42), all audit gates pass. Manual review sheet: `results/dataset_quality/spot_check_sheet.md`.
- **Parts A2, B2, B3, C1, C2, C3 — done.** `notebooks/assignment_1B_colab_t4.ipynb` was run top to bottom on one
  Colab T4; outputs are in `results/`, the trained adapter in `models/lora_adapter/`, and the HTML export in
  `submission/assignment_1B.html`. Measured numbers per part are in the rubric matrix linked above.
- **Legacy:** the old Apple M4 / MPS results are kept only for comparison in `results/legacy_mps/`,
  `models/legacy_mps_lora_adapter/`, `notebooks/legacy/` and `submission/legacy_mps/` (see `REVIEW_CHANGES.md`).

---

## Repository Layout

```text
enterprise-domain-llm/
├── configs/                        # YAML configs for model, data, QLoRA, benchmarks
├── data/
│   ├── domain_corpus/              # 6 cleaned domain .txt manuals
│   ├── instruction_dataset.jsonl   # 202 LLM-generated grounded pairs (303 pages)
│   ├── train.jsonl                 # 161 training pairs (80%)
│   ├── eval.jsonl                  # 41 evaluation pairs (20%)
│   ├── generation/                 # page windows, filled LLM prompts, raw LLM outputs
│   └── legacy/                     # previous extractive dataset (for comparison)
├── docs/                           # Hardware assessment, model selection, architecture, rubric
├── models/lora_adapter/            # Adapter B written by the T4 run (legacy MPS adapter in models/legacy_mps_lora_adapter/)
├── notebooks/
│   ├── legacy/                     # old MPS master notebook (superseded)
│   └── assignment_1B_colab_t4.ipynb# SUBMISSION notebook: A1→C3 end-to-end on Colab T4
├── results/                        # Empirical JSON/CSV/MD metrics & 5 PNG charts
├── src/                            # Modular Python package (data, models, training, eval, opt, reporting)
├── submission/
│   ├── assignment_1B.html          # exported report (made by scripts/finalize_submission.py)
│   ├── rubric_compliance.md        # rubric status matrix
│   └── legacy_mps/                 # old MPS HTML and report (superseded)
├── prompts/                        # exact instruction-generation prompt template
├── scripts/                        # window selection, dataset build, quality audit, corpus refinement
└── tests/                          # Pytest unit tests
```

---

## Reproducing Locally & on Google Colab T4

```bash
# 1. Install pinned dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run unit tests
python -m pytest tests/
```

**Submission run (all parts):**

1. Make sure the rebuilt dataset is on the branch the notebook clones (`REPO_BRANCH`, default `main`).
2. Open `notebooks/assignment_1B_colab_t4.ipynb` in Google Colab with a **T4 GPU** runtime and *Run all*
   (about 45–60 min). The last cell downloads two zips (results and adapter).
3. Fill in the ✍️ analysis cells, then download the executed notebook (File > Download > .ipynb).
4. Run `python scripts/finalize_submission.py <notebook.ipynb> <results.zip> <adapter.zip>`: it checks the run,
   unpacks `results/` and `models/lora_adapter/`, and exports `submission/assignment_1B.html`.
5. Update the status column in `submission/rubric_compliance.md`, then commit and push.

**Rebuilding the dataset (Part B1):**

```bash
python scripts/select_generation_windows.py          # 104 windows x 3 pages, writes filled prompts
# send each data/generation/prompts/*.txt to the LLM, save the JSON answer to data/generation/raw/<same name>.json
python scripts/build_instruction_dataset.py          # provenance, filters, stratified 80/20 split (seed 42)
python scripts/audit_instruction_dataset.py data/instruction_dataset.jsonl --out results/dataset_quality/new_dataset_audit
```
