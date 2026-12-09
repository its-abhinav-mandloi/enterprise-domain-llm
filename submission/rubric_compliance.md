# Assignment 1B — Rubric Compliance Matrix

**BITS Pilani — Group 92:** Ravi (`2025aa05029`) · Pritish (`2025aa05686`) · Siddarth (`2025aa05446`) · Abhinav (`2025aa05473`)  
**Variant:** V5 — IT Helpdesk & Incident Resolution Assistant  
**Target model:** `Qwen/Qwen2.5-1.5B-Instruct` · **Draft model (C2):** `Qwen/Qwen2.5-0.5B-Instruct`

Every part runs in `notebooks/assignment_1B_colab_t4.ipynb` on one Colab T4, so all numbers are comparable.
**"Ready, needs T4 run"** means the code is in place and was smoke-tested end to end on CPU with the pinned library
versions, but the real numbers do not exist yet.

| Part | Marks | Requirement | Where | Status |
| :---: | :---: | :--- | :--- | :--- |
| A1 | 1 | ≥5 domain PDFs, page-level extraction, length / dedup / language filters, before-after stats | `data_pipeline.py`, `data/domain_corpus/`, `results/corpus_statistics.json` | **Done.** 6 PDFs, 9,239 → 9,197 (length) → 9,008 (TOC) → 8,908 (dedup) → 8,692 (language) pages. ✍️ A1 inference still to write. |
| A2 | 1 | Base model in bf16 on 3 domain prompts, no system prompt, architecture report | notebook A2 cells | **Ready, needs T4 run.** ✍️ A2 still to write. |
| B1 | 2 | Grounded instruction JSONL, 80/20 split with fixed seed, size and 5 samples | `data/instruction_dataset.jsonl`, `data/train.jsonl`, `data/eval.jsonl`, `results/dataset_quality/` | **Done, review pending.** 202 pairs (161 / 41, seed 42) from 303 pages; all 5 audit gates pass. Manual spot-check: `results/dataset_quality/spot_check_sheet.md`. ✍️ B1 still to write. |
| B2 | 2 | QLoRA with `transformers` / `peft` / `bitsandbytes` / `trl`, Adapter B (`r=16, alpha=32, q_proj, v_proj`), hyperparameters, saved adapter | notebook B2 cells → `models/lora_adapter/` | **Ready, needs T4 run.** 4-bit NF4 QLoRA has not been run yet. ✍️ B2 still to write. |
| B3 | 1 | Adapter vs baseline on the same 3 prompts: correctness, terminology, completeness, hallucinations | notebook B3 cells | **Ready, needs T4 run** (plus ROUGE-L on the 41 eval pairs). ✍️ B3 still to write. |
| C1 | 3 | Greedy, beam 4, top-k 50, top-p 0.9, 3 temperatures; `max_new_tokens=150`; table + 100-word analysis | notebook C1 cells | **Ready, needs T4 run.** Sampling defaults are reset per strategy. ✍️ 100-word analysis and `BEST_STRATEGY` still to write. |
| C2 | 2 | Draft model co-resident in VRAM, same 3 prompts, latency / throughput change, quality notes | notebook C2 cells | **Ready, needs T4 run.** ✍️ C2 still to write. |
| C3 | 3 | 4-bit NF4 via `BitsAndBytesConfig`, 10 prompts, cost per 1M tokens on T4 (₹3.50/hr) and A100 (₹12.00/hr), 2–3 sentence recommendation | notebook C3 cells | **Ready, needs T4 run.** All 3 rows are measured by the notebook. ✍️ recommendation still to write. |
| Deliverables | — | Executed notebook, `assignment_1B.html`, `instruction_dataset.jsonl`, `domain_corpus/*.txt`, private repo | `notebooks/`, `submission/`, `data/` | **Pending.** Run `scripts/finalize_submission.py` after the T4 run. |

The old Apple M4 / MPS results (581-pair dataset, bf16 LoRA rather than QLoRA, contaminated C1 sampling runs, empty
C3 4-bit rows) are kept only for comparison in `results/legacy_mps/`, `models/legacy_mps_lora_adapter/`,
`notebooks/legacy/` and `submission/legacy_mps/`. See `REVIEW_CHANGES.md`.
