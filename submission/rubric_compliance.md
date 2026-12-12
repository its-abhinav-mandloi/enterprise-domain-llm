# Assignment 1B — Rubric Compliance Matrix

**BITS Pilani — Group 92:** Ravi (`2025aa05029`) · Pritish (`2025aa05686`) · Siddarth (`2025aa05446`) · Abhinav (`2025aa05473`)  
**Variant:** V5 — IT Helpdesk & Incident Resolution Assistant  
**Target model:** `Qwen/Qwen2.5-1.5B-Instruct` · **Draft model (C2):** `Qwen/Qwen2.5-0.5B-Instruct`

Every part was executed in `notebooks/assignment_1B_colab_t4.ipynb` on one Colab **Tesla T4**, so all numbers are
comparable. The executed notebook with outputs is exported to `submission/assignment_1B.html`, and every part ends
with a written analysis cell.

| Part | Marks | Requirement | Where | Status |
| :---: | :---: | :--- | :--- | :--- |
| A1 | 1 | ≥5 domain PDFs, page-level extraction, length / dedup / language filters, before-after stats | `data_pipeline.py`, `src/data/page_filters.py`, `data/domain_corpus/`, `results/corpus_statistics.json` | **Done.** 6 PDFs, 9,239 → 9,197 (length) → 9,008 (TOC) → 8,908 (dedup) → 8,692 (language) pages. Language filter removed the most pages (216), TOC filter the most text (1.15 M chars). Analysis written. |
| A2 | 1 | Base model in bf16 on 3 domain prompts, no system prompt, architecture report | notebook A2, `results/baseline/` | **Done.** 1,543,714,304 params, 28 layers, hidden 1,536, vocab 151,936. 3 baseline outputs saved to `baseline_outputs.csv`. Analysis written. |
| B1 | 2 | Grounded instruction JSONL, 80/20 split with fixed seed, size justification, exact prompt and 5 samples | `data/instruction_dataset.jsonl`, `data/train.jsonl`, `data/eval.jsonl`, `prompts/`, `results/dataset_quality/` | **Done.** 202 pairs (161 / 41, seed 42) from 303 corpus pages; mean 92.3 tokens/example (Qwen2.5 tokenizer); all 5 audit gates pass (≥30 words, no template > 20%, 0.2% verbatim, 5 question types). Exact prompt and 5 samples shown in the notebook. Analysis written. |
| B2 | 2 | QLoRA with `transformers` / `peft` / `bitsandbytes` / `trl`, Adapter B (`r=16, alpha=32, q_proj, v_proj`), hyperparameters, saved adapter | notebook B2, `models/lora_adapter/`, `results/training/` | **Done.** 4-bit NF4 QLoRA on T4; 2,179,072 trainable params (0.141%); batch 4 × grad-acc 4, lr 2e-4 cosine, 3 epochs = 33 steps, max length 512; eval loss 2.891 → 2.569 (perplexity 18.0 → 13.1); 72 s, 1.75 GB peak. Analysis written. |
| B3 | 1 | Adapter vs baseline on the same 3 prompts: correctness, terminology, completeness, hallucinations | notebook B3, `results/evaluation/` | **Done.** Side-by-side on the 3 prompts, plus ROUGE-L on the 41 eval pairs: 0.135 → 0.149 (adapter better on 24/41). Improvements and regressions, including hallucinations, discussed per prompt. |
| C1 | 3 | Greedy, beam 4, top-k 50, top-p 0.9, 3 temperatures; `max_new_tokens=150`; table + 100-word analysis | notebook C1, `results/decoding/` | **Done.** 7 configurations × 3 prompts, table of text + tok/s. Greedy 18.63 tok/s vs beam 9.77 tok/s. ~100-word analysis selects **Greedy** as `BEST_STRATEGY`. |
| C2 | 2 | Draft model co-resident in VRAM, same 3 prompts, latency / throughput change, quality notes | notebook C2, `results/speculative/` | **Done.** Speed-up 0.74× / 0.62× / 0.33× (slower on T4); P2 output identical, P1/P3 diverge after 72/90 tokens (bf16 numerics). Draft adds ~1 GB VRAM. Analysis written. |
| C3 | 3 | 4-bit NF4 via `BitsAndBytesConfig`, 10 prompts, cost per 1M tokens on T4 (₹3.50/hr) and A100 (₹12.00/hr), 2–3 sentence recommendation | notebook C3, `results/quantization/production_cost_t4.csv` | **Done.** bf16 18.93 tok/s / ₹51.36; 4-bit NF4 (fp16 compute) 18.39 tok/s / ₹52.87; 4-bit + speculative 14.63 tok/s / ₹66.45 per 1M tokens (T4). Per-configuration VRAM 2.88 / 1.13 / 2.13 GB (measured peak minus 0.89 GB carried over from B2, explained in the notebook). Recommendation: bf16 for one instance; 4-bit when memory is the constraint. Optional extension also measured. |
| Deliverables | — | Executed notebook, `assignment_1B.html`, `instruction_dataset.jsonl`, `domain_corpus/*.txt`, private repo | `notebooks/`, `submission/`, `data/`, GitHub | **Done.** Produced with `scripts/finalize_submission.py` (all checks pass). The GitHub repository is set to private by the team before submission. |

The old Apple M4 / MPS results (581-pair dataset, bf16 LoRA rather than QLoRA, contaminated C1 sampling runs, empty
C3 4-bit rows) are kept only for comparison in `results/legacy_mps/`, `models/legacy_mps_lora_adapter/`,
`notebooks/legacy/` and `submission/legacy_mps/`. See `REVIEW_CHANGES.md`.
