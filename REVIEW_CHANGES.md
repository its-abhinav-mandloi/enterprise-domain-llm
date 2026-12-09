# Review of Assignment 1B repo — gaps found and changes made

Reviewed against *Assignment-1B LLM Adaptation & Production Optimization.pdf*, the *Enterprise Variants* guide
(V5 IT Helpdesk) and the course note on dataset quality (300+ PDF pages, 40–50+ quality pairs, own-words
1–3 sentence answers, ≥ 30 words, no template > 20 %, factual/procedural/comparative coverage).
Nothing has been committed or pushed.

## 1. What was missing or at risk

| # | Part (marks) | Problem | Evidence |
| :-: | :-- | :-- | :-- |
| 1 | B1 (2) | **Responses were copied manual text, not answers.** | Mean 93 % of each response's 8-word sequences appear verbatim in the corpus; 574 / 581 responses are > 50 % copied (`results/dataset_quality/original_dataset_audit.md`). The course note says answers must be "in your own words, not lifted text". |
| 2 | B1 | **Repetitive templates.** | 4 phrasings ("What should a system administrator know about X in Y?", "Provide an overview of X in Y.", "In Y, how does X work?", "Explain X in Y based on the official documentation.") cover 66 % of pairs, plus broken questions like *"In AWS EC2, how does How Spot placement score works work?"*. |
| 3 | B1 | **No comparative questions; 9 responses < 30 words**; answers were 95-word manual excerpts, some cut mid-list (`... b.`). | Audit gates `min_30_words` and `has_factual_procedural_comparative` fail. |
| 4 | B1 | No page provenance, so "≥ 300 pages used" could not be shown. | — |
| 5 | A1 (1) | Cleaning stats were in characters only; the rubric asks for before/after counts per step (pages, files). Dedup and language filter removed **0**: exact hashing never matches because every page has a different page number, and language detection only looked at the first 5 pages of large manuals. TOC pages (`. . . . 45`) stayed in the corpus. | `results/corpus_statistics.json` (old) |
| 6 | B2 (2) | **True 4-bit QLoRA was never run**: the adapter was trained in bf16 LoRA on Apple MPS (`use_4bit_qlora: false`). The rubric requires bitsandbytes 4-bit. | `results/training/training_metadata.json` |
| 7 | C3 (3) | **2 of 3 rows of the cost table were empty** ("Pending CUDA"). The bf16 row was measured on MPS, so it is not comparable with T4 rows anyway. | `results/quantization/production_cost_analysis.md` |
| 8 | C1 (3) | **Decoding comparison was contaminated.** Qwen2.5-Instruct's `generation_config.json` sets `top_k=20, top_p=0.8, repetition_penalty=1.05`; `src/optimization/decoding.py` never reset them. So "Top-K 50" was also nucleus-filtered at 0.8, "Top-P 0.9" was also top-k-20, and the temperature runs were top-k/top-p filtered. | `decoding.py` lines 50–76 (old) |
| 9 | B3 (1) | Baseline was evaluated on raw text and the adapter with the chat template, so the comparison mixes fine-tuning with a prompt-format change. The repo's own analysis says so. Also, Qwen's chat template silently adds a default system prompt, which conflicts with "no system prompt". | `results/evaluation/comparative_analysis.md` |
| 10 | Deliverable 1 | The "master" notebook only loads JSON files produced elsewhere. It contains no code for the steps, and its numbers come from mixed hardware (MPS + pending T4). | `notebooks/assignment_1B_master.ipynb` |
| 11 | — | `data_pipeline.py` Step 4 still contained an *older* template generator ("How do I {first 60 chars of chunk} …"). Re-running the pipeline would have overwritten the dataset. | `data_pipeline.py` (old) |

Smaller notes: GCC is a weak fit for an IT-helpdesk corpus (it now gets the fewest pairs). The previous C3
prompt "NTFS mount on Ubuntu" is copied from the variant sheet (V2) and is not covered by the corpus. The
canonical prompts were changed to ones the manuals answer.

## 2. Changes made (local only)

### Part A1 — page-level cleaning
* **New** `src/data/page_filters.py`: all filters run **per page**. (1) length < 100 chars + table-of-contents pages,
  (2) exact SHA-256 **and** SHA-256 of the page with digits, punctuation and case removed (catches pages that repeat
  except for page numbers or table values), (3) `langdetect` (seeded) on **every** page.
* `data_pipeline.py` now uses these filters, reports files/pages/chars after every step, and **no longer builds
  the dataset**.
* **New** `scripts/refine_corpus_pages.py` applied the same filters to the committed corpus, so nobody has to
  re-download 9k PDF pages. Result (`results/corpus_statistics.json`, `.csv`):

  | Step | Pages | Removed |
  | :-- | --: | --: |
  | Raw extraction (6 PDFs) | 9,239 | – |
  | Length < 100 chars | 9,197 | 42 |
  | TOC / boilerplate | 9,008 | 189 |
  | Dedup (exact + normalised) | 8,908 | 100 |
  | Language (langdetect) | 8,692 | 216 |

  Write-up hint for the notebook: the "non-English" pages are almost all numeric EC2 instance-spec tables and code
  listings with no prose, not real foreign text. The near-duplicates are spec-table pages that repeat with different
  numbers.

### Part B1 — dataset rebuilt
* `scripts/select_generation_windows.py`: removes TOC, index and legal pages, then samples **104 windows of 3 consecutive
  content pages**, stratified across each manual (seed 42) and weighted toward Ubuntu, RHEL and EC2.
* `prompts/instruction_generation_prompt.txt`: the exact LLM prompt. It contains the required sentence *"Each response
  must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim."*, a ≥ 30-word rule, a
  grounding-only rule, the question-type mix, and a ban on generic stems. Every filled prompt is saved in
  `data/generation/prompts/` and every raw LLM answer in `data/generation/raw/`, so the generation is auditable
  (assignment: "include the exact prompt template").
* Pairs were generated with Claude (an external LLM, as allowed by the assignment). 3 windows of low-value reference
  material (PEM certificates, document history, release notes) were dropped.
* `scripts/build_instruction_dataset.py`: adds provenance (`source`, `window_id`, `pages`, `question_type`),
  de-duplicates, and makes a **stratified 80/20 split with seed 42**.
* `scripts/audit_instruction_dataset.py`: quality gate covering ≥ 30 words, template share ≤ 20 %, verbatim-8-gram
  "lifted text" check against the corpus, question-type coverage, duplicates, and a 15-pair random spot-check.

| Metric | Old dataset | New dataset |
| :-- | :-: | :-: |
| Pairs (train / eval) | 581 (465 / 116) | **202 (161 / 41)** |
| Distinct corpus pages grounded | not recorded | **303** |
| Mean response length | 95 words (copied) | 44 words (paraphrased) |
| Responses < 30 words | 9 | **0** |
| Mean verbatim 8-gram share | **93 %** | **0.2 %** |
| Top template share / top-3 | 17 % / 50 % | 0.5 % / 2 % |
| Comparative questions | 0 | 32 |
| Question types | mostly "overview" | procedural 58 · troubleshooting 49 · factual 42 · comparative 32 · conceptual 21 |

  Old dataset kept at `data/legacy/instruction_dataset_v1_extractive.jsonl` for the before/after discussion.
  **Please still do the manual spot-check** (`results/dataset_quality/new_dataset_audit.md` lists 15 random pairs) and
  edit anything you disagree with. The course warns against submitting AI output as is.

### Part C1 fix
* `src/optimization/decoding.py`: every strategy now starts from neutral `top_k=0, top_p=1.0, temperature=1.0,
  repetition_penalty=1.0` and changes only its own setting.

### Submission notebook — `notebooks/assignment_1B_colab_t4.ipynb` (rewritten)
One notebook that runs **A1 → C3 + optional extension on one T4**, so all speed, VRAM and cost numbers are comparable:
* **Prompt format:** Qwen chat template, user turn only, with the default system block stripped. This satisfies
  "no system prompt" and "use the chat template", and is **the same** for baseline, training and adapter (fixes #9).
* **A2:** bf16 load, architecture report (parameters, layers, hidden size, vocab), 3 baseline outputs saved to CSV.
* **B1:** prints the prompt template, token stats with the **Qwen tokenizer** (same tokenizer throughout), a
  source × question-type table, 5 samples (one per type), and runs the audit.
* **B2:** real **4-bit NF4 QLoRA** (bitsandbytes + peft + TRL), Adapter B, prompt/completion format so the loss is on
  the answer only. Logs the hyperparameter table, eval loss and perplexity per epoch, peak VRAM and loss chart.
* **B3:** side-by-side baseline vs adapter on the 3 prompts, plus **ROUGE-L on the 41 held-out pairs** for both
  models (a quantitative check).
* **C1:** 7 configurations (greedy, beam 4, top-k 50, top-p 0.9, T = 0.3 / 0.7 / 1.2). Builds the required table with
  text + tok/s in every cell, plus a distinct-2 diversity score. `BEST_STRATEGY` feeds C3.
* **C2:** 1.5B target + 0.5B draft, warm-up, median of 3 runs, exact-match/prefix agreement, peak VRAM with both models.
* **C3:** exactly `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)`,
  10 prompts, all **3 rows measured**, ₹/1M tokens with the given formula, plus ROUGE-L drift vs bf16 as the quality
  trade-off. Optional extension (adapter + 4-bit + speculative) included.
* Every analysis cell is marked **✍️** and lists what to discuss. **I did not write any numbers or conclusions into
  them**, because the results don't exist until you run it, and the course penalises AI-written analysis.

### Other
* `tests/test_dataset_quality.py` (new) and `tests/test_data_pipeline.py` (updated for the new dataset): 8/8 data
  tests pass locally. The torch-based tests were not run here because torch isn't installed on this machine.
* README status and layout updated. `submission/final_report.md` and `rubric_compliance.md` are flagged as
  superseded. `src/data/instruction_generator.py` is marked as legacy.

## 3. What the team still has to do

1. Push the repo, open `notebooks/assignment_1B_colab_t4.ipynb` in Colab (T4) and **Run all** (~45–60 min).
2. Fill in every ✍️ cell with your own observations and the printed numbers (A1, A2, B1, B2, B3, C1 100-word
   analysis, C2, C3 recommendation).
3. Download the executed `.ipynb`, export it to HTML, and replace `submission/assignment_1B.html` and the adapter in
   `models/lora_adapter/`. Then update or remove `final_report.md` and `rubric_compliance.md` and the stale MPS
   files in `results/`.
4. Spot-check the dataset and edit pairs you don't like. If you edit `data/generation/raw/*.json`, re-run
   `build_instruction_dataset.py` and the audit.
