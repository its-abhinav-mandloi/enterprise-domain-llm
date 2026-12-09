# Superseded results (Apple M4 / MPS run, old 581-pair dataset)

Everything in this folder comes from the earlier run on a MacBook Air M4 with the previous extractive dataset.
It is kept only for the before/after discussion. **Do not cite these numbers as the submission results**:

- B2 here is bf16 LoRA on MPS (`use_4bit_qlora: false`), not 4-bit QLoRA.
- The C1 sampling runs were affected by Qwen's default `top_k=20, top_p=0.8, repetition_penalty=1.05`.
- The C3 4-bit rows were never measured, and MPS numbers are not comparable with T4 numbers.

The submission results are written to `results/` by `notebooks/assignment_1B_colab_t4.ipynb` on a Colab T4.
The matching old adapter is in `models/legacy_mps_lora_adapter/`, the old notebook in `notebooks/legacy/`, and the
old HTML/report in `submission/legacy_mps/`.
