# Reproducible Benchmarks (`Arkon v1.0.2`)

- **Fast CPU-only checks (`< 10 s`, requires only `numpy`):** `python benchmarks/run_all.py`
- **End-to-End Real 12-Layer `RWKV7-G1d-0.1B` on Zero-Float C11 `arkond`:** `python benchmarks/demo_arkond_e2e_rwkv7_0b1.py --download`
- **Full `Tesla T4` GPU Suite (`HumanEval-164` paired vs `Qwen2.5-7B-Instruct`, `GSM8K N=150`, `MMLU N=150`, `Passkey NIAH N=30` 4-arm ablation, fixed `num_ctx=32768` VRAM):** `python benchmarks/bench_t4_gguf_eval_and_niah.py`
- **Committed Raw JSON Outputs:** `benchmarks/results/v1_0_2_t4_full_benchmarks.json` and `benchmarks/results/v1_0_1_t4_benchmarks.json`.
