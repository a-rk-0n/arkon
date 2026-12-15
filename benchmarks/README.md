# Reproducible Benchmarks (`Arkon v1.0.1`)

- `python benchmarks/run_all.py` — executes state accounting (`16.50 MiB FP16` vs `33.00 MiB Q14.18`), `Q14.18` vs `FP64` drift, and Dual Woodbury vs Primal `4096×4096` ridge solver verification in `< 5s` on any CPU with `numpy`.
- `benchmarks/bench_t4_gguf_eval_and_niah.py` — full `Tesla T4` GPU evaluation (`HumanEval`, `GSM8K`, `MMLU`, `Passkey NIAH` with `ROSA-256` CPU RAM accounting).
- `benchmarks/results/v1_0_1_t4_benchmarks.json` — raw JSON output from `Tesla T4`.
