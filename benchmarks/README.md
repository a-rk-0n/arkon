# Reproducible Benchmarks (`Arkon v1.0.3`)

- **Fast CPU-only checks (`< 10 s`, requires only `numpy`):** `python benchmarks/run_all.py`
- **Self-Verifying 12-Layer Real `RWKV7-G1d-0.1B` on Zero-Float C11 `arkond` (`0`-bit diff + `FP32` parity + `cap250`):** `python benchmarks/demo_arkond_e2e_rwkv7_0b1.py --download`
- **Full `Tesla T4` GPU Suite (Cold uncached prefill + `TTFT` + symmetric `VRAM` + `N=30` post-hoc unprimed `Passkey NIAH` + `1,024`-token `arkond` audit):** `python benchmarks/bench_t4_gguf_eval_and_niah.py`
- **Committed Raw JSON Outputs:**
  - `benchmarks/results/v1_0_3_t4_full_benchmarks.json`
  - `benchmarks/results/arkon_zero_3way_iso_flops_knockout_duel_report.json`
  - `benchmarks/results/arkon_zero_3b_session1_genesis_report.json`
  - `benchmarks/results/v1_0_2_t4_full_benchmarks.json`
  - `benchmarks/results/v1_0_1_t4_benchmarks.json`
