# Reproducible Benchmarks (`Arkon v1.0.4`)

- **Fast CPU-only checks (`< 10 s`, requires only `numpy`):** `python benchmarks/run_all.py`
- **Full 32-Layer `RWKV7-G1n-7.2B` (`7.20B` params) Stateful `O(1)` Chat on Zero-Float C11 `arkond`:** `python tools/run_arkond_chat.py --model 7.2b --download --prompt "The capital of France is" --tokens 16`
- **Self-Verifying 12-Layer Real `RWKV7-G1d-0.1B` on Zero-Float C11 `arkond` (`0`-bit diff + `FP32` parity + `cap250`):** `python benchmarks/demo_arkond_e2e_rwkv7_0b1.py --download`
- **Verify Published `Arkon-Zero` 3-Way Duel Checkpoint (`160.16` Held-Out Mean PPL, `< 20 s`):** `python benchmarks/verify_arkon_zero_duel_checkpoint.py --download`
- **Re-Train All 3 `Arkon-Zero` Duel Arms From `step = 0` (`0` Foreign Weights, `5.53M` Identical Tokens):** `python benchmarks/reproduce_arkon_zero_3way_duel.py`
- **Full `Tesla T4` GPU Suite (Cold uncached prefill + `TTFT` + symmetric `VRAM` + `N=30` post-hoc unprimed `Passkey NIAH`):** `python benchmarks/bench_t4_gguf_eval_and_niah.py`
- **Committed Raw JSON Outputs:**
  - `benchmarks/results/v1_0_4_7b2_arkond_and_duel_repro.json`
  - `benchmarks/results/v1_0_3_t4_full_benchmarks.json`
  - `benchmarks/results/arkon_zero_3way_iso_flops_knockout_duel_report.json`
  - `benchmarks/results/arkon_zero_3b_session1_genesis_report.json`
  - `benchmarks/results/v1_0_2_t4_full_benchmarks.json`
  - `benchmarks/results/v1_0_1_t4_benchmarks.json`
