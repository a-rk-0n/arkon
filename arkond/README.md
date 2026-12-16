# arkond (`v1.0.4`)

Standalone portable `Rust + ISO C11` `Q14.18` fixed-point recurrent daemon (`0` floating-point instructions in `hal_q14_18.c` enforced by CI `objdump -d`, layer-major 16-token tiled `INT8` `GEMM` + POSIX `pthread` column-striping, `Q24` linearly interpolated 50-digit LUTs + 2nd-order Taylor decay, `0` external Cargo crates), `64B`-aligned `ARKQ1418 / ARKHAL01 mmap` loader, and UTF-8 `ROSA-256` suffix-automaton index.

Built on the open-source **`RWKV-7` ('Goose')** recurrence by **Bo Peng (`BlinkDL`) & the RWKV Project** ([arXiv:2503.14456](https://arxiv.org/abs/2503.14456), `Apache-2.0`).

- **Full 32-Layer `RWKV7-G1n-7.2B` (`7,199,141,888` Params) Execution (`v1.0.4`):** Verified across all 32 layers (`rwkv7_g1n_7b2_q1418.arkhal`, `6.6 GiB` on Hugging Face): `0` differing bits across all `268,435,456` state bits (`1` vs `N` threads, `skip=0` vs `skip=1`, odd `T=33`), **`96.88%` Top-1** and **`100.0%` Top-5** agreement vs. exact `PyTorch FP32` across `5 x 64 = 320` multi-domain tokens (`< 75 MiB` active heap + state RAM).
- **1,024-Token 12-Layer `RWKV7-G1d-0.1B` Execution:** `0` differing bits (`C11 skip=0 == C11 skip=1 == Python int64`, `x86_64 == ARM64`), `98.83%` Top-1 agreement vs. PyTorch `FP32`.
- **Note:** `arkond` executes `.arkhal` (`ARKQ1418`) integer checkpoints (`tools/run_arkond_chat.py`) and does **not** load `.gguf`. For fast everyday GPU/CPU `7.2B` (`Q4_K_M`) desktop chat, run `ollama run a-rk-on/arkon`.

```bash
cargo install arkond
arkond --self-test
```
