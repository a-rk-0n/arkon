# arkond (`v1.0.3`)

Standalone portable `Rust + ISO C11` `Q14.18` fixed-point recurrent daemon (`0` floating-point instructions in `hal_q14_18.c` enforced by CI `objdump -d`, `Q24` linearly interpolated 50-digit LUTs + 2nd-order Taylor decay, `0` external Cargo crates), `64B`-aligned `ARKQ1418 / ARKHAL01 mmap` loader, and UTF-8 `ROSA-256` suffix-automaton index.

Built on the open-source **`RWKV-7` ('Goose')** recurrence by **Bo Peng (`BlinkDL`) & the RWKV Project** ([arXiv:2503.14456](https://arxiv.org/abs/2503.14456), `Apache-2.0`).

- **1,024-Token Real-Model Execution (`v1.0.3`):** Verified across `1,024` real multi-domain tokens on all 12 layers of official `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`): `0` differing bits (`C11 skip=0 == C11 skip=1 == Python int64`, `x86_64 == ARM64`), `98.83%` Top-1 agreement vs. PyTorch `FP32`.
- **Portable `x86_64` & `ARM64` Build:** Compiles cleanly with portable baseline `x86_64` by default (opt-in `ARKON_X86_V3=1` for AVX2 hosts).
- **Note:** `arkond` executes `.arkhal` (`ARKQ1418`) integer checkpoints and does **not** load `.gguf`. For one-command `7.2B` (`Q4_K_M`) desktop chat, run `ollama run a-rk-on/arkon`.

```bash
cargo install arkond
arkond --self-test
```
