# arkond (`v1.0.2`)

Standalone `Rust + Portable C11` `Q14.18` fixed-point recurrent daemon (`0` floating-point instructions in `hal_q14_18.c`, `0` external Cargo crates), `64B`-aligned `ARKQ1418 / ARKHAL01 mmap` loader, and UTF-8 `ROSA-256` suffix-automaton index.

Built on the open-source **`RWKV-7` ('Goose')** recurrence by **Bo Peng (`BlinkDL`) & the RWKV Project** ([arXiv:2503.14456](https://arxiv.org/abs/2503.14456), `Apache-2.0`).

- **End-to-End Real-Model Execution (`v1.0.2`):** Verified across all 12 layers of official `BlinkDL/rwkv7-g1` (`rwkv7-g1d-0.1b-20260129-ctx8192.pth`) exported via `tools/export_rwkv7_to_arkhal.py` (`0` differing bits across `x86_64` and `ARM64`).
- **Note:** `arkond` executes `.arkhal` (`ARKQ1418`) integer checkpoints and does **not** load `.gguf`. For one-command `7.2B` (`Q4_K_M`) desktop chat, run `ollama run a-rk-on/arkon`.

```bash
cargo install arkond
arkond --self-test
```
