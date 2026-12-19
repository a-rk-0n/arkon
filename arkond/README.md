# `arkond` (`v1.0.11`) — Zero-Float Cross-ISA `Rust + ISO C11 Q14.18` Recurrent Execution Engine

Standalone portable `Rust 1.85 + ISO C11` `Q14.18` fixed-point recurrent daemon (`0` floating-point instructions in both the C11 compute kernel `hal_q14_18.c` and the entire shipped release ELF across `x86_64` and `ARM64` enforced by CI `objdump -d`; telemetry is integer-only `u128 ROUND_HALF_EVEN`, while untyped 128-bit `memcpy`/`memset` data-move idioms remain by design; 128-bit `arkon_i128` UB-free accumulators, `_Static_assert` 50-digit `Q24` LUT & arithmetic-shift bounds, persistent cross-platform `POSIX + Win32` thread pool, HTTP `--dir` path-traversal & `<= 16 MiB` body guard, pure-integer `CountSketch` `ROSA-256`, dynamic `D in {64, 128}`, and built-in zero-Python `arkond --generate` over `ARKR1418` `.arkro` + `RWKV World` Byte-Trie; `0` external Cargo crates).

- **Dual-ISA Zero-Float & Bit-Exact Proof (`v1.0.11`):** `0` FP opcodes across `15,432` `x86_64` and `14,352` `aarch64` disassembly lines; `0 / 4,063,232` differing bits across `x86_64` vs `ARM64` and `1` vs `4` threads across `D = 64` and `Arkon-Zero D = 128`.
- **Native Zero-Python Generation (`arkond --generate`):** Reaches **`15.29 tok/s`** median decode (`2.929x` over `v1.0.5`, `2.81x` faster than `PyTorch CPU FP32` using `0` floats) and **`24.64 tok/s`** median prefill on 12-layer `RWKV7-G1d-0.1B`, while preserving bit-identical `Q18` state `SHA-256` hashes to `v1.0.5`.

```bash
cargo install arkond --version '=1.0.11'
arkond --self-test
```
