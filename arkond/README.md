# `arkond` (`v1.0.32`)

Standalone full-ELF zero-float (`0` FP instructions in linked `x86_64`, `ARM64` & `RISC-V 64` ELFs, `0` external Cargo crates) Rust + 11-module ISO C11 `Q14.18` fixed-point recurrent runtime, `0-MUL` (`+0x800000` 3-plane `NEON TBL` / `AVX2 vpshufb` / runtime-dispatched ratified `RVV 1.0 vrgather.vv` + strict-aligned `RV64GC` + `4-in-13` `3.25 b/w` + `emb_i4_g32`) `Arkon-Mosaic 2x2` `ARKPWR02/03/04` memory-mapped inference & OpenAI HTTP/SSE daemon, `ARKTPN01` `1.60 bpw` Base-3 ternary panel GEMM (now with `0-MUL` `RV64GC` 64-bit SWAR + runtime-dispatched ratified `RVV 1.0` vector twin), barrier-free deterministic multi-core `Conflict-DAG` & certified `ISRC`/`Hölder` readout pruning, `O(1)` incremental `CausalRosa256State` speculative burst decoding, and `#![forbid(unsafe_code)]` live `ARKQL` state tomography & surgery.

- Install: `cargo install arkond --version '=1.0.32'`
- Quick verification: `arkond --self-test && arkond --self-test-all && arkond bench --plain && arkond --bench-unhobblex && arkond --arkql selftest`
- Motto: `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`
