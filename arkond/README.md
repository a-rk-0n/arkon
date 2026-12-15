# arkond (`v1.0.1`)

Standalone `Rust + Portable C11` `Q14.18` fixed-point recurrent micro-daemon, `64B`-aligned `ARKHAL01 mmap` arena, and UTF-8 `ROSA-256` suffix-automaton drafter (`0` external crates).

Built on the `WKV-7` recurrence by **Bo Peng (`BlinkDL`) & the RWKV Project** ([arXiv:2503.14456](https://arxiv.org/abs/2503.14456), `Apache-2.0`).

- Note: `arkond` executes `.arkon` `Q14.18` integer primitives (`Linux x86_64 == Linux ARM64` bit-exact in CI); for full `7.2B` `Q4_K_M` floating-point text generation use `ollama run a-rk-on/arkon`.

```bash
cargo install arkond
arkond --self-test
```
