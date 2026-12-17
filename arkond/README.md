# arkond (`Arkon v1.0.0`)

**Standalone Native `Rust + Portable C11 Q14.18` Deterministic Fixed-Memory Recurrent Runtime Daemon (`0` external crates, `0 B` KV-cache).**

> **`Science(Honesty) = Result`** — https://a-rk-on.github.io · https://github.com/a-rk-on/arkon

- **Pre-Compiled Dual-ISA Zero-Float Linux Binaries (`v1.0.6`):** `arkond-linux-x86_64` (`x86_64`) and `arkond-linux-aarch64` (`ARM64`), both verified to contain `0` floating-point instructions via `objdump -d` with `0` differing `Q14.18` state bits across `x86_64` and `ARM64`.

```bash
cargo install arkond --version '=1.0.6'
arkond --self-test
```
