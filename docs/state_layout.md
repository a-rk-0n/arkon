# Recurrent State & System Memory Accounting (`docs/state_layout.md`)

## 1. Exact Recurrent State Tensor Formula for `RWKV-7 7.2B`
For `RWKV7-G1n-7.2B` ($L = 32$ layers, $d = 4096$, $H = 64$ heads, $D = 64$ head dimension):
- **WKV Matrix State:** $32 \\times 64 \\times 64 \\times 64 = 8{,}388{,}608$ scalars.
- **Token-Shift Vectors (`x_prev_att`, `x_prev_ffn`):** $32 \\times 2 \\times 4096 = 262{,}144$ scalars.
- **Total State Elements:** $8{,}650{,}752$ scalars.

| Precision / Backend | Bytes / Element | Exact State Bytes | Exact State `MiB` |
| :--- | :---: | :---: | :---: |
| `FP16 / BF16` (`GGUF / Ollama`, `JAX TPU`) | `2 B` | `17,301,504 B` | **`16.50 MiB`** |
| `FP32` | `4 B` | `34,603,008 B` | **`33.00 MiB`** |
| `int32 Q14.18` (`arkond` full 7.2B layout) | `4 B` | `34,603,008 B` | **`33.00 MiB`** |

## 2. Total Process Memory Equation
$$M_{\\text{total}}(n) = M_{\\text{weights}} + M_{\\text{state}} + M_{\\text{index}}(n) + M_{\\text{workspace}}$$
- **$M_{\\text{weights}}$:** `4.201 GiB` (`Q4_K_M` GGUF) or `~14.4 GiB` (`BF16`) — resident in RAM/VRAM at all times.
- **$M_{\\text{state}}$:** `O(1)` in sequence length $n$ (`16.50 MiB` in `FP16`).
- **$M_{\\text{index}}(n)$:** `0 B` for plain `RWKV-7`; grows as **`O(n)` in host CPU RAM** ($\le 2n - 1$ states) when an unbounded online `ROSA-256` suffix automaton indexes the full stream, or stays constant (`64–148 KiB`) when using fixed-size `ARKENGTB` / `VSA` tables with finite-capacity eviction.
