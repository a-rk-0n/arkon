# Recurrent State & System Memory Accounting (`docs/state_layout.md`)

## 1. Exact Recurrent State Tensor Accounting for `RWKV-7 7.2B` (`F7`)
For `RWKV7-G1n-7.2B` ($L = 32$ layers, $d = 4096$, $H = 64$ heads, $D = 64$ head dimension):
- **WKV Matrix State:** $32 \times 64 \times 64 \times 64 = 8{,}388{,}608$ scalars.
- **Token-Shift Vectors (`x_prev_att`, `x_prev_ffn`):** $32 \times 2 \times 4096 = 262{,}144$ scalars.
- **Total Logical State Elements:** $8{,}650{,}752$ scalars.

| Implementation / Precision | WKV Matrix (`8,388,608` elem) | Token-Shift (`262,144` elem) | Exact Total Bytes | Exact State `MiB` |
| :--- | :---: | :---: | :---: | :---: |
| **Logical `FP16 / BF16`** (`JAX TPU` / `.arkdb` `BF16`) | `2 B/elem` (`16.00 MiB`) | `2 B/elem` (`0.50 MiB`) | `17,301,504 B` | **`16.50 MiB`** |
| **`Ollama / llama.cpp` (`llama_memory_recurrent` `FP32`)** | `4 B/elem` (`S f32: 32.00 MiB`) | `4 B/elem` (`R f32: 1.00 MiB`) | `34,603,008 B` | **`33.00 MiB`** |
| **`arkond` C11 Runtime (`ArkonLayerRuntime`)** | `int32 Q14.18` (`32.00 MiB`) | `int64 Q16` (`2.00 MiB`) | `35,651,584 B` | **`34.00 MiB`** |

## 2. Total Process & Device Memory Equations
$$M_{\text{core}}(n) = M_{W} + M_{S} + M_{\text{index}}(n)$$
$$M_{\text{device}}(n, B, \text{num\_ctx}) = M_{W,\text{resident}} + B \cdot M_{S} + M_{\text{workspace}}(\text{num\_ctx}) + M_{\text{runtime}}$$
- **$M_{W}$:** `4.27 GiB` (`4.265 GiB` binary / `4.58 GB` decimal / `4,579,576,128 B` `Q4_K_M` GGUF; `4,156.06 MiB` CUDA model buffer) or `~14.4 GiB` (`BF16`).
- **$M_{S}$:** Strictly `O(1)` (`0 B/token` growth) in sequence length $n$.
- **$M_{\text{index}}(n)$:** `0 B` for plain `RWKV-7`; **`0 B` GPU VRAM + `O(n_bytes)` Host CPU RAM** ($\le 2n - 1$ states, `~2.6 MiB` packed C struct at `16,384` tokens) when the external `ROSA-256` byte suffix automaton is attached for post-hoc literal retrieval.
