# Fixed-Point `Q14.18` & `Q24` LUT/Taylor Arithmetic Specification (`docs/numerics.md`)

This document specifies the exact integer fixed-point contract implemented in `arkond/src/hal_q14_18.c` (`0` floating-point instructions in `objdump -d`, `0` `<math.h>`, compile-time `_Static_assert` on arithmetic right shift).

## 1. Recurrent State Representation & Accumulator Widening
- **Recurrent Matrix State (`state_q18`):** Signed 32-bit two's-complement integer (`int32_t`), scale $2^{18} = 262{,}144$, range $[-8192.0,\ +8192.0 - 2^{-18}]$, $\mathrm{LSB} = 2^{-18} \approx 3.814697 \times 10^{-6}$.
- **Token-Shift Buffers (`prev_ln1_q16`, `prev_ln2_q16`) & Residual Stream:** Signed 64-bit integer (`int64_t`) in `Q16` ($2^{16} = 65{,}536$).
- **64-Bit Widened Dot Products & Explicit Saturation:** All products widen to `int64_t` before arithmetic shift and saturate explicitly via `sat_i32` to $[-2^{31},\ 2^{31}-1]$ (zero C11 signed-overflow UB).

## 2. `Q24` Linearly Interpolated Lookup Tables & 2nd-Order Taylor Decay Branch
To prevent precision collapse on slow recurrent decay channels, `arkond/src/hal_q14_18.c` evaluates nonlinearities and decay factors in **`Q24`** ($2^{24} = 16{,}777{,}216$) using 50-digit `Decimal(ROUND_HALF_EVEN)` tables with 8-bit fractional linear interpolation:
1. **`exp_neg_q16_to_q24` (`sigmoid_q16`, `softplus_q16`):** Splits $x \ge 0$ into integer part $n = x \gg 16$ (`EXP_NEG_INT_Q24[0..18]`) and 256-entry fractional grid $h = (f \gg 8) \in [0, 255]$ with linear remainder $r = f \ \& \ 255$, achieving $\le 1.20\ \mathrm{ulp}_{Q16}$ on `sigmoid`/`softplus` and $\approx 1.97 \times 10^{-6}$ relative interpolation error ($\Delta^2 / 8$).
2. **Stationary & Clamped Decay Bounds (`F5`):** In RWKV-7, $z = -\mathrm{softplus}(-w_p) - 0.5 < -0.5$. Since $z \mapsto \exp(-\exp(z))$ is strictly decreasing, stationary channels satisfy:
   $$0.54523921 = \exp(-\exp(-0.5)) < w_{\mathrm{decay}} < 1$$
   In `hal_q14_18.c`, `w_clamp = min(w_q16, -26214)` ($z \le -0.4000$) guarantees $d_{Q24} \ge 8{,}582{,}326$ ($w_{\mathrm{decay}} \ge 0.511545$), interlocking safely with exact integer reciprocal division in `ARKON_STATE_OP_SHERMAN_MORRISON_UNREAD`.
3. **2nd-Order `Q24` Taylor Branch for Ultra-Slow Channels ($\lambda < 1/64$):** When $\lambda_{Q24} = \exp(z) \cdot 2^{24} < 262{,}144$ ($\lambda < 2^{-6}$), calling a `Q16`-input outer LUT would quantize $\lambda$ to $2^{-16}$ (`155 ulp` error). Instead, `hal_q14_18.c` evaluates $d_{Q24} = 2^{24} - \lambda_{Q24} + (\lambda_{Q24}^2 / 2^{25})$ directly in `Q24` ($\le 11.3\ \mathrm{ulp}_{Q24}$ max truncation error $\lambda^3 / 6$), resolving $1 - w_{\mathrm{decay}}$ down to $2^{-24}$ ($\tau_{\max} \approx 1.67 \times 10^7$ tokens; unit-snap threshold $1 - 2^{-25}$).
4. **FFN `ReLU²` Overflow Guard (`relu2_q16_cap250`):** Caps $\mathrm{ReLU}(k)^2$ at $250.0$ (`16,384,000` in `Q16`) before `INT8` value projection; empirically $0 / 37{,}748{,}736$ ($0.000000\%$) activations exceed `250.0` across a `1,024`-token real corpus on 12-layer `BlinkDL/rwkv7-g1d-0.1b`.
