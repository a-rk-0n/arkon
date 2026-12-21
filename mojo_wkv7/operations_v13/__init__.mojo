# ===----------------------------------------------------------------------=== #
# SPDX-License-Identifier: Apache-2.0
# RWKV-7 & ARKTPN01 Custom Operator Package for Mojo 1.3.0 + MAX 26.8.0
# Additive v1.3 package: preserves legacy `mojo_wkv7/operations/` (Mojo 1.2 +
# MAX 26.7) untouched for backwards compatibility.
# Uses the three MAX 26.8 contracts:
#   1. `ctx: DeviceContext` + `comptime if ctx.target.is_gpu():`
#   2. `Some[Output & Tensor]` / `Some[Input & Tensor]` + `TileTensorable`
#   3. Non-capturing `thin` kernels via `ctx.enqueue_function[kernel_fn](...)`
# ===----------------------------------------------------------------------=== #
