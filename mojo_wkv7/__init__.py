# SPDX-License-Identifier: Apache-2.0
"""
mojo_wkv7 — Fused Mojo 1.2.0 + MAX 26.7.0 Custom WKV-7 Kernels (`D=64` & `Arkon-Zero D=128`),
Standalone Native CPU Engine & Zero-Alloc Hot-Swap Runner (`v2.0`).
"""

try:
    from .rwkv7_mojo_MaxRunner import (
        RWKV7MojoRunner,
        load_mojo_wkv7_ops,
        mojo_wkv7_seq_forward,
        mojo_wkv7_step_forward,
    )
except ImportError:
    RWKV7MojoRunner = None  # type: ignore
    load_mojo_wkv7_ops = None  # type: ignore
    mojo_wkv7_seq_forward = None  # type: ignore
    mojo_wkv7_step_forward = None  # type: ignore

__all__ = [
    "RWKV7MojoRunner",
    "load_mojo_wkv7_ops",
    "mojo_wkv7_seq_forward",
    "mojo_wkv7_step_forward",
]
