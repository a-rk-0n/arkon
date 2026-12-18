#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tpu_pallas_wkv7` (`v2.0.0`) — Custom JAX `Pallas` (`Mosaic TPU`) VMEM + Systolic `128 x 128` MXU
Execution Engine for `RWKV-7` (`D = 64`) and `Arkon-Zero` (`D = 128`) on Google Cloud TPU (`v5e` / `v6e` / `v5p`).
"""

from .wkv7_pallas_kernels import (
    __version__,
    exact_neumann_inverse_mxu,
    exact_schur_doubling_inverse_mxu,
    make_torchtpu_pallas_op,
    rwkv7_jax_scan_core,
    rwkv7_mxu_chunkwise_core,
    rwkv7_pallas_vmem_d128,
    rwkv7_pallas_vmem_fused,
    rwkv7_pallas_vmem_zero_repack,
    rwkv7_pallas_vmem_zero_repack_d128,
    rwkv7_tpu_att_core,
    wkv7_raw_jax_scan,
    wkv7_raw_pallas_vmem,
)
from .rwkv7_tpu_runner import (
    PRESET_SPECS,
    RWKV7ModelSpec,
    RWKV7TPURunner,
    RWKVWorldTrieTokenizer,
    clean_rwkv_user_prompt,
    format_rwkv_chat_prompt,
)

__all__ = [
    "__version__",
    "wkv7_raw_pallas_vmem",
    "wkv7_raw_jax_scan",
    "rwkv7_pallas_vmem_fused",
    "rwkv7_pallas_vmem_d128",
    "rwkv7_pallas_vmem_zero_repack",
    "rwkv7_pallas_vmem_zero_repack_d128",
    "exact_schur_doubling_inverse_mxu",
    "exact_neumann_inverse_mxu",
    "rwkv7_mxu_chunkwise_core",
    "rwkv7_jax_scan_core",
    "rwkv7_tpu_att_core",
    "make_torchtpu_pallas_op",
    "RWKV7ModelSpec",
    "PRESET_SPECS",
    "RWKVWorldTrieTokenizer",
    "RWKV7TPURunner",
    "clean_rwkv_user_prompt",
    "format_rwkv_chat_prompt",
]
