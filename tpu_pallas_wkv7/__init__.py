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

# --- Arkon v1.0.10: Hardened Woodbury Crystallizer, INT4/State/Base Sockets, SEP-2640 ABTT & Alphabet-ROSA ---
from .arkon_woodbury_crystallizer import (
    WoodburyCrystallizationReport,
    WoodburyCrystallizerConfig,
    compute_exact_newton_margin_ln_head_target_np,
    compute_qr_master_basis_np,
    make_nonneg_dc_balancer_np,
    project_orthogonal_to_master_np,
    solve_mxu_schulz_ridge_np,
    solve_weighted_woodbury_ridge_np,
)
from .arkon_int4_adapter_compensator import (
    Int4CompensatedMissAdapter,
    compensate_ffn_subblock_np,
    compensate_ffn_subblock_torch,
    dequantize_q4_0_group_torch,
    quantize_q4_0_activation_aware_np,
    quantize_q4_0_activation_aware_torch,
    quantize_q4_0_group_np,
    quantize_q4_0_group_torch,
    solve_woodbury_int4_miss_delta_np,
    solve_woodbury_int4_miss_delta_torch,
)
from .arkon_state_socket import BilinearLiveStateSocket
from .arkon_base_socket import (
    UniversalBaseAlignmentSocket,
    fit_identity_anchored_block_map,
    fit_identity_anchored_lowrank_output_map,
)
from .arkon_project_db import (
    ArkonProjectDB,
    ArkonVirtualSkillToolCatalog,
    CRDTLWWPluginRegistry,
    DualChannelPluginRadar,
    ForkReplayPlan,
    SEP2640CatalogEntry,
    deserialize_state_blob,
    orthogonal_key_subspace_scout_splicing,
    serialize_state_blob,
)
from .arkon_alphabet_rosa import (
    AlphabetBytePatchWoodburyEncoder,
    AlphabetPrefixTokenTrie,
    StateGuidedAlphabetROSA,
    TwoSpeedAlphabetWoodburyHead,
    extract_slow_wkv_flat_np,
    fit_alphabet_byte_patch_encoder_np,
    fit_two_speed_alphabet_woodbury_head_np,
    utf8_casefold_byte_tape,
)
from .arkon_state_guided_rosa import (
    NeuralStateSignatureProjector,
    StateGuidedMultiEndposROSA,
    build_canonical_token_lut,
)

for _sym1010 in (
    "WoodburyCrystallizationReport",
    "WoodburyCrystallizerConfig",
    "compute_exact_newton_margin_ln_head_target_np",
    "compute_qr_master_basis_np",
    "make_nonneg_dc_balancer_np",
    "project_orthogonal_to_master_np",
    "solve_mxu_schulz_ridge_np",
    "solve_weighted_woodbury_ridge_np",
    "Int4CompensatedMissAdapter",
    "compensate_ffn_subblock_np",
    "compensate_ffn_subblock_torch",
    "dequantize_q4_0_group_torch",
    "quantize_q4_0_activation_aware_np",
    "quantize_q4_0_activation_aware_torch",
    "quantize_q4_0_group_np",
    "quantize_q4_0_group_torch",
    "solve_woodbury_int4_miss_delta_np",
    "solve_woodbury_int4_miss_delta_torch",
    "BilinearLiveStateSocket",
    "UniversalBaseAlignmentSocket",
    "fit_identity_anchored_block_map",
    "fit_identity_anchored_lowrank_output_map",
    "ArkonProjectDB",
    "ArkonVirtualSkillToolCatalog",
    "CRDTLWWPluginRegistry",
    "DualChannelPluginRadar",
    "ForkReplayPlan",
    "SEP2640CatalogEntry",
    "deserialize_state_blob",
    "orthogonal_key_subspace_scout_splicing",
    "serialize_state_blob",
    "AlphabetBytePatchWoodburyEncoder",
    "AlphabetPrefixTokenTrie",
    "StateGuidedAlphabetROSA",
    "TwoSpeedAlphabetWoodburyHead",
    "extract_slow_wkv_flat_np",
    "fit_alphabet_byte_patch_encoder_np",
    "fit_two_speed_alphabet_woodbury_head_np",
    "utf8_casefold_byte_tape",
    "NeuralStateSignatureProjector",
    "StateGuidedMultiEndposROSA",
    "build_canonical_token_lut",
):
    if _sym1010 not in __all__:
        __all__.append(_sym1010)
