#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tests/test_v1013_hardened_regressions.py`
==========================================
Adversarial regression, fuzzing, and algebraic invariance suite verifying all 16
`[P0]`/`[P1]` patches identified by the Multi-Vendor Code Consilium across the 5
`Arkon v1.0.13` (Systems Paper #9) modules.
"""

from __future__ import annotations

import os
import pathlib
import struct
import sys
import unittest
import zlib

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import arkon_dna_double_helix_repair as dh  # noqa: E402
import arkon_dna_duon_frames as duon  # noqa: E402
import arkon_dna_epigenetic_arkseed as seed_mod  # noqa: E402
import arkon_kronecker_tt_arkplug as ktt  # noqa: E402
import arkon_permuted_kronecker_sparse_tail as pkst  # noqa: E402


class TestV1013HardenedRegressions(unittest.TestCase):
    def test_01_double_helix_rank1_exact_repair_vs_rank2_zero_false_positive(self) -> None:
        rng = np.random.default_rng(20261219)
        s_clean = rng.integers(-500_000, 500_001, size=(2, 4, 64, 64), dtype=np.int32)
        eng = dh.ArkonDoubleHelixEngine(n_layers=2, n_heads=4, prefer_c11=False)
        strand = eng.synthesize_complementary_strand_q18(s_clean)

        # 1. Dense 64x64 Rank-1 lesion MUST repair to 0 differing bits (status == LESION_RANK1_HEAD)
        s_r1 = s_clean.copy()
        u_vec = rng.integers(-120, 121, size=(64,), dtype=np.int32)
        v_vec = rng.integers(-120, 121, size=(64,), dtype=np.int32)
        u_vec[0], v_vec[0] = 73, -41
        s_r1[0, 1] = s_r1[0, 1] + np.outer(u_vec, v_vec).astype(np.int32)
        s_r1_out, rep_r1 = eng.scan_and_repair_q18(s_r1, strand, in_place=True)
        self.assertEqual(rep_r1.detected_head_count, 1)
        self.assertEqual(rep_r1.repaired_exact_head_count, 1)
        self.assertEqual(rep_r1.false_unrecovered_count, 0)
        self.assertTrue(np.array_equal(s_r1_out, s_clean))

        # 2. Rank-2 lesion (which ALWAYS has g1 == g2 mod P_23 by scalar transpose symmetry!)
        # MUST NOT claim repair and MUST restore the uncorrupted input buffer without scrambling!
        s_r2 = s_clean.copy()
        u2a = rng.integers(-90, 91, size=(64,), dtype=np.int32)
        v2a = rng.integers(-90, 91, size=(64,), dtype=np.int32)
        u2b = rng.integers(-90, 91, size=(64,), dtype=np.int32)
        v2b = rng.integers(-90, 91, size=(64,), dtype=np.int32)
        u2a[0], v2a[1], u2b[2], v2b[3] = 55, 61, -47, 83
        s_r2[1, 2] = s_r2[1, 2] + (np.outer(u2a, v2a) + np.outer(u2b, v2b)).astype(np.int32)
        s_r2_before_scan = s_r2.copy()

        s_r2_out, rep_r2 = eng.scan_and_repair_q18(s_r2, strand, in_place=True)
        self.assertEqual(rep_r2.detected_head_count, 1)
        self.assertEqual(rep_r2.repaired_exact_head_count, 0)
        self.assertEqual(rep_r2.false_unrecovered_count, 1)
        self.assertTrue(np.array_equal(s_r2_out, s_r2_before_scan))

    def test_02_sherman_morrison_singular_mask_and_guard_eps(self) -> None:
        d = np.ones((1, 1, 64), dtype=np.float32) * 0.9
        a = np.zeros((1, 1, 64), dtype=np.float32)
        b = np.zeros((1, 1, 64), dtype=np.float32)
        a[0, 0, 0] = -0.9
        b[0, 0, 0] = 0.99999  # 1 + b^T D^{-1} a = 1 - 0.99999 = 1e-5 < 1e-3
        q0 = np.ones((1, 1, 64), dtype=np.float32)
        q_next, eta, sing_mask = dh.sherman_morrison_dplr_inverse_vec_np(
            q0, d, a, b, sm_guard_eps=1e-3, return_singular_mask=True
        )
        self.assertTrue(bool(sing_mask[0, 0]))
        self.assertTrue(np.all(np.isfinite(q_next)) and np.all(np.isfinite(eta)))

        s0 = np.ones((1, 1, 64, 64), dtype=np.float32) * 0.25
        v = np.ones((1, 1, 64), dtype=np.float32) * 0.1
        k = np.ones((1, 1, 64), dtype=np.float32) * 0.1
        s1, sa = dh.rwkv7_dplr_forward_step_np(s0, d, a, b, v, k)
        rec = dh.DPLRTransitionRecord(
            step_idx=0, turn_id=0, d_dec=d, a_vec=a, b_vec=b, v_vec=v, k_vec=k,
            singular_mask=sing_mask, singular_sa_witness=sa[sing_mask], sm_guard_eps=1e-3,
        )
        s0_rec, n_wit = dh.sherman_morrison_excise_single_step_np(s1, rec)
        self.assertEqual(n_wit, 1)
        self.assertLess(float(np.max(np.abs(s0_rec - s0))), 1e-5)

        # Unwitnessed singular step MUST raise ValueError instead of silently clamping denom!
        rec_no_wit = dh.DPLRTransitionRecord(
            step_idx=0, turn_id=0, d_dec=d, a_vec=a, b_vec=b, v_vec=v, k_vec=k,
            singular_mask=None, singular_sa_witness=None, sm_guard_eps=1e-3,
        )
        with self.assertRaises(ValueError):
            dh.sherman_morrison_excise_single_step_np(s1, rec_no_wit)

        # Well-conditioned denom = 0.01 (>= 1e-3, < old 0.05!) MUST NOT be clamped (0 witness needed, <1e-5 error)!
        b_well = np.zeros((1, 1, 64), dtype=np.float32)
        b_well[0, 0, 0] = 0.99  # 1 - 0.99 = 0.01
        s1_w, _ = dh.rwkv7_dplr_forward_step_np(s0, d, a, b_well, v, k)
        rec_well = dh.DPLRTransitionRecord(
            step_idx=0, turn_id=0, d_dec=d, a_vec=a, b_vec=b_well, v_vec=v, k_vec=k, sm_guard_eps=1e-3,
        )
        s0_well, n_wit_w = dh.sherman_morrison_excise_single_step_np(s1_w, rec_well)
        self.assertEqual(n_wit_w, 0)
        self.assertLess(float(np.max(np.abs(s0_well - s0))), 1e-5)

    def test_03_arktt_deserializer_fuzz_bounds_and_padding(self) -> None:
        pack = ktt.ArkTTPack(
            scales=np.ones((2, 6, 2), dtype=np.float32),
            a_factors=np.ones((2, 6, 2, 4, 64), dtype=np.float16),
            b_factors=np.ones((2, 6, 2, 4, 64), dtype=np.float16),
            slot_tag="clean01",
        )
        blob = bytearray(ktt.serialize_arktt_bytes(pack))
        parsed = ktt.deserialize_arktt_buffer(blob)
        self.assertEqual(parsed.slot_tag, "clean01")
        # Canonical roundtrip: serialize(deserialize(x)) == x
        self.assertEqual(ktt.serialize_arktt_bytes(parsed), bytes(blob))

        # Trailing garbage bytes MUST be rejected
        with self.assertRaises(ValueError):
            ktt.deserialize_arktt_buffer(bytes(blob) + (b"\x00" * 64), verify_checksum=False)

        # Tampering slot_tag in header MUST fail header+payload checksum verification!
        tampered_hdr = bytearray(blob)
        tampered_hdr[56] = ord("X")
        with self.assertRaises(ValueError):
            ktt.deserialize_arktt_buffer(tampered_hdr, verify_checksum=True)

        # Corrupt alignment padding between scales and a_factors (sc_end = 64 + 2*6*2*4 = 160, fac_off = 192)
        tampered_pad = bytearray(blob)
        tampered_pad[165] = 0x7F
        with self.assertRaises(ValueError):
            ktt.deserialize_arktt_buffer(tampered_pad, verify_checksum=False)

        # Corrupt sc_off in header (offset 28 in <8sHHIIIIIIQQ8s) to point past fac_off
        bad_off = bytearray(blob)
        struct.pack_into("<I", bad_off, 28, 4096)
        with self.assertRaises(ValueError):
            ktt.deserialize_arktt_buffer(bad_off, verify_checksum=False)

        # Non-finite NaN scale MUST be rejected at serialization
        bad_nan_pack = ktt.ArkTTPack(
            scales=np.full((2, 6, 2), np.nan, dtype=np.float32),
            a_factors=np.ones((2, 6, 2, 4, 64), dtype=np.float16),
            b_factors=np.ones((2, 6, 2, 4, 64), dtype=np.float16),
            slot_tag="nan01",
        )
        with self.assertRaises(ValueError):
            ktt.serialize_arktt_bytes(bad_nan_pack)

    def test_04_arkseed_deserializer_duplicate_loci_oob_indices_padding_and_empty_operon(self) -> None:
        rng = np.random.default_rng(1013)
        seed = seed_mod.EpigeneticArkSeed(
            tier=1,
            flags=0,
            n_layers=2,
            blocks_per_layer=6,
            plugin_rank=16,
            block_dim=4096,
            cassette_num_exons=32,
            cassette_num_promoters=16,
            cassette_sha256=b"\x11" * 32,
            skill_tag="sql_audit",
            cpg_exon_mask=np.ones((32,), dtype=np.uint8),
            cpg_locus_chan_mask=np.ones((12, 16), dtype=np.uint8),
            operon_exon_indices=np.array([0, 3, 7, 15], dtype=np.uint16),
            promoter_indices=np.array([1, 4], dtype=np.uint16),
            promoter_rank=0,
            loci_records=(
                seed_mod.LocusSpliceRecord(
                    locus_id=2,
                    rho_shift=1,
                    walsh_row_code=3,
                    local_operon_slots=np.array([0, 2], dtype=np.uint8),
                    channel_scales_f16=rng.standard_normal(16).astype(np.float16),
                    gains_quant=rng.integers(-50, 50, size=(16, 2), dtype=np.int8),
                    promoter_scale_f16=np.zeros((0,), dtype=np.float16),
                    promoter_chan_i8=np.zeros((0, 16), dtype=np.int8),
                    promoter_wave_i8=np.zeros((0, 2), dtype=np.int8),
                ),
                seed_mod.LocusSpliceRecord(
                    locus_id=5,
                    rho_shift=0,
                    walsh_row_code=0,
                    local_operon_slots=np.array([1, 3], dtype=np.uint8),
                    channel_scales_f16=rng.standard_normal(16).astype(np.float16),
                    gains_quant=rng.integers(-50, 50, size=(16, 2), dtype=np.int8),
                    promoter_scale_f16=np.zeros((0,), dtype=np.float16),
                    promoter_chan_i8=np.zeros((0, 16), dtype=np.int8),
                    promoter_wave_i8=np.zeros((0, 2), dtype=np.int8),
                ),
            ),
            enhancer_sketch_f16=np.zeros((16,), dtype=np.float16),
            null_gate_tau=0.25,
        )
        raw = bytearray(seed_mod.serialize_arkseed_bytes(seed))
        rt = seed_mod.deserialize_arkseed_bytes(raw)
        self.assertEqual(len(rt.loci_records), 2)
        # Canonical roundtrip: serialize(deserialize(x)) == x
        self.assertEqual(seed_mod.serialize_arkseed_bytes(rt), bytes(raw))

        # 0. Tampering header skill_tag without updating CRC MUST fail verify_crc=True!
        bad_hdr = bytearray(raw)
        bad_hdr[86] = ord("Z")
        with self.assertRaises(ValueError):
            seed_mod.deserialize_arkseed_bytes(bad_hdr, verify_crc=True)

        # 1. Smuggle non-zero byte into trailing padding with verify_crc=False -> MUST raise ValueError!
        bad_pad = bytearray(raw)
        bad_pad[-1] = 0xAA
        with self.assertRaises(ValueError):
            seed_mod.deserialize_arkseed_bytes(bad_pad, verify_crc=False)

        # 2. Duplicate locus_id (change second record locus_id=5 -> 2) -> MUST raise ValueError even with valid full CRC!
        rec0_off = seed_mod.ARKSEED_HEADER_BYTES + 4 + 24 + 32 + 8 + 4
        rec1_off = rec0_off + (4 + 2 + 32 + 32)
        dup_loc = bytearray(raw)
        self.assertEqual(dup_loc[rec1_off], 5)
        dup_loc[rec1_off] = 2
        struct.pack_into("<I", dup_loc, seed_mod.ARKSEED_CRC32_HEADER_OFFSET, seed_mod.compute_arkseed_full_crc32(dup_loc))
        with self.assertRaises(ValueError):
            seed_mod.deserialize_arkseed_bytes(dup_loc, verify_crc=True)

        # 3. Empty operon K == 0 in _ribosome_gemm_f32 MUST zero output without OOB read, and wrong dtype MUST raise TypeError!
        out_empty = np.ones((8, 64), dtype=np.float32)
        seed_mod._ribosome_gemm_f32(np.zeros((8, 0), dtype=np.float32), np.zeros((0, 64), dtype=np.float32), out_empty)
        self.assertEqual(float(np.max(np.abs(out_empty))), 0.0)
        with self.assertRaises(TypeError):
            seed_mod._ribosome_gemm_f32(np.zeros((8, 4), dtype=np.float64), np.zeros((4, 64), dtype=np.float32), out_empty)

        # 4. Base45 anti-DoS cap
        with self.assertRaises(ValueError):
            seed_mod.base45_decode("AAA" * 600, max_decoded_bytes=512)

    def test_05_duon_k_tot_vs_k_active_orthogonality_and_high_dynamic_range_wobble(self) -> None:
        rng = np.random.default_rng(4242)
        q_raw = rng.standard_normal((8, 256)).astype(np.float32)
        q_master, _ = np.linalg.qr(q_raw.T)
        q_master = q_master.T.astype(np.float32)  # [8, 256]

        # Fit only k_active=2 frames while reserving num_frames=4 lattice!
        w0 = rng.standard_normal((16, 256)).astype(np.float32)
        w1 = rng.standard_normal((16, 256)).astype(np.float32)
        m_duon, _ = duon.solve_coupled_duon_frames_np([w0, w1], num_frames=4, q_master=q_master)
        for k_idx in range(4):
            fk = duon.apply_reading_frame_np(m_duon, frame_idx=k_idx, num_frames=4)
            max_dot = float(np.max(np.abs(fk @ q_master.T)))
            self.assertLess(max_dot, 1e-5, f"Frame {k_idx} leaked into Q_master ({max_dot})")

        # High-dynamic-range wobble saliences (1e-4 to 1e2 = 1,000,000x ratio!) MUST converge without divergence
        sal0 = np.where(np.arange(256) % 16 == 0, 100.0, 1e-4).astype(np.float32)
        sal1 = np.where(np.arange(256) % 16 == 8, 100.0, 1e-4).astype(np.float32)
        m_wob, _ = duon.solve_coupled_duon_frames_np(
            [w0, w1], num_frames=4, q_master=q_master, col_saliences=[sal0, sal1]
        )
        self.assertTrue(np.all(np.isfinite(m_wob)))
        self.assertGreater(float(np.linalg.norm(m_wob)), 1.0)
        self.assertLess(float(np.max(np.abs(m_wob))), 50.0)

        ortho_rep = duon.audit_duon_orthogonality_fp32_and_bf16_np(m_wob, q_master, num_frames=4)
        self.assertLess(ortho_rep["fp32_max_abs_dot"], 1e-5)
        self.assertLess(ortho_rep["bf16_max_rel_frob_leakage"], 1e-2)

        # Full ambient collapse (K * R_master >= D with independent rows -> r_joint == D) MUST raise ValueError!
        q_full, _ = np.linalg.qr(rng.standard_normal((16, 32)).astype(np.float32).T)
        with self.assertRaises(ValueError):
            duon.compute_joint_master_qr_basis_np(q_full.T.astype(np.float32), num_frames=4, rank=16)

    def test_06_permuted_kronecker_fixed_perm_no_leakage_and_bounds_guard(self) -> None:
        rng = np.random.default_rng(777)
        a_true = rng.standard_normal((4, 2, 4, 64)).astype(np.float32) * 0.2
        b_true = rng.standard_normal((4, 2, 4, 64)).astype(np.float32) * 0.2
        sc_true = np.ones((4, 2), dtype=np.float32)
        w_canon = ktt.expand_kronecker_blocks_np(sc_true, a_true, b_true, out_dtype=np.float32).reshape(4, 16, 4096)
        secret_perm = rng.permutation(4096).astype(np.int32)
        w_shuffled = w_canon[:, :, secret_perm]

        # Fit permutation + factors strictly on calibration blocks [0:2], then evaluate frozen on held-out z_eval!
        perm_cal, _, _ = pkst.find_spectral_channel_permutation_np(w_shuffled[:2], m_rank=2)
        g_cal = np.broadcast_to(np.eye(16, dtype=np.float32), (2, 16, 16)).copy()
        res_cal = pkst.fit_permuted_kronecker_plus_sparse_tail_np(
            g_cal,
            w_shuffled[:2],
            w_shuffled[:2],
            m_rank=2,
            fixed_perm=perm_cal,
            max_tail_nnz=256,
            x_rms_per_col=np.ones((2, 16, 4096), dtype=np.float32),
            log_oracle_energy=False,
        )
        self.assertEqual(res_cal["perm_telemetry"]["mode"], "fixed_calibration_perm")
        self.assertNotIn("identity_top_m_energy_pct", res_cal["perm_telemetry"])
        self.assertEqual(res_cal["a_factors"].dtype, np.float16)
        self.assertEqual(res_cal["b_factors"].dtype, np.float16)
        self.assertIn("post_tail_residual_rd_audit", res_cal)
        self.assertLess(
            res_cal["post_tail_residual_rd_audit"]["frobenius_norm"],
            res_cal["residual_rd_audit"]["frobenius_norm"],
        )

        # Verify zero-leakage frozen evaluation matches dense reconstruction to FP32 precision
        z_eval = rng.standard_normal((5, 2, 16)).astype(np.float32)
        y_frozen = pkst.evaluate_frozen_permuted_kron_csr_np(res_cal, z_eval)
        y_dense = np.einsum("nbi,bij->nbj", z_eval, res_cal["w_reconstructed"])
        np.testing.assert_allclose(y_frozen, y_dense, rtol=1e-4, atol=1e-4)

        # Verify 6 B/nnz COO micro-tail (`0 B` row_ptr overhead for <= 16 KiB QR seeds!)
        coo = pkst.extract_activation_weighted_coo_tail_np(w_shuffled[:2], max_nnz=128)
        self.assertEqual(coo.payload_bytes, coo.nnz * 6)

        # Negative x_rms_per_col and NaN residual MUST raise ValueError
        with self.assertRaises(ValueError):
            pkst.extract_activation_weighted_csr_tail_np(w_shuffled[:2], x_rms_per_col=-np.ones((4096,), dtype=np.float32))
        bad_res = w_shuffled[:2].copy()
        bad_res[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            pkst.extract_activation_weighted_csr_tail_np(bad_res)

        # Bad permutation & mismatched factor shapes in factored_permuted_kron_csr_left_mul_np MUST raise ValueError
        bad_inv = np.zeros((4096,), dtype=np.int32)
        with self.assertRaises(ValueError):
            pkst.factored_permuted_kron_csr_left_mul_np(
                np.ones((2, 16), dtype=np.float32),
                res_cal["scales"],
                res_cal["a_factors"],
                res_cal["b_factors"],
                bad_inv,
                res_cal["csr_tail"],
            )
        with self.assertRaises(ValueError):
            pkst.factored_permuted_kron_csr_left_mul_np(
                np.ones((2, 16), dtype=np.float32),
                res_cal["scales"],
                res_cal["a_factors"][:, :1],
                res_cal["b_factors"],
                res_cal["inv_perm"],
                res_cal["csr_tail"],
            )
        # Transposed/size-only x_rms_per_col MUST raise ValueError
        with self.assertRaises(ValueError):
            pkst.extract_activation_weighted_csr_tail_np(w_shuffled[:2], x_rms_per_col=np.ones((4096, 32), dtype=np.float32))

    def test_07_round4_doubly_balanced_transposition_clean_crc_and_max_excision_steps(self) -> None:
        rng = np.random.default_rng(1304)
        s_clean = rng.integers(-400_000, 400_001, size=(2, 4, 64, 64), dtype=np.int32)
        eng = dh.ArkonDoubleHelixEngine(n_layers=2, n_heads=4, prefer_c11=False)
        strand = eng.synthesize_complementary_strand_q18(s_clean)

        # 1. Doubly-balanced row transposition (`delta @ u2 == 0` AND `sum(delta) == 0` on row 37 != 0!)
        u2_lh = eng.basis.u2[1, 3].astype(np.int64)
        same_sign = np.flatnonzero(u2_lh == u2_lh[0])
        j0, j1 = int(same_sign[0]), int(same_sign[1])
        s_tr = s_clean.copy()
        s_tr[1, 3, 37, j0] += 123_456
        s_tr[1, 3, 37, j1] -= 123_456  # sum(delta) == 0 AND delta @ u2 == 0!
        s_tr_rep, rep_tr = eng.scan_and_repair_q18(s_tr, strand)
        self.assertEqual(rep_tr.detected_head_count, 1)
        self.assertEqual(rep_tr.repaired_exact_head_count, 1)
        self.assertTrue(np.array_equal(s_tr_rep, s_clean))
        self.assertEqual(rep_tr.diagnoses[0].row_coord, 37)

        # 2. verify_clean_crc32=True detects a tampered strand CRC even when syndromes & meta[0..2] match!
        crow_v, ccol_v, meta_v = strand.unpacked_views()
        meta_tampered = meta_v.copy()
        meta_tampered[0, 2, 3] ^= np.uint32(0xDEADBEEF)
        wire_tampered = strand.wire_bytes_384.copy()
        wire_tampered[..., 368:384] = np.ascontiguousarray(meta_tampered, dtype="<u4").view(np.uint8).reshape(2, 4, 16)
        strand_bad_crc = dh.AntiparallelComplementaryStrand(
            n_layers=2, n_heads=4, wire_bytes_384=wire_tampered, basis_seed=strand.basis_seed
        )
        _, rep_fast = eng.scan_and_repair_q18(s_clean, strand_bad_crc, verify_clean_crc32=False)
        self.assertEqual(rep_fast.detected_head_count, 0)
        s_crc_out, rep_strict = eng.scan_and_repair_q18(s_clean, strand_bad_crc, verify_clean_crc32=True)
        self.assertEqual(rep_strict.detected_head_count, 1)
        self.assertEqual(rep_strict.repaired_exact_head_count, 0)
        self.assertEqual(rep_strict.false_unrecovered_count, 1)
        self.assertTrue(np.array_equal(s_crc_out, s_clean))

        # 3. max_excision_steps=16 MUST reject 17-step backward excision with ValueError!
        sess = dh.ArkonDoubleHelixStreamSession(dh.q18_i32_to_float32(s_clean), max_excision_steps=4)
        for _ in range(5):
            d_dec = np.full((2, 4, 64), 0.90, dtype=np.float64)  # also tests float64 input normalization!
            kk = np.zeros((2, 4, 64), dtype=np.float64)
            kk[..., 0] = 1.0
            sess.step_trusted_dplr(d_dec, -kk, kk * 0.25, kk * 0.1, kk * 0.1, turn_id=9)
        with self.assertRaises(ValueError):
            sess.excise_rogue_turn_mutl(turn_id=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
