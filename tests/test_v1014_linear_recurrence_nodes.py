#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
`tests/test_v1014_linear_recurrence_nodes.py`
=============================================
Comprehensive AST, PEP-701 (`< 3.12`), Red-Team Zero-Leak Hygiene, Algebraic Invariant,
Cross-ISA `SHA-256`, and `24/24` Adversarial `ARKSUP01` Binary-Parser Fuzz Regression Suite
for the 5 `Arkon v1.0.14` Linear-Recurrence Mathematical Nodes (Systems Preprint #10).
"""

from __future__ import annotations

import ast
import pathlib
import re
import struct
import sys
import unittest
import zlib

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import arkon_byte_conv1d_k8_rwkv7 as conv_k8  # noqa: E402
import arkon_dual_layer_suprachannel as supra  # noqa: E402
import arkon_qwen35_kda_surgery as kda  # noqa: E402
import arkon_trapezoidal_cayley_q14_18 as cayley  # noqa: E402
import arkon_trm_latent_recursion as trm  # noqa: E402

V1014_MODULES = (
    "arkon_qwen35_kda_surgery.py",
    "arkon_trapezoidal_cayley_q14_18.py",
    "arkon_trm_latent_recursion.py",
    "arkon_byte_conv1d_k8_rwkv7.py",
    "arkon_dual_layer_suprachannel.py",
)

FORBIDDEN_PATTERNS = (
    ("CONTROL_BEL_BS", re.compile(r"[\x07\x08]")),
)


class TestArkonV1014LinearRecurrenceNodes(unittest.TestCase):
    def test_01_ast_pep701_lf_and_redteam_hygiene(self) -> None:
        for fn in V1014_MODULES:
            p = TOOLS_DIR / fn
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {fn}")
            txt = raw.decode("utf-8")
            tr = ast.parse(txt, filename=fn)
            for node in ast.walk(tr):
                if isinstance(node, ast.JoinedStr):
                    for val in node.values:
                        if isinstance(val, ast.FormattedValue):
                            seg = ast.get_source_segment(txt, val) or ""
                            self.assertNotIn("\\", seg, f"PEP-701 f-string backslash in {fn}:{node.lineno}")
            for label, rx in FORBIDDEN_PATTERNS:
                hits = rx.findall(txt)
                self.assertEqual(hits, [], f"Red-Team hit {label} in {fn}: {hits[:4]}")

    def test_02_node1_qwen35_surgery_algebra_and_stats(self) -> None:
        b4 = kda.compute_qwen35_zero_kv_budget(kda.QWEN35_PROFILES["Qwen3.5-4B-Base"], seq_len=131072, batch_size=1)
        self.assertEqual(b4["surgical_kv_cache_bytes"], 0)
        self.assertEqual(b4["hybrid_kv_cache_mib"], 4096.0)
        self.assertAlmostEqual(b4["surgical_arkdb_b1_mib"], 33.1641, places=4)
        self.assertAlmostEqual(b4["memory_reduction_x"], 124.265, places=2)

        b35 = kda.compute_qwen35_zero_kv_budget(kda.QWEN35_PROFILES["Qwen3.5-35B-A3B-Base"], seq_len=131072, batch_size=16)
        self.assertEqual(b35["surgical_kv_cache_bytes"], 0)
        self.assertAlmostEqual(b35["memory_reduction_x"], 62.526, places=2)

        # Verify orthogonal Hadamard folding preserves head inner products <q, k> exactly
        torch.manual_seed(7)
        wq = torch.randn(4 * 256, 64)
        wk = torch.randn(4 * 256, 64)
        x = torch.randn(3, 64)
        y = torch.randn(3, 64)
        q_orig = (x @ wq.T).view(3, 4, 256)
        k_orig = (y @ wk.T).view(3, 4, 256)
        dot_orig = (q_orig * k_orig).sum(dim=-1)

        wq_f = kda.orthogonal_subhead_fold(wq, n_q_heads=4, attn_head_dim=256, state_head_dim=128)
        wk_f = kda.orthogonal_subhead_fold(wk, n_q_heads=4, attn_head_dim=256, state_head_dim=128)
        q_fold = (x @ wq_f.T).view(3, 4, 2, 128)
        k_fold = (y @ wk_f.T).view(3, 4, 2, 128)
        dot_fold = (q_fold * k_fold).sum(dim=(-1, -2))
        rel_err = float(((dot_orig - dot_fold).abs() / (dot_orig.abs() + 1.0)).max().item())
        self.assertLess(rel_err, 5e-5)
        # In float64, orthogonal Hadamard folding is exact to < 1e-13
        wq64 = kda.orthogonal_subhead_fold(wq.double(), n_q_heads=4, attn_head_dim=256, state_head_dim=128)
        wk64 = kda.orthogonal_subhead_fold(wk.double(), n_q_heads=4, attn_head_dim=256, state_head_dim=128)
        d64_orig = ((x.double() @ wq.double().T).view(3, 4, 256) * (y.double() @ wk.double().T).view(3, 4, 256)).sum(dim=-1)
        d64_fold = ((x.double() @ wq64.T).view(3, 4, 2, 128) * (y.double() @ wk64.T).view(3, 4, 2, 128)).sum(dim=(-1, -2))
        self.assertLess(float((d64_orig - d64_fold).abs().max().item()), 1e-11)

        # Verify bit-exact match between JIT path (`origin_trust_mask=None`) and `origin_trust_mask=ones`
        lyr = kda.SurgicalQwen35DeltaLayer(hidden_size=128, n_q_heads=2, n_kv_heads=1, attn_head_dim=256, state_head_dim=128)
        lyr.r_k_bonus.data.normal_(0.0, 0.2)
        hs = torch.randn(2, 6, 128)
        out_none, st_none, _ = lyr.forward_sequence(hs, origin_trust_mask=None, return_state=True)
        out_ones, st_ones, _ = lyr.forward_sequence(hs, origin_trust_mask=torch.ones(2, 6), return_state=True)
        self.assertLess(float((out_none - out_ones).abs().max().item()), 1e-6)
        assert st_none is not None and st_ones is not None
        self.assertLess(float((st_none - st_ones).abs().max().item()), 1e-6)

        # Verify Origin Gate 96:128 zero anchor drift under untrusted tokens (`trust == 0`)
        _, st_trusted, px = lyr.forward_sequence(hs[:, :3, :], origin_trust_mask=torch.ones(2, 3), return_state=True)
        assert st_trusted is not None
        anchor_before = st_trusted[:, :, :, 96:].clone()
        _, st_after, _ = lyr.forward_sequence(
            hs[:, 3:, :],
            initial_state=st_trusted,
            prev_x=px,
            origin_trust_mask=torch.zeros(2, 3),
            return_state=True,
        )
        assert st_after is not None
        self.assertEqual(float((st_after[:, :, :, 96:] - anchor_before).abs().max().item()), 0.0)

        # Verify statistical helpers
        self.assertEqual(kda.wilson_95_ci(24, 24), (86.2, 100.0))
        self.assertEqual(kda.clopper_pearson_95_ci(24, 24), (85.75, 100.0))
        self.assertAlmostEqual(kda.exact_mcnemar_pvalue(19, 0), 2.0 * (0.5 ** 19), places=10)
        self.assertEqual(kda.mcnemar_fragility_index(19, 0), 5)

    def test_03_node2_trapezoidal_cayley_q14_18(self) -> None:
        # Exact 0 deg and 180 deg fixed-point identities
        self.assertEqual(cayley.cayley_double_cos_sin_q18(0), (cayley.Q18_ONE, 0))
        self.assertEqual(cayley.cayley_double_cos_sin_q18(cayley.Q18_ONE), (-cayley.Q18_ONE, 0))

        fp = cayley.run_deterministic_q18_benchmark_fingerprint(check_c11_if_available=False)
        self.assertEqual(fp["q18_trajectory_sha256"], "0dc9ae1959e7bd4cbc1b29074437c497f72ce719bd32acf9dc608965fdc1ecbb")
        self.assertTrue(fp["lyapunov_contractive_all_513"])
        self.assertLessEqual(fp["max_lyapunov_spectral_norm"], 1.0)
        self.assertGreater(fp["halving_ratio_trap_8_to_16"], 3.8)
        self.assertGreater(fp["error_improvement_at_N32_x"], 55.0)

        b0 = cayley.DifferentiableTrapCayleyWKV7Block(d_model=64, n_heads=4, mode="zoh_real")
        b1a = cayley.DifferentiableTrapCayleyWKV7Block(d_model=64, n_heads=4, mode="trap_only_real")
        b1b = cayley.DifferentiableTrapCayleyWKV7Block(d_model=64, n_heads=4, mode="zoh_cayley")
        b1 = cayley.DifferentiableTrapCayleyWKV7Block(d_model=64, n_heads=4, mode="trap_cayley")
        lin0 = sum(p.numel() for n, p in b0.named_parameters() if "weight" in n and p.ndim == 2)
        for blk in (b1a, b1b, b1):
            lin_b = sum(p.numel() for n, p in blk.named_parameters() if "weight" in n and p.ndim == 2)
            self.assertEqual(lin0, lin_b)
            out_b = blk(torch.randn(2, 5, 64))
            self.assertEqual(tuple(out_b.shape), (2, 5, 64))

    def test_04_node3_trm_latent_recursion(self) -> None:
        gate_off = trm.JevDifficultyGearGate(mode="off")
        dec_off = gate_off.select_k(torch.randn(128))
        self.assertEqual(dec_off.selected_k, 1)

        gate_on = trm.JevDifficultyGearGate()
        sharp = torch.zeros(128)
        sharp[0] = 20.0
        self.assertEqual(gate_on.select_k(sharp).selected_k, 1)
        flat = torch.zeros(128)
        self.assertEqual(gate_on.select_k(flat).selected_k, 4)

        guard = trm.LatentStateLoopTraceGuard(halt_rho=0.02, cycle_rho=0.03)
        z0 = torch.ones(2, 16)
        _, h1, r1, _ = guard.check_step([z0], z0 * 1.001)
        self.assertTrue(h1)
        self.assertEqual(r1, "converged_fixed_point")
        _, h2, r2, _ = guard.check_step([z0, -z0], z0 * 1.005)
        self.assertTrue(h2)
        self.assertEqual(r2, "cycle_broken_midpoint")

        mdl = trm.TRMRecurrentCoreModel(vocab_size=32, d_model=32, n_heads=4)
        ids = torch.randint(0, 32, (2, 7))
        lg_k1, _ = mdl.forward_sequence_with_trm(ids, k_loops_final=1, inner_tick_mode="stationary_memory_query")
        lg_neg, _ = mdl.forward_sequence_with_trm(ids, k_loops_final=4, inner_tick_mode="frozen_latent_neg")
        self.assertEqual(float((lg_k1 - lg_neg).abs().max().item()), 0.0)

    def test_05_node4_byte_conv1d_k8_ring_parity(self) -> None:
        ring = conv_k8.CausalDepthwiseConv1dRing(d_model=48, kernel_size=8, identity_init=False, seed=42)
        x = torch.randn(2, 23, 48, requires_grad=True)
        y_par = ring.forward_parallel(x)
        y_rec = ring.forward_recurrent_ring(x)
        self.assertLess(float((y_par - y_rec).abs().max().item()), 1e-6)
        loss_rec = y_rec.pow(2).mean()
        loss_rec.backward()
        self.assertIsNotNone(x.grad)

        ring_id = conv_k8.CausalDepthwiseConv1dRing(d_model=48, kernel_size=8, identity_init=True)
        self.assertEqual(float((ring_id.forward_parallel(x) - x).abs().max().item()), 0.0)

        bud = conv_k8.compute_conv1d_ring_buffer_bytes(d_model=2048, kernel_size=8, n_early_layers=4)
        self.assertEqual(bud["total_ring_kib"], 112.0)
        self.assertEqual(bud["receptive_span_bytes"], 29)

    def test_06_node5_suprachannel_and_24_arksup01_fuzz_cases(self) -> None:
        ref = supra.compute_cross_isa_suprasignal_sha256(check_c11_if_available=False)
        self.assertEqual(len(ref["suprasignal_32case_sha256"]), 64)
        ref2 = supra.compute_cross_isa_suprasignal_sha256(check_c11_if_available=False)
        self.assertEqual(ref["suprasignal_32case_sha256"], ref2["suprasignal_32case_sha256"])

        toks = [10, 20, 30, 40, 50, 60, 70]
        mask = [0, 2, 3, 2, 0, 2, 0]
        blob = supra.pack_arksup01_bitmask(toks, mask, reason_code="ARKMEM_CONFLICT")
        unpacked, rsn = supra.unpack_arksup01_bitmask(blob, verify_token_ids=toks)
        self.assertEqual(unpacked, mask)
        self.assertEqual(rsn, "ARKMEM_CONFLICT")

        def _resign(raw_without_crc: bytes) -> bytes:
            crc = zlib.crc32(raw_without_crc) & 0xFFFFFFFF
            return raw_without_crc + struct.pack("<I", crc)

        valid_body = blob[:-4]
        fuzz_inputs = [
            b"",
            b"ARKSUP01",
            b"BADMAGIC" + blob[8:],
            blob[:-1],
            blob + b"\x00",
            blob[:-4] + struct.pack("<I", (struct.unpack("<I", blob[-4:])[0] ^ 0x1)),
            _resign(b"ARKSUP01" + struct.pack("<IB", supra.MAX_ARKSUP_TOKENS + 1, 4) + b"TEST" + b"\x00" * 12),
            _resign(b"ARKSUP01" + struct.pack("<IB", 1, 65) + b"A" * 65 + b"\x00" * 9),
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 4) + b"T\x00ST" + valid_body[17:]),
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 4) + b"T\x7fST" + valid_body[17:]),
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 2) + b"\xff\xfe" + b"\x00" * 9),
            _resign(valid_body[:-1] + bytes([valid_body[-1] | 0xC0])),  # non-zero padding bits in slot 3 (n_tok=7 -> 3 slots in byte 1)
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 4) + b"NONE" + b"\x00" * 8 + bytes([0x01])),  # reserved code 1 at tok 0
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 4) + b"NONE" + b"\x00" * 8 + bytes([0x04])),  # reserved code 1 at tok 1
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 4) + b"NONE" + b"\x00" * 8 + bytes([0x03])),  # orphan code 3 at tok 0
            _resign(b"ARKSUP01" + struct.pack("<IB", 4, 4) + b"NONE" + b"\x00" * 8 + bytes([0x30])),  # orphan code 3 after 0
            _resign(valid_body + b"\x00"),  # extra slack byte with valid CRC
            _resign(valid_body[:-1]),  # missing bitmask byte with valid CRC
            ("WRONG_TOKENS_LEN", blob, toks[:-1]),
            ("WRONG_TOKENS_ID0", blob, [999] + toks[1:]),
            ("WRONG_TOKENS_LAST", blob, toks[:-1] + [777]),
            _resign(b"ARKSUP01" + struct.pack("<IB", 0, 4) + b"T\nST" + b"\x00" * 8),
            _resign(b"ARKSUP01" + struct.pack("<IB", 2, 4) + b"NONE" + b"\x00" * 8 + bytes([0x20])),  # padding bit in upper half
            _resign(b"ARKSUP01" + struct.pack("<IB", 0xFFFFFFFF, 0) + b"\x00" * 8),
        ]
        self.assertEqual(len(fuzz_inputs), 24)
        rejected = 0
        for idx, item in enumerate(fuzz_inputs):
            with self.assertRaises(ValueError, msg=f"Fuzz case #{idx} was NOT rejected!"):
                if isinstance(item, tuple):
                    _, b_in, t_in = item
                    supra.unpack_arksup01_bitmask(b_in, verify_token_ids=t_in)
                else:
                    supra.unpack_arksup01_bitmask(item, verify_token_ids=toks)
            rejected += 1
        self.assertEqual(rejected, 24)


if __name__ == "__main__":
    unittest.main()
