#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `tpu_pallas_wkv7/arkon_woodbury_sv_calibrator.py` (CPU, instant, 0 weights)."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG_DIR = str(ROOT / "tpu_pallas_wkv7")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from arkon_ternary_158bit_woodbury import (  # noqa: E402
    WoodburyModelArkplug,
    WoodburyProjectionRestorer,
)
from arkon_woodbury_sv_calibrator import (  # noqa: E402
    ARKWSV_HEADER_BYTES,
    calibrate_woodbury_sv_adam,
    fold_sv_scales_into_ab_np,
    fold_sv_scales_into_arkplug,
    pack_arkwsv01,
    svd_factor_ab_np,
    unpack_arkwsv01,
)


class TestArkonWoodburySVCalibrator(unittest.TestCase):
    def test_svd_factor_and_zero_cost_fold_exact(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.standard_normal((128, 16)).astype(np.float32)
        b = rng.standard_normal((16, 64)).astype(np.float32)
        u, sigv, sig, rel_err = svd_factor_ab_np(a, b)
        self.assertLess(rel_err, 1e-5)
        self.assertTrue(np.allclose(u.T @ u, np.eye(16), atol=1e-5))
        self.assertTrue(np.all(np.diff(sig) <= 1e-5))

        s = rng.uniform(0.0, 2.0, size=(16,)).astype(np.float32)
        a_cal, b_cal = fold_sv_scales_into_ab_np(u, sigv, s)
        x = rng.standard_normal((9, 128)).astype(np.float32)
        y_explicit = ((x @ u) * s[None, :]) @ sigv
        y_folded = (x @ a_cal) @ b_cal
        max_abs = float(np.max(np.abs(y_explicit - y_folded)))
        self.assertLess(max_abs, 1e-4)

    def test_arkwsv01_roundtrip_and_tamper_rejection(self) -> None:
        rng = np.random.default_rng(13)
        s = rng.uniform(0.1, 1.9, size=(24, 64)).astype(np.float32)
        blob = pack_arkwsv01(s, flags=3)
        self.assertEqual(len(blob), ARKWSV_HEADER_BYTES + 24 * 64 * 4)
        self.assertEqual(len(blob), 6172)
        dec, meta = unpack_arkwsv01(blob)
        self.assertEqual(meta, {"version": 1, "flags": 3, "n_layers": 24, "rank": 64})
        self.assertTrue(np.array_equal(s, dec))

        # Tamper single byte -> CRC32 must reject
        bad = bytearray(blob)
        bad[-1] ^= 0x01
        with self.assertRaises(ValueError):
            unpack_arkwsv01(bytes(bad))
        # Bad magic -> reject
        with self.assertRaises(ValueError):
            unpack_arkwsv01(b"NOPE0000" + blob[8:])
        # Truncated -> reject
        with self.assertRaises(ValueError):
            unpack_arkwsv01(blob[:-4])

    def test_fold_into_woodbury_model_arkplug_zero_extra_bytes(self) -> None:
        rng = np.random.default_rng(99)
        entries = {}
        sv_map = {}
        for li in range(2):
            a = rng.standard_normal((64, 8)).astype(np.float32) * 0.2
            b = rng.standard_normal((8, 32)).astype(np.float32) * 0.2
            entries[f"L{li}.ffn.value"] = WoodburyProjectionRestorer.from_float_ab(a, b, store_int8=False)
            sv_map[f"L{li}.ffn.value"] = np.linspace(0.2, 1.4, 8, dtype=np.float32)
        plug = WoodburyModelArkplug(entries=entries, calibration_tokens=8192, solver_wall_sec=1.5)
        plug_cal = fold_sv_scales_into_arkplug(plug, sv_map)
        self.assertEqual(plug.total_payload_bytes(), plug_cal.total_payload_bytes())
        # Verify scaled output matches explicit SVD scaling
        x = rng.standard_normal((5, 64)).astype(np.float32)
        for k, rest in plug.entries.items():
            u, sigv, _, _ = svd_factor_ab_np(rest.a_q_or_f16.astype(np.float32), rest.b_q_or_f16.astype(np.float32))
            y_exp = ((x @ u) * sv_map[k][None, :]) @ sigv
            y_got = plug_cal.entries[k].apply_np(x)
            self.assertLess(float(np.max(np.abs(y_exp - y_got))), 5e-3)

    def test_calibrate_woodbury_sv_adam_recovers_and_early_stops(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed locally")
        torch.manual_seed(0)
        s_true = torch.tensor([[0.3, 1.4, 0.7, 1.8], [1.2, 0.2, 1.5, 0.5]], dtype=torch.float32)
        X = torch.randn((16, 4))
        Y = X * s_true.mean(dim=0, keepdim=True)  # dummy target

        def loss_fn(s_param: torch.Tensor, _step: int) -> torch.Tensor:
            return torch.mean((s_param - s_true) ** 2)

        def dev_fn(s_det: torch.Tensor) -> float:
            return float(torch.mean((s_det - s_true) ** 2).item())

        best_s, rep = calibrate_woodbury_sv_adam(
            2, 4, loss_fn, n_steps=40, lr=0.1, wd_to_one=0.0, dev_eval_fn=dev_fn, eval_every=5
        )
        self.assertLess(rep["best_dev_nll"], 0.02)
        self.assertEqual(rep["trainable_params"], 8)
        self.assertEqual(rep["arkwsv01_bytes"], ARKWSV_HEADER_BYTES + 8 * 4)
        self.assertEqual(best_s.shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
