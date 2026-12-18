# ===----------------------------------------------------------------------=== #
# SPDX-License-Identifier: Apache-2.0
# RWKV-7 ("Goose", x070) & Arkon-Zero Pyramid Cross-Vendor Fused WKV-7 Kernels
# in Mojo 1.2.0 + MAX 26.7.0 (`v2.0` Shared-Memory + 1x SFU + D=64 / D=128)
#
# Implements generalized DPLR delta-rule [D x D] state tracking (D in {64, 128}):
#   S_t = S_{t-1} * diag(exp(-exp(w_t))) + (S_{t-1} @ aa_t) @ bb_t + v_t @ k_t
#   y_t = S_t @ r_t
#
# Post-Consilium v2.0 Architecture:
#   - GPU (`max.gpu`, NVIDIA CUDA sm_75+ / AMD ROCm / Apple Metal):
#     1 thread block per (batch * head), `D` threads per block (2 or 4 warps).
#     Thread `row` (0..D-1) pins all `D` floats of `S[bh, row, 0..D-1]` inside
#     hardware `SIMD[.float32, 8]` registers (`s0..s7` or `s0..s15`) across ALL `T`
#     steps (`0 B` HBM state traffic between tokens!), AND cooperatively stages
#     `(r_t, exp(-exp(w_t)), k_t, aa_t, bb_t)` into on-chip Shared Memory SRAM
#     (`1.25 KiB` for D=64, `2.50 KiB` for D=128) — cutting transcendental SFU
#     `exp(-exp(w))` evaluations by 64x (128x for D=128) and coalescing global loads!
#   - CPU (`SIMD[.float32, 8]`, x86_64 AVX2/AVX-512 & ARM64 NEON):
#     Single-source 8-wide SIMD register-resident loop with precomputed `w_decay`.
#   - Preserves `wkv7_fused_seq_v1_global` (`v1` pre-audit global-load kernel)
#     for reproducible apples-to-apples ablation in Scientific Paper #3.
# ===----------------------------------------------------------------------=== #

import extensibility
from extensibility import InputTensor, ManagedTensorSlice, OutputTensor
from max.algorithm import sync_parallelize
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from std.math import exp
from std.memory import stack_allocation
from std.memory.alloc import Layout, alloc
from std.utils.index import IndexList


@inline(.always)
def _simd8_sum(v: SIMD[.float32, 8]) -> Float32:
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))


def _wkv7_seq_cpu(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=4, ...],
):
    var bh_total = state_in.dim_size(0)
    var t_len = packed_in.dim_size(1)
    # Precompute `exp(-exp(w))` ONCE per (bh, t) and read `dt` across all 64 rows.
    var decay_ptr = alloc(Layout[Float32](count=bh_total * t_len * 64)).unsafe_leak()

    @inline(.always)
    def head_seq_worker(bh: Int) {
        var y_out, var state_out, var state_in, var packed_in, var decay_ptr, var t_len
    }:
        var d_head = decay_ptr.unsafe_offset(bh * t_len * 64)
        for t in range(t_len):
            var dt = d_head.unsafe_offset(t * 64)
            dt.unsafe_store(0, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 0)))))
            dt.unsafe_store(8, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 8)))))
            dt.unsafe_store(16, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 16)))))
            dt.unsafe_store(24, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 24)))))
            dt.unsafe_store(32, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 32)))))
            dt.unsafe_store(40, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 40)))))
            dt.unsafe_store(48, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 48)))))
            dt.unsafe_store(56, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 56)))))

        for row in range(64):
            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))

            for t in range(t_len):
                var dt = d_head.unsafe_offset(t * 64)
                var aa0 = packed_in.load[8](IndexList[4](bh, t, 4, 0))
                var aa1 = packed_in.load[8](IndexList[4](bh, t, 4, 8))
                var aa2 = packed_in.load[8](IndexList[4](bh, t, 4, 16))
                var aa3 = packed_in.load[8](IndexList[4](bh, t, 4, 24))
                var aa4 = packed_in.load[8](IndexList[4](bh, t, 4, 32))
                var aa5 = packed_in.load[8](IndexList[4](bh, t, 4, 40))
                var aa6 = packed_in.load[8](IndexList[4](bh, t, 4, 48))
                var aa7 = packed_in.load[8](IndexList[4](bh, t, 4, 56))

                var sa = _simd8_sum(
                    (s0 * aa0 + s1 * aa1)
                    + (s2 * aa2 + s3 * aa3)
                    + (s4 * aa4 + s5 * aa5)
                    + (s6 * aa6 + s7 * aa7)
                )

                var d0 = dt.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                var d1 = dt.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                var d2 = dt.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                var d3 = dt.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                var d4 = dt.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                var d5 = dt.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                var d6 = dt.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                var d7 = dt.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

                var bb0 = packed_in.load[8](IndexList[4](bh, t, 5, 0))
                var bb1 = packed_in.load[8](IndexList[4](bh, t, 5, 8))
                var bb2 = packed_in.load[8](IndexList[4](bh, t, 5, 16))
                var bb3 = packed_in.load[8](IndexList[4](bh, t, 5, 24))
                var bb4 = packed_in.load[8](IndexList[4](bh, t, 5, 32))
                var bb5 = packed_in.load[8](IndexList[4](bh, t, 5, 40))
                var bb6 = packed_in.load[8](IndexList[4](bh, t, 5, 48))
                var bb7 = packed_in.load[8](IndexList[4](bh, t, 5, 56))

                var k0 = packed_in.load[8](IndexList[4](bh, t, 2, 0))
                var k1 = packed_in.load[8](IndexList[4](bh, t, 2, 8))
                var k2 = packed_in.load[8](IndexList[4](bh, t, 2, 16))
                var k3 = packed_in.load[8](IndexList[4](bh, t, 2, 24))
                var k4 = packed_in.load[8](IndexList[4](bh, t, 2, 32))
                var k5 = packed_in.load[8](IndexList[4](bh, t, 2, 40))
                var k6 = packed_in.load[8](IndexList[4](bh, t, 2, 48))
                var k7 = packed_in.load[8](IndexList[4](bh, t, 2, 56))

                var vi = packed_in.load[1](IndexList[4](bh, t, 3, row))[0]

                s0 = s0 * d0 + sa * bb0 + vi * k0
                s1 = s1 * d1 + sa * bb1 + vi * k1
                s2 = s2 * d2 + sa * bb2 + vi * k2
                s3 = s3 * d3 + sa * bb3 + vi * k3
                s4 = s4 * d4 + sa * bb4 + vi * k4
                s5 = s5 * d5 + sa * bb5 + vi * k5
                s6 = s6 * d6 + sa * bb6 + vi * k6
                s7 = s7 * d7 + sa * bb7 + vi * k7

                var r0 = packed_in.load[8](IndexList[4](bh, t, 0, 0))
                var r1 = packed_in.load[8](IndexList[4](bh, t, 0, 8))
                var r2 = packed_in.load[8](IndexList[4](bh, t, 0, 16))
                var r3 = packed_in.load[8](IndexList[4](bh, t, 0, 24))
                var r4 = packed_in.load[8](IndexList[4](bh, t, 0, 32))
                var r5 = packed_in.load[8](IndexList[4](bh, t, 0, 40))
                var r6 = packed_in.load[8](IndexList[4](bh, t, 0, 48))
                var r7 = packed_in.load[8](IndexList[4](bh, t, 0, 56))

                var y_val = _simd8_sum(
                    (s0 * r0 + s1 * r1)
                    + (s2 * r2 + s3 * r3)
                    + (s4 * r4 + s5 * r5)
                    + (s6 * r6 + s7 * r7)
                )
                y_out.store[1](IndexList[3](bh, t, row), y_val)

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)

    sync_parallelize(head_seq_worker, bh_total)
    decay_ptr.free()


def _wkv7_seq_gpu_v2_shmem(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=4, ...],
    ctx: DeviceContext,
) raises:
    """Post-Consilium v2.0 GPU kernel: 1.25 KiB Shared-Memory SRAM tile + 1x SFU `exp(-exp(w))` per channel."""
    var gpu_ctx = ctx
    var bh_total = state_in.dim_size(0)
    var t_len = packed_in.dim_size(1)
    var bh_dev = Int32(bh_total)
    var t_dev = Int32(t_len)

    def wkv7_seq_gpu_v2_kernel() {
        var y_out, var state_out, var state_in, var packed_in, var bh_dev, var t_dev
    }:
        var shmem = stack_allocation[320, Float32, address_space=AddressSpace.SHARED]()
        var sh_r = shmem
        var sh_d = shmem.unsafe_offset(64)
        var sh_k = shmem.unsafe_offset(128)
        var sh_aa = shmem.unsafe_offset(192)
        var sh_bb = shmem.unsafe_offset(256)

        var bh = Int(block_idx.x)
        var row = Int(thread_idx.x)
        if bh < Int(bh_dev) and row < 64:
            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))

            for t in range(Int(t_dev)):
                # Coalesced 1-float-per-thread load + single `exp(-exp(w))` SFU evaluation!
                sh_r.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 0, row))[0])
                var w_col = packed_in.load[1](IndexList[4](bh, t, 1, row))[0]
                sh_d.unsafe_store(row, exp(-exp(w_col)))
                sh_k.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 2, row))[0])
                var vi = packed_in.load[1](IndexList[4](bh, t, 3, row))[0]
                sh_aa.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 4, row))[0])
                sh_bb.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 5, row))[0])
                barrier()

                var aa0 = sh_aa.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                var aa1 = sh_aa.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                var aa2 = sh_aa.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                var aa3 = sh_aa.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                var aa4 = sh_aa.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                var aa5 = sh_aa.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                var aa6 = sh_aa.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                var aa7 = sh_aa.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

                var sa = _simd8_sum(
                    (s0 * aa0 + s1 * aa1)
                    + (s2 * aa2 + s3 * aa3)
                    + (s4 * aa4 + s5 * aa5)
                    + (s6 * aa6 + s7 * aa7)
                )

                var d0 = sh_d.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                var d1 = sh_d.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                var d2 = sh_d.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                var d3 = sh_d.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                var d4 = sh_d.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                var d5 = sh_d.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                var d6 = sh_d.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                var d7 = sh_d.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

                var bb0 = sh_bb.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                var bb1 = sh_bb.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                var bb2 = sh_bb.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                var bb3 = sh_bb.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                var bb4 = sh_bb.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                var bb5 = sh_bb.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                var bb6 = sh_bb.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                var bb7 = sh_bb.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

                var k0 = sh_k.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                var k1 = sh_k.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                var k2 = sh_k.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                var k3 = sh_k.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                var k4 = sh_k.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                var k5 = sh_k.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                var k6 = sh_k.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                var k7 = sh_k.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

                s0 = s0 * d0 + sa * bb0 + vi * k0
                s1 = s1 * d1 + sa * bb1 + vi * k1
                s2 = s2 * d2 + sa * bb2 + vi * k2
                s3 = s3 * d3 + sa * bb3 + vi * k3
                s4 = s4 * d4 + sa * bb4 + vi * k4
                s5 = s5 * d5 + sa * bb5 + vi * k5
                s6 = s6 * d6 + sa * bb6 + vi * k6
                s7 = s7 * d7 + sa * bb7 + vi * k7

                var r0 = sh_r.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                var r1 = sh_r.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                var r2 = sh_r.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                var r3 = sh_r.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                var r4 = sh_r.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                var r5 = sh_r.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                var r6 = sh_r.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                var r7 = sh_r.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

                var y_val = _simd8_sum(
                    (s0 * r0 + s1 * r1)
                    + (s2 * r2 + s3 * r3)
                    + (s4 * r4 + s5 * r5)
                    + (s6 * r6 + s7 * r7)
                )
                y_out.store[1](IndexList[3](bh, t, row), y_val)
                barrier()

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)

    gpu_ctx.enqueue_function(
        wkv7_seq_gpu_v2_kernel, grid_dim=bh_total, block_dim=64
    )


def _wkv7_seq_gpu_v1_global(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=4, ...],
    ctx: DeviceContext,
) raises:
    """Pre-audit v1 GPU kernel (retained strictly as an ablation baseline for Paper #3)."""
    var gpu_ctx = ctx
    var bh_total = state_in.dim_size(0)
    var t_len = packed_in.dim_size(1)
    var bh_dev = Int32(bh_total)
    var t_dev = Int32(t_len)

    def wkv7_seq_gpu_v1_kernel() {
        var y_out, var state_out, var state_in, var packed_in, var bh_dev, var t_dev
    }:
        var bh = Int(block_idx.x)
        var row = Int(thread_idx.x)
        if bh < Int(bh_dev) and row < 64:
            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))

            for t in range(Int(t_dev)):
                var aa0 = packed_in.load[8](IndexList[4](bh, t, 4, 0))
                var aa1 = packed_in.load[8](IndexList[4](bh, t, 4, 8))
                var aa2 = packed_in.load[8](IndexList[4](bh, t, 4, 16))
                var aa3 = packed_in.load[8](IndexList[4](bh, t, 4, 24))
                var aa4 = packed_in.load[8](IndexList[4](bh, t, 4, 32))
                var aa5 = packed_in.load[8](IndexList[4](bh, t, 4, 40))
                var aa6 = packed_in.load[8](IndexList[4](bh, t, 4, 48))
                var aa7 = packed_in.load[8](IndexList[4](bh, t, 4, 56))

                var sa = _simd8_sum(
                    (s0 * aa0 + s1 * aa1)
                    + (s2 * aa2 + s3 * aa3)
                    + (s4 * aa4 + s5 * aa5)
                    + (s6 * aa6 + s7 * aa7)
                )

                var d0 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 0))))
                var d1 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 8))))
                var d2 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 16))))
                var d3 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 24))))
                var d4 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 32))))
                var d5 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 40))))
                var d6 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 48))))
                var d7 = exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, 56))))

                var bb0 = packed_in.load[8](IndexList[4](bh, t, 5, 0))
                var bb1 = packed_in.load[8](IndexList[4](bh, t, 5, 8))
                var bb2 = packed_in.load[8](IndexList[4](bh, t, 5, 16))
                var bb3 = packed_in.load[8](IndexList[4](bh, t, 5, 24))
                var bb4 = packed_in.load[8](IndexList[4](bh, t, 5, 32))
                var bb5 = packed_in.load[8](IndexList[4](bh, t, 5, 40))
                var bb6 = packed_in.load[8](IndexList[4](bh, t, 5, 48))
                var bb7 = packed_in.load[8](IndexList[4](bh, t, 5, 56))

                var k0 = packed_in.load[8](IndexList[4](bh, t, 2, 0))
                var k1 = packed_in.load[8](IndexList[4](bh, t, 2, 8))
                var k2 = packed_in.load[8](IndexList[4](bh, t, 2, 16))
                var k3 = packed_in.load[8](IndexList[4](bh, t, 2, 24))
                var k4 = packed_in.load[8](IndexList[4](bh, t, 2, 32))
                var k5 = packed_in.load[8](IndexList[4](bh, t, 2, 40))
                var k6 = packed_in.load[8](IndexList[4](bh, t, 2, 48))
                var k7 = packed_in.load[8](IndexList[4](bh, t, 2, 56))

                var vi = packed_in.load[1](IndexList[4](bh, t, 3, row))[0]

                s0 = s0 * d0 + sa * bb0 + vi * k0
                s1 = s1 * d1 + sa * bb1 + vi * k1
                s2 = s2 * d2 + sa * bb2 + vi * k2
                s3 = s3 * d3 + sa * bb3 + vi * k3
                s4 = s4 * d4 + sa * bb4 + vi * k4
                s5 = s5 * d5 + sa * bb5 + vi * k5
                s6 = s6 * d6 + sa * bb6 + vi * k6
                s7 = s7 * d7 + sa * bb7 + vi * k7

                var r0 = packed_in.load[8](IndexList[4](bh, t, 0, 0))
                var r1 = packed_in.load[8](IndexList[4](bh, t, 0, 8))
                var r2 = packed_in.load[8](IndexList[4](bh, t, 0, 16))
                var r3 = packed_in.load[8](IndexList[4](bh, t, 0, 24))
                var r4 = packed_in.load[8](IndexList[4](bh, t, 0, 32))
                var r5 = packed_in.load[8](IndexList[4](bh, t, 0, 40))
                var r6 = packed_in.load[8](IndexList[4](bh, t, 0, 48))
                var r7 = packed_in.load[8](IndexList[4](bh, t, 0, 56))

                var y_val = _simd8_sum(
                    (s0 * r0 + s1 * r1)
                    + (s2 * r2 + s3 * r3)
                    + (s4 * r4 + s5 * r5)
                    + (s6 * r6 + s7 * r7)
                )
                y_out.store[1](IndexList[3](bh, t, row), y_val)

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)

    gpu_ctx.enqueue_function(
        wkv7_seq_gpu_v1_kernel, grid_dim=bh_total, block_dim=64
    )


def _wkv7_seq_d128_cpu(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=4, ...],
):
    """Single-source CPU SIMD kernel for Arkon-Zero MRI-Pyramid `D=128` (`[128 x 128]` matrix state per head)."""
    var bh_total = state_in.dim_size(0)
    var t_len = packed_in.dim_size(1)
    var decay_ptr = alloc(Layout[Float32](count=bh_total * t_len * 128)).unsafe_leak()

    @inline(.always)
    def head_d128_worker(bh: Int) {
        var y_out, var state_out, var state_in, var packed_in, var decay_ptr, var t_len
    }:
        var d_head = decay_ptr.unsafe_offset(bh * t_len * 128)
        for t in range(t_len):
            var dt = d_head.unsafe_offset(t * 128)
            for seg in range(16):
                var col = seg * 8
                dt.unsafe_store(col, exp(-exp(packed_in.load[8](IndexList[4](bh, t, 1, col)))))

        for row in range(128):
            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))
            var s8 = state_in.load[8](IndexList[3](bh, row, 64))
            var s9 = state_in.load[8](IndexList[3](bh, row, 72))
            var s10 = state_in.load[8](IndexList[3](bh, row, 80))
            var s11 = state_in.load[8](IndexList[3](bh, row, 88))
            var s12 = state_in.load[8](IndexList[3](bh, row, 96))
            var s13 = state_in.load[8](IndexList[3](bh, row, 104))
            var s14 = state_in.load[8](IndexList[3](bh, row, 112))
            var s15 = state_in.load[8](IndexList[3](bh, row, 120))

            for t in range(t_len):
                var dt = d_head.unsafe_offset(t * 128)
                var sa_lo = (
                    (s0 * packed_in.load[8](IndexList[4](bh, t, 4, 0)) + s1 * packed_in.load[8](IndexList[4](bh, t, 4, 8)))
                    + (s2 * packed_in.load[8](IndexList[4](bh, t, 4, 16)) + s3 * packed_in.load[8](IndexList[4](bh, t, 4, 24)))
                    + (s4 * packed_in.load[8](IndexList[4](bh, t, 4, 32)) + s5 * packed_in.load[8](IndexList[4](bh, t, 4, 40)))
                    + (s6 * packed_in.load[8](IndexList[4](bh, t, 4, 48)) + s7 * packed_in.load[8](IndexList[4](bh, t, 4, 56)))
                )
                var sa_hi = (
                    (s8 * packed_in.load[8](IndexList[4](bh, t, 4, 64)) + s9 * packed_in.load[8](IndexList[4](bh, t, 4, 72)))
                    + (s10 * packed_in.load[8](IndexList[4](bh, t, 4, 80)) + s11 * packed_in.load[8](IndexList[4](bh, t, 4, 88)))
                    + (s12 * packed_in.load[8](IndexList[4](bh, t, 4, 96)) + s13 * packed_in.load[8](IndexList[4](bh, t, 4, 104)))
                    + (s14 * packed_in.load[8](IndexList[4](bh, t, 4, 112)) + s15 * packed_in.load[8](IndexList[4](bh, t, 4, 120)))
                )
                var sa = _simd8_sum(sa_lo + sa_hi)
                var vi = packed_in.load[1](IndexList[4](bh, t, 3, row))[0]

                s0 = s0 * dt.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 0)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 0))
                s1 = s1 * dt.unsafe_offset(8).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 8)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 8))
                s2 = s2 * dt.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 16)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 16))
                s3 = s3 * dt.unsafe_offset(24).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 24)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 24))
                s4 = s4 * dt.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 32)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 32))
                s5 = s5 * dt.unsafe_offset(40).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 40)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 40))
                s6 = s6 * dt.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 48)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 48))
                s7 = s7 * dt.unsafe_offset(56).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 56)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 56))
                s8 = s8 * dt.unsafe_offset(64).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 64)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 64))
                s9 = s9 * dt.unsafe_offset(72).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 72)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 72))
                s10 = s10 * dt.unsafe_offset(80).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 80)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 80))
                s11 = s11 * dt.unsafe_offset(88).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 88)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 88))
                s12 = s12 * dt.unsafe_offset(96).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 96)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 96))
                s13 = s13 * dt.unsafe_offset(104).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 104)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 104))
                s14 = s14 * dt.unsafe_offset(112).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 112)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 112))
                s15 = s15 * dt.unsafe_offset(120).unsafe_load[width=8, alignment=1]() + sa * packed_in.load[8](IndexList[4](bh, t, 5, 120)) + vi * packed_in.load[8](IndexList[4](bh, t, 2, 120))

                var y_lo = (
                    (s0 * packed_in.load[8](IndexList[4](bh, t, 0, 0)) + s1 * packed_in.load[8](IndexList[4](bh, t, 0, 8)))
                    + (s2 * packed_in.load[8](IndexList[4](bh, t, 0, 16)) + s3 * packed_in.load[8](IndexList[4](bh, t, 0, 24)))
                    + (s4 * packed_in.load[8](IndexList[4](bh, t, 0, 32)) + s5 * packed_in.load[8](IndexList[4](bh, t, 0, 40)))
                    + (s6 * packed_in.load[8](IndexList[4](bh, t, 0, 48)) + s7 * packed_in.load[8](IndexList[4](bh, t, 0, 56)))
                )
                var y_hi = (
                    (s8 * packed_in.load[8](IndexList[4](bh, t, 0, 64)) + s9 * packed_in.load[8](IndexList[4](bh, t, 0, 72)))
                    + (s10 * packed_in.load[8](IndexList[4](bh, t, 0, 80)) + s11 * packed_in.load[8](IndexList[4](bh, t, 0, 88)))
                    + (s12 * packed_in.load[8](IndexList[4](bh, t, 0, 96)) + s13 * packed_in.load[8](IndexList[4](bh, t, 0, 104)))
                    + (s14 * packed_in.load[8](IndexList[4](bh, t, 0, 112)) + s15 * packed_in.load[8](IndexList[4](bh, t, 0, 120)))
                )
                y_out.store[1](IndexList[3](bh, t, row), _simd8_sum(y_lo + y_hi))

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)
            state_out.store[8](IndexList[3](bh, row, 64), s8)
            state_out.store[8](IndexList[3](bh, row, 72), s9)
            state_out.store[8](IndexList[3](bh, row, 80), s10)
            state_out.store[8](IndexList[3](bh, row, 88), s11)
            state_out.store[8](IndexList[3](bh, row, 96), s12)
            state_out.store[8](IndexList[3](bh, row, 104), s13)
            state_out.store[8](IndexList[3](bh, row, 112), s14)
            state_out.store[8](IndexList[3](bh, row, 120), s15)

    sync_parallelize(head_d128_worker, bh_total)
    decay_ptr.free()


def _wkv7_seq_d128_gpu(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=4, ...],
    ctx: DeviceContext,
) raises:
    """Register-resident + 2.50 KiB Shared-Memory GPU kernel for Arkon-Zero MRI-Pyramid `D=128` (`[128 x 128]` state)."""
    var gpu_ctx = ctx
    var bh_total = state_in.dim_size(0)
    var t_len = packed_in.dim_size(1)
    var bh_dev = Int32(bh_total)
    var t_dev = Int32(t_len)

    def wkv7_seq_d128_gpu_kernel() {
        var y_out, var state_out, var state_in, var packed_in, var bh_dev, var t_dev
    }:
        var shmem = stack_allocation[640, Float32, address_space=AddressSpace.SHARED]()
        var sh_r = shmem
        var sh_d = shmem.unsafe_offset(128)
        var sh_k = shmem.unsafe_offset(256)
        var sh_aa = shmem.unsafe_offset(384)
        var sh_bb = shmem.unsafe_offset(512)

        var bh = Int(block_idx.x)
        var row = Int(thread_idx.x)
        if bh < Int(bh_dev) and row < 128:
            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))
            var s8 = state_in.load[8](IndexList[3](bh, row, 64))
            var s9 = state_in.load[8](IndexList[3](bh, row, 72))
            var s10 = state_in.load[8](IndexList[3](bh, row, 80))
            var s11 = state_in.load[8](IndexList[3](bh, row, 88))
            var s12 = state_in.load[8](IndexList[3](bh, row, 96))
            var s13 = state_in.load[8](IndexList[3](bh, row, 104))
            var s14 = state_in.load[8](IndexList[3](bh, row, 112))
            var s15 = state_in.load[8](IndexList[3](bh, row, 120))

            for t in range(Int(t_dev)):
                sh_r.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 0, row))[0])
                var w_col = packed_in.load[1](IndexList[4](bh, t, 1, row))[0]
                sh_d.unsafe_store(row, exp(-exp(w_col)))
                sh_k.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 2, row))[0])
                var vi = packed_in.load[1](IndexList[4](bh, t, 3, row))[0]
                sh_aa.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 4, row))[0])
                sh_bb.unsafe_store(row, packed_in.load[1](IndexList[4](bh, t, 5, row))[0])
                barrier()

                var sa_lo = (
                    (s0 * sh_aa.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + s1 * sh_aa.unsafe_offset(8).unsafe_load[width=8, alignment=1]())
                    + (s2 * sh_aa.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + s3 * sh_aa.unsafe_offset(24).unsafe_load[width=8, alignment=1]())
                    + (s4 * sh_aa.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + s5 * sh_aa.unsafe_offset(40).unsafe_load[width=8, alignment=1]())
                    + (s6 * sh_aa.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + s7 * sh_aa.unsafe_offset(56).unsafe_load[width=8, alignment=1]())
                )
                var sa_hi = (
                    (s8 * sh_aa.unsafe_offset(64).unsafe_load[width=8, alignment=1]() + s9 * sh_aa.unsafe_offset(72).unsafe_load[width=8, alignment=1]())
                    + (s10 * sh_aa.unsafe_offset(80).unsafe_load[width=8, alignment=1]() + s11 * sh_aa.unsafe_offset(88).unsafe_load[width=8, alignment=1]())
                    + (s12 * sh_aa.unsafe_offset(96).unsafe_load[width=8, alignment=1]() + s13 * sh_aa.unsafe_offset(104).unsafe_load[width=8, alignment=1]())
                    + (s14 * sh_aa.unsafe_offset(112).unsafe_load[width=8, alignment=1]() + s15 * sh_aa.unsafe_offset(120).unsafe_load[width=8, alignment=1]())
                )
                var sa = _simd8_sum(sa_lo + sa_hi)

                s0 = s0 * sh_d.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
                s1 = s1 * sh_d.unsafe_offset(8).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(8).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
                s2 = s2 * sh_d.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
                s3 = s3 * sh_d.unsafe_offset(24).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(24).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
                s4 = s4 * sh_d.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
                s5 = s5 * sh_d.unsafe_offset(40).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(40).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
                s6 = s6 * sh_d.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
                s7 = s7 * sh_d.unsafe_offset(56).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(56).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(56).unsafe_load[width=8, alignment=1]()
                s8 = s8 * sh_d.unsafe_offset(64).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(64).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(64).unsafe_load[width=8, alignment=1]()
                s9 = s9 * sh_d.unsafe_offset(72).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(72).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(72).unsafe_load[width=8, alignment=1]()
                s10 = s10 * sh_d.unsafe_offset(80).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(80).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(80).unsafe_load[width=8, alignment=1]()
                s11 = s11 * sh_d.unsafe_offset(88).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(88).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(88).unsafe_load[width=8, alignment=1]()
                s12 = s12 * sh_d.unsafe_offset(96).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(96).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(96).unsafe_load[width=8, alignment=1]()
                s13 = s13 * sh_d.unsafe_offset(104).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(104).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(104).unsafe_load[width=8, alignment=1]()
                s14 = s14 * sh_d.unsafe_offset(112).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(112).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(112).unsafe_load[width=8, alignment=1]()
                s15 = s15 * sh_d.unsafe_offset(120).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(120).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(120).unsafe_load[width=8, alignment=1]()

                var y_lo = (
                    (s0 * sh_r.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + s1 * sh_r.unsafe_offset(8).unsafe_load[width=8, alignment=1]())
                    + (s2 * sh_r.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + s3 * sh_r.unsafe_offset(24).unsafe_load[width=8, alignment=1]())
                    + (s4 * sh_r.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + s5 * sh_r.unsafe_offset(40).unsafe_load[width=8, alignment=1]())
                    + (s6 * sh_r.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + s7 * sh_r.unsafe_offset(56).unsafe_load[width=8, alignment=1]())
                )
                var y_hi = (
                    (s8 * sh_r.unsafe_offset(64).unsafe_load[width=8, alignment=1]() + s9 * sh_r.unsafe_offset(72).unsafe_load[width=8, alignment=1]())
                    + (s10 * sh_r.unsafe_offset(80).unsafe_load[width=8, alignment=1]() + s11 * sh_r.unsafe_offset(88).unsafe_load[width=8, alignment=1]())
                    + (s12 * sh_r.unsafe_offset(96).unsafe_load[width=8, alignment=1]() + s13 * sh_r.unsafe_offset(104).unsafe_load[width=8, alignment=1]())
                    + (s14 * sh_r.unsafe_offset(112).unsafe_load[width=8, alignment=1]() + s15 * sh_r.unsafe_offset(120).unsafe_load[width=8, alignment=1]())
                )
                y_out.store[1](IndexList[3](bh, t, row), _simd8_sum(y_lo + y_hi))
                barrier()

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)
            state_out.store[8](IndexList[3](bh, row, 64), s8)
            state_out.store[8](IndexList[3](bh, row, 72), s9)
            state_out.store[8](IndexList[3](bh, row, 80), s10)
            state_out.store[8](IndexList[3](bh, row, 88), s11)
            state_out.store[8](IndexList[3](bh, row, 96), s12)
            state_out.store[8](IndexList[3](bh, row, 104), s13)
            state_out.store[8](IndexList[3](bh, row, 112), s14)
            state_out.store[8](IndexList[3](bh, row, 120), s15)

    gpu_ctx.enqueue_function(
        wkv7_seq_d128_gpu_kernel, grid_dim=bh_total, block_dim=128
    )


def _wkv7_step_cpu(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=2, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
):
    var bh_total = state_in.dim_size(0)

    @inline(.always)
    def head_step_worker(bh: Int) {
        var y_out, var state_out, var state_in, var packed_in
    }:
        var d0 = packed_in.load[8](IndexList[3](bh, 1, 0))
        var d1 = packed_in.load[8](IndexList[3](bh, 1, 8))
        var d2 = packed_in.load[8](IndexList[3](bh, 1, 16))
        var d3 = packed_in.load[8](IndexList[3](bh, 1, 24))
        var d4 = packed_in.load[8](IndexList[3](bh, 1, 32))
        var d5 = packed_in.load[8](IndexList[3](bh, 1, 40))
        var d6 = packed_in.load[8](IndexList[3](bh, 1, 48))
        var d7 = packed_in.load[8](IndexList[3](bh, 1, 56))

        var aa0 = packed_in.load[8](IndexList[3](bh, 4, 0))
        var aa1 = packed_in.load[8](IndexList[3](bh, 4, 8))
        var aa2 = packed_in.load[8](IndexList[3](bh, 4, 16))
        var aa3 = packed_in.load[8](IndexList[3](bh, 4, 24))
        var aa4 = packed_in.load[8](IndexList[3](bh, 4, 32))
        var aa5 = packed_in.load[8](IndexList[3](bh, 4, 40))
        var aa6 = packed_in.load[8](IndexList[3](bh, 4, 48))
        var aa7 = packed_in.load[8](IndexList[3](bh, 4, 56))

        var bb0 = packed_in.load[8](IndexList[3](bh, 5, 0))
        var bb1 = packed_in.load[8](IndexList[3](bh, 5, 8))
        var bb2 = packed_in.load[8](IndexList[3](bh, 5, 16))
        var bb3 = packed_in.load[8](IndexList[3](bh, 5, 24))
        var bb4 = packed_in.load[8](IndexList[3](bh, 5, 32))
        var bb5 = packed_in.load[8](IndexList[3](bh, 5, 40))
        var bb6 = packed_in.load[8](IndexList[3](bh, 5, 48))
        var bb7 = packed_in.load[8](IndexList[3](bh, 5, 56))

        var k0 = packed_in.load[8](IndexList[3](bh, 2, 0))
        var k1 = packed_in.load[8](IndexList[3](bh, 2, 8))
        var k2 = packed_in.load[8](IndexList[3](bh, 2, 16))
        var k3 = packed_in.load[8](IndexList[3](bh, 2, 24))
        var k4 = packed_in.load[8](IndexList[3](bh, 2, 32))
        var k5 = packed_in.load[8](IndexList[3](bh, 2, 40))
        var k6 = packed_in.load[8](IndexList[3](bh, 2, 48))
        var k7 = packed_in.load[8](IndexList[3](bh, 2, 56))

        var r0 = packed_in.load[8](IndexList[3](bh, 0, 0))
        var r1 = packed_in.load[8](IndexList[3](bh, 0, 8))
        var r2 = packed_in.load[8](IndexList[3](bh, 0, 16))
        var r3 = packed_in.load[8](IndexList[3](bh, 0, 24))
        var r4 = packed_in.load[8](IndexList[3](bh, 0, 32))
        var r5 = packed_in.load[8](IndexList[3](bh, 0, 40))
        var r6 = packed_in.load[8](IndexList[3](bh, 0, 48))
        var r7 = packed_in.load[8](IndexList[3](bh, 0, 56))

        for row in range(64):
            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))

            var sa = _simd8_sum(
                (s0 * aa0 + s1 * aa1)
                + (s2 * aa2 + s3 * aa3)
                + (s4 * aa4 + s5 * aa5)
                + (s6 * aa6 + s7 * aa7)
            )
            var vi = packed_in.load[1](IndexList[3](bh, 3, row))[0]

            s0 = s0 * d0 + sa * bb0 + vi * k0
            s1 = s1 * d1 + sa * bb1 + vi * k1
            s2 = s2 * d2 + sa * bb2 + vi * k2
            s3 = s3 * d3 + sa * bb3 + vi * k3
            s4 = s4 * d4 + sa * bb4 + vi * k4
            s5 = s5 * d5 + sa * bb5 + vi * k5
            s6 = s6 * d6 + sa * bb6 + vi * k6
            s7 = s7 * d7 + sa * bb7 + vi * k7

            var y_val = _simd8_sum(
                (s0 * r0 + s1 * r1)
                + (s2 * r2 + s3 * r3)
                + (s4 * r4 + s5 * r5)
                + (s6 * r6 + s7 * r7)
            )
            y_out.store[1](IndexList[2](bh, row), y_val)

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)

    sync_parallelize(head_step_worker, bh_total)


def _wkv7_step_gpu(
    y_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=2, ...],
    state_out: ManagedTensorSlice[mut=True, dtype=.float32, rank=3, ...],
    state_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    packed_in: ManagedTensorSlice[dtype=.float32, rank=3, ...],
    ctx: DeviceContext,
) raises:
    var gpu_ctx = ctx
    var bh_total = state_in.dim_size(0)
    var bh_dev = Int32(bh_total)

    def wkv7_step_gpu_kernel() {
        var y_out, var state_out, var state_in, var packed_in, var bh_dev
    }:
        var shmem = stack_allocation[320, Float32, address_space=AddressSpace.SHARED]()
        var sh_r = shmem
        var sh_d = shmem.unsafe_offset(64)
        var sh_k = shmem.unsafe_offset(128)
        var sh_aa = shmem.unsafe_offset(192)
        var sh_bb = shmem.unsafe_offset(256)

        var bh = Int(block_idx.x)
        var row = Int(thread_idx.x)
        if bh < Int(bh_dev) and row < 64:
            sh_r.unsafe_store(row, packed_in.load[1](IndexList[3](bh, 0, row))[0])
            sh_d.unsafe_store(row, packed_in.load[1](IndexList[3](bh, 1, row))[0])
            sh_k.unsafe_store(row, packed_in.load[1](IndexList[3](bh, 2, row))[0])
            var vi = packed_in.load[1](IndexList[3](bh, 3, row))[0]
            sh_aa.unsafe_store(row, packed_in.load[1](IndexList[3](bh, 4, row))[0])
            sh_bb.unsafe_store(row, packed_in.load[1](IndexList[3](bh, 5, row))[0])
            barrier()

            var s0 = state_in.load[8](IndexList[3](bh, row, 0))
            var s1 = state_in.load[8](IndexList[3](bh, row, 8))
            var s2 = state_in.load[8](IndexList[3](bh, row, 16))
            var s3 = state_in.load[8](IndexList[3](bh, row, 24))
            var s4 = state_in.load[8](IndexList[3](bh, row, 32))
            var s5 = state_in.load[8](IndexList[3](bh, row, 40))
            var s6 = state_in.load[8](IndexList[3](bh, row, 48))
            var s7 = state_in.load[8](IndexList[3](bh, row, 56))

            var sa = _simd8_sum(
                (s0 * sh_aa.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + s1 * sh_aa.unsafe_offset(8).unsafe_load[width=8, alignment=1]())
                + (s2 * sh_aa.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + s3 * sh_aa.unsafe_offset(24).unsafe_load[width=8, alignment=1]())
                + (s4 * sh_aa.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + s5 * sh_aa.unsafe_offset(40).unsafe_load[width=8, alignment=1]())
                + (s6 * sh_aa.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + s7 * sh_aa.unsafe_offset(56).unsafe_load[width=8, alignment=1]())
            )

            s0 = s0 * sh_d.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(0).unsafe_load[width=8, alignment=1]()
            s1 = s1 * sh_d.unsafe_offset(8).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(8).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(8).unsafe_load[width=8, alignment=1]()
            s2 = s2 * sh_d.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(16).unsafe_load[width=8, alignment=1]()
            s3 = s3 * sh_d.unsafe_offset(24).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(24).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(24).unsafe_load[width=8, alignment=1]()
            s4 = s4 * sh_d.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(32).unsafe_load[width=8, alignment=1]()
            s5 = s5 * sh_d.unsafe_offset(40).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(40).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(40).unsafe_load[width=8, alignment=1]()
            s6 = s6 * sh_d.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(48).unsafe_load[width=8, alignment=1]()
            s7 = s7 * sh_d.unsafe_offset(56).unsafe_load[width=8, alignment=1]() + sa * sh_bb.unsafe_offset(56).unsafe_load[width=8, alignment=1]() + vi * sh_k.unsafe_offset(56).unsafe_load[width=8, alignment=1]()

            var y_val = _simd8_sum(
                (s0 * sh_r.unsafe_offset(0).unsafe_load[width=8, alignment=1]() + s1 * sh_r.unsafe_offset(8).unsafe_load[width=8, alignment=1]())
                + (s2 * sh_r.unsafe_offset(16).unsafe_load[width=8, alignment=1]() + s3 * sh_r.unsafe_offset(24).unsafe_load[width=8, alignment=1]())
                + (s4 * sh_r.unsafe_offset(32).unsafe_load[width=8, alignment=1]() + s5 * sh_r.unsafe_offset(40).unsafe_load[width=8, alignment=1]())
                + (s6 * sh_r.unsafe_offset(48).unsafe_load[width=8, alignment=1]() + s7 * sh_r.unsafe_offset(56).unsafe_load[width=8, alignment=1]())
            )
            y_out.store[1](IndexList[2](bh, row), y_val)

            state_out.store[8](IndexList[3](bh, row, 0), s0)
            state_out.store[8](IndexList[3](bh, row, 8), s1)
            state_out.store[8](IndexList[3](bh, row, 16), s2)
            state_out.store[8](IndexList[3](bh, row, 24), s3)
            state_out.store[8](IndexList[3](bh, row, 32), s4)
            state_out.store[8](IndexList[3](bh, row, 40), s5)
            state_out.store[8](IndexList[3](bh, row, 48), s6)
            state_out.store[8](IndexList[3](bh, row, 56), s7)

    gpu_ctx.enqueue_function(
        wkv7_step_gpu_kernel, grid_dim=bh_total, block_dim=64
    )


@extensibility.register("wkv7_fused_seq")
struct WKV7FusedSeq:
    """v2.0 Register-resident + Shared-Memory SRAM T-token WKV-7 kernel (`packed_in`: `[BH, T, 6, 64]`)."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        y_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_in: InputTensor[dtype=.float32, rank=3, ...],
        packed_in: InputTensor[dtype=.float32, rank=4, ...],
        ctx: DeviceContext,
    ) raises:
        comptime if target == "cpu":
            _wkv7_seq_cpu(y_out, state_out, state_in, packed_in)
        elif target == "gpu":
            _wkv7_seq_gpu_v2_shmem(y_out, state_out, state_in, packed_in, ctx)
        else:
            raise Error("Unsupported target for wkv7_fused_seq:", target)


@extensibility.register("wkv7_fused_seq_v1_global")
struct WKV7FusedSeqV1Global:
    """v1.0 Naive global-load WKV-7 kernel retained as an apples-to-apples ablation baseline."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        y_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_in: InputTensor[dtype=.float32, rank=3, ...],
        packed_in: InputTensor[dtype=.float32, rank=4, ...],
        ctx: DeviceContext,
    ) raises:
        comptime if target == "cpu":
            _wkv7_seq_cpu(y_out, state_out, state_in, packed_in)
        elif target == "gpu":
            _wkv7_seq_gpu_v1_global(y_out, state_out, state_in, packed_in, ctx)
        else:
            raise Error("Unsupported target for wkv7_fused_seq_v1_global:", target)


@extensibility.register("wkv7_fused_seq_d128")
struct WKV7FusedSeqD128:
    """v2.0 Single-source GPU+CPU WKV-7 kernel for Arkon-Zero MRI-Pyramid `D=128` (`[128 x 128]` matrix state)."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        y_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_in: InputTensor[dtype=.float32, rank=3, ...],
        packed_in: InputTensor[dtype=.float32, rank=4, ...],
        ctx: DeviceContext,
    ) raises:
        comptime if target == "cpu":
            _wkv7_seq_d128_cpu(y_out, state_out, state_in, packed_in)
        elif target == "gpu":
            _wkv7_seq_d128_gpu(y_out, state_out, state_in, packed_in, ctx)
        else:
            raise Error("Unsupported target for wkv7_fused_seq_d128:", target)


@extensibility.register("wkv7_fused_step")
struct WKV7FusedStep:
    """v2.0 Fused O(1) single-token RNN decode WKV-7 kernel (`packed_in`: `[BH, 6, 64]` with precomputed `w_decay`)."""

    @staticmethod
    def execute[
        target: StaticString,
    ](
        y_out: OutputTensor[dtype=.float32, rank=2, ...],
        state_out: OutputTensor[dtype=.float32, rank=3, ...],
        state_in: InputTensor[dtype=.float32, rank=3, ...],
        packed_in: InputTensor[dtype=.float32, rank=3, ...],
        ctx: DeviceContext,
    ) raises:
        comptime if target == "cpu":
            _wkv7_step_cpu(y_out, state_out, state_in, packed_in)
        elif target == "gpu":
            _wkv7_step_gpu(y_out, state_out, state_in, packed_in, ctx)
        else:
            raise Error("Unsupported target for wkv7_fused_step:", target)
