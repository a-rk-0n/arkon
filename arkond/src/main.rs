//! Wave 11 — Stand 11.5: `arkond` Standalone Native `Rust + Portable C11 Q14.18` Micro-Daemon & CLI
//! (`< 15 MiB` Stripped Binary, `0` External Crates, `0` Python/PyTorch/JAX Dependencies, `< 25 ms` Cold Boot).

extern crate arkon;
mod arkdb_imprint;
mod arkond_cmd;
mod arkql_engine;
mod arktok02;
mod intfmt;
mod openset_accel;
mod rosa256;

use arkdb_imprint::{
    align64, bytes_to_hex, compute_arkhal_checksum64, extract_openai_chat_prompt, filter_arkdb_v3_causal_cone,
    is_ptr_aligned64, json_escape, json_extract_bool, json_extract_i64, json_extract_i64_array,
    json_extract_object_slice, json_extract_q18_decimal, json_extract_string, json_extract_string_array,
    normalize_branch_lineage, read_linux_vm_rss_kib, sha256_hex, write_arkhal_header_bytes,
    ArkImprintSummary, ArkdbV3Episode, ArkonMmapArena, RawFileMmap, Sha256Hasher,
    ARKHAL_DTYPE_FLOAT16, ARKHAL_KIND_ARKDB, ARKHAL_KIND_ARKPLUG, DEFAULT_ARENA_BUDGET_BYTES,
};
use rosa256::{
    casefold_bijective_vec, is_valid_utf8_rfc3629, AlphabetRosa256,
    CASEFOLD_TOTAL_BIJECTIVE_PAIRS,
};
use std::collections::VecDeque;
use std::env;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

// ============================================================================
// 1. `extern "C"` FFI Bindings to `libarkon_hal_q14_18.a` (`src/hal_q14_18.c`)
// ============================================================================

pub const ARKON_SKIP_DENSE: i32 = 0;
pub const ARKON_SKIP_RELU2_EXACT: i32 = 1;

pub const ARKON_STATE_OP_RESET: i32 = 0;
pub const ARKON_STATE_OP_EXPORT_Q18: i32 = 1;
pub const ARKON_STATE_OP_IMPORT_Q18: i32 = 2;
pub const ARKON_STATE_OP_SNAPSHOT_SAVE: i32 = 3;
pub const ARKON_STATE_OP_SNAPSHOT_ROLLBACK: i32 = 4;
pub const ARKON_STATE_OP_SHERMAN_MORRISON_UNREAD: i32 = 5;
pub const ARKON_STATE_OP_FREE: i32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArkonQ1418LayerParams {
    pub layer_idx: i32,
    pub is_l0: i32,
    pub d_model: i32,
    pub c_att: i32,
    pub n_head: i32,
    pub ffn_dim: i32,
    pub lora_rank_w: i32,
    pub lora_rank_a: i32,
    pub lora_rank_g: i32,
    pub lora_rank_v: i32,
    pub has_miss: i32,
    pub miss_rank: i32,

    pub ln1_w_q16: *const i32,
    pub ln1_b_q16: *const i32,
    pub ln2_w_q16: *const i32,
    pub ln2_b_q16: *const i32,

    pub x_r_q16: *const i32,
    pub x_w_q16: *const i32,
    pub x_k_q16: *const i32,
    pub x_v_q16: *const i32,
    pub x_a_q16: *const i32,
    pub x_g_q16: *const i32,
    pub ffn_x_k_q16: *const i32,

    pub w0_eff_q16: *const i32,
    pub a0_eff_q16: *const i32,
    pub slow_k_mult_q16: *const i32,
    pub k_k_q16: *const i32,
    pub k_a_q16: *const i32,
    pub r_k_q16: *const i32,
    pub ln_x_w_q16: *const i32,
    pub ln_x_b_q16: *const i32,
    pub v0_q16: *const i32,

    pub w_r_i8: *const i8,
    pub w_r_mult_q24: *const i64,
    pub w_r_rshift: *const i64,
    pub w_k_i8: *const i8,
    pub w_k_mult_q24: *const i64,
    pub w_k_rshift: *const i64,
    pub w_v_i8: *const i8,
    pub w_v_mult_q24: *const i64,
    pub w_v_rshift: *const i64,
    pub w_o_i8: *const i8,
    pub w_o_mult_q24: *const i64,
    pub w_o_rshift: *const i64,
    pub w_fk_i8: *const i8,
    pub w_fk_mult_q24: *const i64,
    pub w_fk_rshift: *const i64,
    pub w_fv_i8: *const i8,
    pub w_fv_mult_q24: *const i64,
    pub w_fv_rshift: *const i64,

    pub mb_r_hi_i8: *const i8,
    pub mb_r_lo_i8: *const i8,
    pub mb_r_mult_q24: *const i64,
    pub mb_r_rshift: *const i64,
    pub mb_k_hi_i8: *const i8,
    pub mb_k_lo_i8: *const i8,
    pub mb_k_mult_q24: *const i64,
    pub mb_k_rshift: *const i64,
    pub mb_v_hi_i8: *const i8,
    pub mb_v_lo_i8: *const i8,
    pub mb_v_mult_q24: *const i64,
    pub mb_v_rshift: *const i64,
    pub mb_o_hi_i8: *const i8,
    pub mb_o_lo_i8: *const i8,
    pub mb_o_mult_q24: *const i64,
    pub mb_o_rshift: *const i64,
    pub mb_fk_hi_i8: *const i8,
    pub mb_fk_lo_i8: *const i8,
    pub mb_fk_mult_q24: *const i64,
    pub mb_fk_rshift: *const i64,
    pub mb_fv_hi_i8: *const i8,
    pub mb_fv_lo_i8: *const i8,
    pub mb_fv_mult_q24: *const i64,
    pub mb_fv_rshift: *const i64,

    pub w1_hi_i8: *const i8,
    pub w1_lo_i8: *const i8,
    pub w1_mult_q24: *const i64,
    pub w1_rshift: *const i64,
    pub w2_hi_i8: *const i8,
    pub w2_lo_i8: *const i8,
    pub w2_mult_q24: *const i64,
    pub w2_rshift: *const i64,
    pub a1_hi_i8: *const i8,
    pub a1_lo_i8: *const i8,
    pub a1_mult_q24: *const i64,
    pub a1_rshift: *const i64,
    pub a2_hi_i8: *const i8,
    pub a2_lo_i8: *const i8,
    pub a2_mult_q24: *const i64,
    pub a2_rshift: *const i64,
    pub g1_hi_i8: *const i8,
    pub g1_lo_i8: *const i8,
    pub g1_mult_q24: *const i64,
    pub g1_rshift: *const i64,
    pub g2_hi_i8: *const i8,
    pub g2_lo_i8: *const i8,
    pub g2_mult_q24: *const i64,
    pub g2_rshift: *const i64,
    pub v1_hi_i8: *const i8,
    pub v1_lo_i8: *const i8,
    pub v1_mult_q24: *const i64,
    pub v1_rshift: *const i64,
    pub v2_hi_i8: *const i8,
    pub v2_lo_i8: *const i8,
    pub v2_mult_q24: *const i64,
    pub v2_rshift: *const i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ArkonHalQ1418Stats {
    pub active_ffn_rows: i32,
    pub total_ffn_rows: i32,
    pub skipped_ffn_rows: i32,
    pub bound_plug_rank: i32,
    pub bytes_read_wval: i64,
    pub step_count: i64,
}

extern "C" {
    fn arkon_inv_sqrt_q32_to_q24(v_in: i64) -> i64;
    fn arkon_exp_neg_q16_to_q24(u_in: i64) -> i64;
    fn arkon_sigmoid_q16(x: i64) -> i32;
    fn arkon_tanh_q16(x: i64) -> i32;
    fn arkon_softplus_q16(z: i64) -> i32;
    fn arkon_wkv7_decay_from_w_q24(w_q16: i32) -> i64;
    fn arkon_hal_bf16_u16_to_q16(in_bf16: *const u16, out_q16: *mut i32, n: usize);

    fn arkon_hal_load_base(layer_slot: i32, params: *const ArkonQ1418LayerParams) -> i32;
    fn arkon_hal_bind_adapter_mmap(
        layer_slot: i32,
        plug_rank: i32,
        plug_pfv_fp16_aligned64: *const u16,
        plug_gate_q16: i32,
    ) -> i32;
    fn arkon_hal_step_q14_18(
        layer_slot: i32,
        x_in_q16: *const i64,
        v_first_in_q16: *const i64,
        x_out_q16: *mut i64,
        v_first_out_q16: *mut i64,
        skip_mode: i32,
        stats_out: *mut ArkonHalQ1418Stats,
    ) -> i32;
    fn arkon_hal_state_op(
        op_code: i32,
        layer_slot: i32,
        buf_aligned64: *mut u8,
        buf_nbytes: usize,
    ) -> i32;
    fn arkon_hal_run_sequence_q14_18(
        layer_slots: *const i32,
        n_layers: i32,
        x0_q16_seq: *const i32,
        t_steps: i32,
        d_model: i32,
        c_att: i32,
        skip_mode: i32,
        x_final_out_q16: *mut i64,
        total_active_ffn_out: *mut i64,
        total_ffn_out: *mut i64,
    ) -> i32;
    fn arkon_hal_channelmix_relu2_q14_18(
        fk_q16: *const i64,
        ffn_dim: i32,
        d_model: i32,
        w_fv_i8: *const i8,
        w_fv_mult_q24: *const i64,
        w_fv_rshift: *const i64,
        skip_mode: i32,
        act_scratch: *mut i64,
        x_hi_scratch: *mut i8,
        x_lo_scratch: *mut i8,
        acc_hi_scratch: *mut i32,
        acc_lo_scratch: *mut i32,
        y_out_q16: *mut i64,
        active_rows_out: *mut i32,
    ) -> i32;
    fn arkon_hal_readout_logits_q14_18(
        x_last_q16: *const i64,
        d_model: i32,
        vocab_size: i32,
        ln_out_w_q16: *const i32,
        ln_out_b_q16: *const i32,
        head_i8: *const i8,
        head_mult_q24: *const i64,
        head_rshift: *const i64,
        ln_scratch_q16: *mut i64,
        x_hi_lo_scratch: *mut i8,
        acc_hi_lo_scratch: *mut i32,
        logits_out_q16: *mut i64,
    ) -> i32;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ArktpnActBlock32 {
    pub q: [i8; 32],
    pub neg_asum: i32,
    pub b_shift: i32,
    pub nonzero: u32,
}

impl Default for ArktpnActBlock32 {
    fn default() -> Self {
        Self {
            q: [0i8; 32],
            neg_asum: 0,
            b_shift: 7,
            nonzero: 0,
        }
    }
}

extern "C" {
    fn arktpn_kpad(k: usize) -> usize;
    fn arktpn_panel_stride(k: usize) -> usize;
    fn arktpn_simd_backend_code() -> i32;
    fn arktpn_decode_chunk_step_64_scalar_0mul(state64: *mut u8, codes64: *mut u8);
    fn arktpn_dp4_16rows_scalar_0mul(codes64: *const u8, q4: *const i8, acc16: *mut i32);
    fn arktpn_repack_from_i8(
        w_i8: *const i8,
        grp_scale_q16: *const i32,
        rows: usize,
        k: usize,
        out_panels: *mut u8,
    );
    fn arktpn_quantize_act_q16(
        x_q16: *const i64,
        k: usize,
        out_blocks: *mut ArktpnActBlock32,
    );
    fn arktpn_gemm_q16(
        panels: *const u8,
        rows: usize,
        k: usize,
        act_batch: *const ArktpnActBlock32,
        b_tokens: i32,
        skip_zero_blocks: i32,
        out_q16: *mut i64,
    ) -> i64;
    fn arktpn_reference_scalar_q16(
        w_i8: *const i8,
        grp_scale_q16: *const i32,
        rows: usize,
        k: usize,
        act_batch: *const ArktpnActBlock32,
        b_tokens: i32,
        out_q16: *mut i64,
    );
}

// ============================================================================
// 2. `64B`-Aligned Memory Buffer & Zero-Copy `ARKQ1418` Model Mmap Loader
// ============================================================================

struct Aligned64Buf {
    backing: Vec<u8>,
    offset: usize,
    len: usize,
}

impl Aligned64Buf {
    fn new_zeroed(len_bytes: usize) -> Self {
        let cap = len_bytes.max(64) + 64;
        let backing = vec![0u8; cap];
        let addr = backing.as_ptr() as usize;
        let offset = (64 - (addr % 64)) % 64;
        debug_assert_eq!((addr + offset) % 64, 0);
        Self {
            backing,
            offset,
            len: len_bytes,
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        unsafe { self.backing.as_ptr().add(self.offset) }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        unsafe { self.backing.as_mut_ptr().add(self.offset) }
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.backing[self.offset..self.offset + self.len]
    }
}

struct MountedQ1418Model {
    _mmap: RawFileMmap,
    pub layer_params: Vec<ArkonQ1418LayerParams>,
    pub layer_slots: Vec<i32>,
}

impl MountedQ1418Model {
    fn open_and_load(path: &Path, slot_base: i32) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed opening {}: {}", path.display(), e))?;
        let fsize = file
            .metadata()
            .map_err(|e| format!("Stat failed {}: {}", path.display(), e))?
            .len() as usize;
        if fsize < 64 {
            return Err("ARKQ1418 file smaller than 64 bytes".to_string());
        }
        let mmap = RawFileMmap::map_readonly(file, fsize, true)?;
        let raw = mmap.as_slice();
        if &raw[0..8] != b"ARKQ1418" {
            return Err("Invalid ARKQ1418 magic header".to_string());
        }
        let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let n_layers = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        let tbl_off = u64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]) as usize;
        if ver != 1 || n_layers == 0 || tbl_off + n_layers * 64 > fsize {
            return Err(format!("Invalid ARKQ1418 header ver={} n_layers={}", ver, n_layers));
        }

        let mut layer_params = Vec::with_capacity(n_layers);
        let mut layer_slots = Vec::with_capacity(n_layers);

        for l in 0..n_layers {
            let rec = &raw[tbl_off + l * 64..tbl_off + (l + 1) * 64];
            let rd_i32 = |o: usize| i32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]]);
            let layer_idx = rd_i32(0);
            let is_l0 = rd_i32(4);
            let d_model = rd_i32(8);
            let c_att = rd_i32(12);
            let n_head = rd_i32(16);
            let ffn_dim = rd_i32(20);
            let lora_rank_w = rd_i32(24);
            let lora_rank_a = rd_i32(28);
            let lora_rank_g = rd_i32(32);
            let lora_rank_v = rd_i32(36);
            let has_miss = rd_i32(40);
            let miss_rank = rd_i32(44);
            let data_off = u64::from_le_bytes([
                rec[48], rec[49], rec[50], rec[51], rec[52], rec[53], rec[54], rec[55],
            ]) as usize;
            let data_nb = u64::from_le_bytes([
                rec[56], rec[57], rec[58], rec[59], rec[60], rec[61], rec[62], rec[63],
            ]) as usize;

            if (data_off % 64) != 0 || data_off + data_nb > fsize {
                return Err(format!("Layer {} data slab out of bounds or unaligned", l));
            }

            let mut cur = data_off;
            let mut take = |nbytes: usize| -> Result<*const u8, String> {
                if cur + nbytes > data_off + data_nb {
                    return Err(format!("ARKQ1418 layer {} truncated at offset {}", l, cur));
                }
                let ptr = unsafe { raw.as_ptr().add(cur) };
                if !is_ptr_aligned64(ptr as usize) {
                    return Err(format!("Unaligned tensor pointer {:#x} in layer {}", ptr as usize, l));
                }
                cur = align64(cur + nbytes);
                Ok(ptr)
            };

            let dm = d_model as usize;
            let ca = c_att as usize;
            let ff = ffn_dim as usize;
            let mr = miss_rank.max(64) as usize;
            let rw = lora_rank_w as usize;
            let ra = lora_rank_a as usize;
            let rg = lora_rank_g as usize;
            let rv = lora_rank_v as usize;

            let ln1_w_q16 = take(dm * 4)? as *const i32;
            let ln1_b_q16 = take(dm * 4)? as *const i32;
            let ln2_w_q16 = take(dm * 4)? as *const i32;
            let ln2_b_q16 = take(dm * 4)? as *const i32;

            let x_r_q16 = take(dm * 4)? as *const i32;
            let x_w_q16 = take(dm * 4)? as *const i32;
            let x_k_q16 = take(dm * 4)? as *const i32;
            let x_v_q16 = take(dm * 4)? as *const i32;
            let x_a_q16 = take(dm * 4)? as *const i32;
            let x_g_q16 = take(dm * 4)? as *const i32;
            let ffn_x_k_q16 = take(dm * 4)? as *const i32;

            let w0_eff_q16 = take(ca * 4)? as *const i32;
            let a0_eff_q16 = take(ca * 4)? as *const i32;
            let slow_k_mult_q16 = take(ca * 4)? as *const i32;
            let k_k_q16 = take(ca * 4)? as *const i32;
            let k_a_q16 = take(ca * 4)? as *const i32;
            let r_k_q16 = take(ca * 4)? as *const i32;
            let ln_x_w_q16 = take(ca * 4)? as *const i32;
            let ln_x_b_q16 = take(ca * 4)? as *const i32;
            let v0_q16 = take(ca * 4)? as *const i32;

            let w_r_i8 = take(dm * ca)? as *const i8;
            let w_r_mult_q24 = take(ca * 8)? as *const i64;
            let w_r_rshift = take(ca * 8)? as *const i64;

            let w_k_i8 = take(dm * ca)? as *const i8;
            let w_k_mult_q24 = take(ca * 8)? as *const i64;
            let w_k_rshift = take(ca * 8)? as *const i64;

            let w_v_i8 = take(dm * ca)? as *const i8;
            let w_v_mult_q24 = take(ca * 8)? as *const i64;
            let w_v_rshift = take(ca * 8)? as *const i64;

            let w_o_i8 = take(ca * dm)? as *const i8;
            let w_o_mult_q24 = take(dm * 8)? as *const i64;
            let w_o_rshift = take(dm * 8)? as *const i64;

            let w_fk_i8 = take(dm * ff)? as *const i8;
            let w_fk_mult_q24 = take(ff * 8)? as *const i64;
            let w_fk_rshift = take(ff * 8)? as *const i64;

            let w_fv_i8 = take(ff * dm)? as *const i8;
            let w_fv_mult_q24 = take(dm * 8)? as *const i64;
            let w_fv_rshift = take(dm * 8)? as *const i64;

            let mb_r_hi_i8 = take(mr * ca)? as *const i8;
            let mb_r_lo_i8 = take(mr * ca)? as *const i8;
            let mb_r_mult_q24 = take(ca * 8)? as *const i64;
            let mb_r_rshift = take(ca * 8)? as *const i64;

            let mb_k_hi_i8 = take(mr * ca)? as *const i8;
            let mb_k_lo_i8 = take(mr * ca)? as *const i8;
            let mb_k_mult_q24 = take(ca * 8)? as *const i64;
            let mb_k_rshift = take(ca * 8)? as *const i64;

            let mb_v_hi_i8 = take(mr * ca)? as *const i8;
            let mb_v_lo_i8 = take(mr * ca)? as *const i8;
            let mb_v_mult_q24 = take(ca * 8)? as *const i64;
            let mb_v_rshift = take(ca * 8)? as *const i64;

            let mb_o_hi_i8 = take(mr * dm)? as *const i8;
            let mb_o_lo_i8 = take(mr * dm)? as *const i8;
            let mb_o_mult_q24 = take(dm * 8)? as *const i64;
            let mb_o_rshift = take(dm * 8)? as *const i64;

            let mb_fk_hi_i8 = take(mr * ff)? as *const i8;
            let mb_fk_lo_i8 = take(mr * ff)? as *const i8;
            let mb_fk_mult_q24 = take(ff * 8)? as *const i64;
            let mb_fk_rshift = take(ff * 8)? as *const i64;

            let mb_fv_hi_i8 = take(mr * dm)? as *const i8;
            let mb_fv_lo_i8 = take(mr * dm)? as *const i8;
            let mb_fv_mult_q24 = take(dm * 8)? as *const i64;
            let mb_fv_rshift = take(dm * 8)? as *const i64;

            let w1_hi_i8 = take(dm * rw)? as *const i8;
            let w1_lo_i8 = take(dm * rw)? as *const i8;
            let w1_mult_q24 = take(rw * 8)? as *const i64;
            let w1_rshift = take(rw * 8)? as *const i64;

            let w2_hi_i8 = take(rw * ca)? as *const i8;
            let w2_lo_i8 = take(rw * ca)? as *const i8;
            let w2_mult_q24 = take(ca * 8)? as *const i64;
            let w2_rshift = take(ca * 8)? as *const i64;

            let a1_hi_i8 = take(dm * ra)? as *const i8;
            let a1_lo_i8 = take(dm * ra)? as *const i8;
            let a1_mult_q24 = take(ra * 8)? as *const i64;
            let a1_rshift = take(ra * 8)? as *const i64;

            let a2_hi_i8 = take(ra * ca)? as *const i8;
            let a2_lo_i8 = take(ra * ca)? as *const i8;
            let a2_mult_q24 = take(ca * 8)? as *const i64;
            let a2_rshift = take(ca * 8)? as *const i64;

            let g1_hi_i8 = take(dm * rg)? as *const i8;
            let g1_lo_i8 = take(dm * rg)? as *const i8;
            let g1_mult_q24 = take(rg * 8)? as *const i64;
            let g1_rshift = take(rg * 8)? as *const i64;

            let g2_hi_i8 = take(rg * ca)? as *const i8;
            let g2_lo_i8 = take(rg * ca)? as *const i8;
            let g2_mult_q24 = take(ca * 8)? as *const i64;
            let g2_rshift = take(ca * 8)? as *const i64;

            let v1_hi_i8 = take(dm * rv)? as *const i8;
            let v1_lo_i8 = take(dm * rv)? as *const i8;
            let v1_mult_q24 = take(rv * 8)? as *const i64;
            let v1_rshift = take(rv * 8)? as *const i64;

            let v2_hi_i8 = take(rv * ca)? as *const i8;
            let v2_lo_i8 = take(rv * ca)? as *const i8;
            let v2_mult_q24 = take(ca * 8)? as *const i64;
            let v2_rshift = take(ca * 8)? as *const i64;

            let params = ArkonQ1418LayerParams {
                layer_idx,
                is_l0,
                d_model,
                c_att,
                n_head,
                ffn_dim,
                lora_rank_w,
                lora_rank_a,
                lora_rank_g,
                lora_rank_v,
                has_miss,
                miss_rank,
                ln1_w_q16,
                ln1_b_q16,
                ln2_w_q16,
                ln2_b_q16,
                x_r_q16,
                x_w_q16,
                x_k_q16,
                x_v_q16,
                x_a_q16,
                x_g_q16,
                ffn_x_k_q16,
                w0_eff_q16,
                a0_eff_q16,
                slow_k_mult_q16,
                k_k_q16,
                k_a_q16,
                r_k_q16,
                ln_x_w_q16,
                ln_x_b_q16,
                v0_q16,
                w_r_i8,
                w_r_mult_q24,
                w_r_rshift,
                w_k_i8,
                w_k_mult_q24,
                w_k_rshift,
                w_v_i8,
                w_v_mult_q24,
                w_v_rshift,
                w_o_i8,
                w_o_mult_q24,
                w_o_rshift,
                w_fk_i8,
                w_fk_mult_q24,
                w_fk_rshift,
                w_fv_i8,
                w_fv_mult_q24,
                w_fv_rshift,
                mb_r_hi_i8,
                mb_r_lo_i8,
                mb_r_mult_q24,
                mb_r_rshift,
                mb_k_hi_i8,
                mb_k_lo_i8,
                mb_k_mult_q24,
                mb_k_rshift,
                mb_v_hi_i8,
                mb_v_lo_i8,
                mb_v_mult_q24,
                mb_v_rshift,
                mb_o_hi_i8,
                mb_o_lo_i8,
                mb_o_mult_q24,
                mb_o_rshift,
                mb_fk_hi_i8,
                mb_fk_lo_i8,
                mb_fk_mult_q24,
                mb_fk_rshift,
                mb_fv_hi_i8,
                mb_fv_lo_i8,
                mb_fv_mult_q24,
                mb_fv_rshift,
                w1_hi_i8,
                w1_lo_i8,
                w1_mult_q24,
                w1_rshift,
                w2_hi_i8,
                w2_lo_i8,
                w2_mult_q24,
                w2_rshift,
                a1_hi_i8,
                a1_lo_i8,
                a1_mult_q24,
                a1_rshift,
                a2_hi_i8,
                a2_lo_i8,
                a2_mult_q24,
                a2_rshift,
                g1_hi_i8,
                g1_lo_i8,
                g1_mult_q24,
                g1_rshift,
                g2_hi_i8,
                g2_lo_i8,
                g2_mult_q24,
                g2_rshift,
                v1_hi_i8,
                v1_lo_i8,
                v1_mult_q24,
                v1_rshift,
                v2_hi_i8,
                v2_lo_i8,
                v2_mult_q24,
                v2_rshift,
            };

            let slot_id = slot_base + (l as i32);
            let rc = unsafe { arkon_hal_load_base(slot_id, &params) };
            if rc != 0 {
                return Err(format!("arkon_hal_load_base(slot={}) failed with rc={}", slot_id, rc));
            }
            layer_params.push(params);
            layer_slots.push(slot_id);
        }

        Ok(Self {
            _mmap: mmap,
            layer_params,
            layer_slots,
        })
    }
}

impl Drop for MountedQ1418Model {
    fn drop(&mut self) {
        for &slot_id in &self.layer_slots {
            unsafe {
                let _ = arkon_hal_state_op(ARKON_STATE_OP_FREE, slot_id, std::ptr::null_mut(), 0);
            }
        }
    }
}

fn load_arkt_tokens_q16(path: &Path) -> Result<(usize, usize, Vec<i32>), String> {
    let raw = fs::read(path).map_err(|e| format!("Failed reading {}: {}", path.display(), e))?;
    if raw.len() < 64 || &raw[0..8] != b"ARKT0001" {
        return Err("Invalid ARKT0001 header".to_string());
    }
    let t_steps = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let d_model = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
    let dtype_code = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
    let pay_off = u64::from_le_bytes([
        raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
    ]) as usize;
    let count = t_steps * d_model;

    if dtype_code == 1 {
        let need = count * 4;
        if pay_off + need > raw.len() {
            return Err("Truncated ARKT0001 int32 payload".to_string());
        }
        let mut out = vec![0i32; count];
        for i in 0..count {
            let o = pay_off + i * 4;
            out[i] = i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        }
        Ok((t_steps, d_model, out))
    } else if dtype_code == 2 {
        let need = count * 2;
        if pay_off + need > raw.len() {
            return Err("Truncated ARKT0001 bf16_u16 payload".to_string());
        }
        let mut u16_vec = vec![0u16; count];
        for i in 0..count {
            let o = pay_off + i * 2;
            u16_vec[i] = u16::from_le_bytes([raw[o], raw[o + 1]]);
        }
        let mut out = vec![0i32; count];
        unsafe {
            arkon_hal_bf16_u16_to_q16(u16_vec.as_ptr(), out.as_mut_ptr(), count);
        }
        Ok((t_steps, d_model, out))
    } else {
        Err(format!("Unsupported ARKT0001 dtype_code={}", dtype_code))
    }
}

// ============================================================================
// 3. CLI Benchmarks: `--self-test`, `--bench-q14-18`, `--bench-zeroskip`,
//    `--bench-mmap`, `--bench-rosa`
// ============================================================================

fn cmd_self_test() -> Result<(), String> {
    let t0 = Instant::now();

    // 1. Verify C11 Q14.18 fixed-point LUT & transcendental invariants (`0` floats!)
    let e0 = unsafe { arkon_exp_neg_q16_to_q24(0) };
    let sig0 = unsafe { arkon_sigmoid_q16(0) };
    let tanh0 = unsafe { arkon_tanh_q16(0) };
    let sp0 = unsafe { arkon_softplus_q16(0) };
    let isqrt1 = unsafe { arkon_inv_sqrt_q32_to_q24(1i64 << 32) };
    let dec_cap = unsafe { arkon_wkv7_decay_from_w_q24(0) };
    if e0 != 16_777_216 || sig0 != 32_768 || tanh0 != 0 || isqrt1 != 16_777_216 {
        return Err(format!(
            "Transcendental fixed-point invariant failed: e0={} sig0={} tanh0={} isqrt1={}",
            e0, sig0, tanh0, isqrt1
        ));
    }
    if sp0 < 45_420 || sp0 > 45_432 || dec_cap < 8_582_250 {
        return Err(format!("Softplus/decay invariant out of expected Q16/Q24 band: sp0={} dec={}", sp0, dec_cap));
    }

    // 2. Verify FIPS 180-4 SHA-256 on NIST vector `"abc"`
    let sha_abc = sha256_hex(b"abc");
    if sha_abc != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
        return Err(format!("SHA-256 NIST test vector mismatch: {}", sha_abc));
    }

    // 3. Verify 929-pair casefold bijection + RFC-3629 UTF-8 + Alphabet-ROSA 256 burst draft
    if CASEFOLD_TOTAL_BIJECTIVE_PAIRS != 929 {
        return Err("Expected exact 929 bijective casefold pairs".to_string());
    }
    let sample_multilingual = "Systems::StateCheckpoint85 ҚалдықЖурнал85 ÄÖÜ ẞ İ Ω K 𝕏_Ledger";
    let folded = casefold_bijective_vec(sample_multilingual.as_bytes());
    if folded.len() != sample_multilingual.len() || !is_valid_utf8_rfc3629(&folded) {
        return Err("929-pair casefold violated 1:1 byte-length bijection or RFC-3629 UTF-8".to_string());
    }

    let mut rosa = AlphabetRosa256::with_capacity(1024);
    rosa.ingest_scope(
        "StateLedgerModule85",
        "ledger::commit_entry(\"journal_idx\", \"VerifiedBatch85_Қалдық\");\n".as_bytes(),
    );
    let draft = rosa.draft_burst("ledger::commit_entry(\"journal_idx\", \"".as_bytes(), 16, None);
    if draft.predicted_bytes.is_empty() || !draft.valid_utf8 {
        return Err("Alphabet-ROSA 256 self-test burst draft failed".to_string());
    }

    // 4. Verify `.arkdb v3` 4D Causal Spacetime Light-Cone Gate (0% future/fork leak)
    let episodes = vec![
        ArkdbV3Episode {
            episode_id: "ep_root_v1".to_string(),
            arkdb_slot_id: "db0".to_string(),
            tau_wall_ms: 100,
            branch_lineage: normalize_branch_lineage("main"),
            s_rev: 1,
            lineage_key: "schema_a".to_string(),
        },
        ArkdbV3Episode {
            episode_id: "ep_root_v2".to_string(),
            arkdb_slot_id: "db1".to_string(),
            tau_wall_ms: 200,
            branch_lineage: normalize_branch_lineage("main"),
            s_rev: 2,
            lineage_key: "schema_a".to_string(),
        },
        ArkdbV3Episode {
            episode_id: "ep_future_leak".to_string(),
            arkdb_slot_id: "db2".to_string(),
            tau_wall_ms: 900,
            branch_lineage: normalize_branch_lineage("main"),
            s_rev: 3,
            lineage_key: "schema_a".to_string(),
        },
        ArkdbV3Episode {
            episode_id: "ep_sibling_fork".to_string(),
            arkdb_slot_id: "db3".to_string(),
            tau_wall_ms: 150,
            branch_lineage: normalize_branch_lineage("main/branch_B"),
            s_rev: 5,
            lineage_key: "schema_b".to_string(),
        },
    ];
    let cone = filter_arkdb_v3_causal_cone(&episodes, 300, "main/branch_A");
    if cone.len() != 1 || cone[0].episode_id != "ep_root_v2" {
        return Err("Causal light-cone v3 filter failed future/sibling/CRDT invariant".to_string());
    }

    // 4. Verify `ARKTPN01` 16-row Base-3 ternary panel GEMM `0 LSB` exactness (`M=1 == M=4 == Scalar`)
    {
        let r_chk = 32usize;
        let k_chk = 128usize;
        let kp = unsafe { arktpn_kpad(k_chk) };
        let nblk = kp / 32;
        let ngrp = kp / 128;
        let pstr = unsafe { arktpn_panel_stride(k_chk) };
        let npan = (r_chk + 15) / 16;
        let mut w_i8 = vec![0i8; r_chk * k_chk];
        for i in 0..w_i8.len() {
            w_i8[i] = ((i * 17 + 5) % 3) as i8 - 1;
        }
        let g_sc = vec![16384i32; ngrp * r_chk];
        let mut panels = Aligned64Buf::new_zeroed(npan * pstr);
        unsafe {
            arktpn_repack_from_i8(w_i8.as_ptr(), g_sc.as_ptr(), r_chk, k_chk, panels.as_mut_ptr());
        }
        let mut x_q16 = vec![0i64; 4 * k_chk];
        for t in 0..4 {
            for j in 0..32 {
                x_q16[t * k_chk + j] = ((t * 31 + j * 13) as i64 - 40) * 2048;
            }
        }
        let mut ab = vec![ArktpnActBlock32::default(); 4 * nblk];
        for t in 0..4 {
            unsafe {
                arktpn_quantize_act_q16(x_q16[t * k_chk..].as_ptr(), k_chk, ab[t * nblk..].as_mut_ptr());
            }
        }
        let mut out_ref = vec![0i64; 4 * r_chk];
        let mut out_pan = vec![0i64; 4 * r_chk];
        unsafe {
            arktpn_reference_scalar_q16(w_i8.as_ptr(), g_sc.as_ptr(), r_chk, k_chk, ab.as_ptr(), 4, out_ref.as_mut_ptr());
            let _ = arktpn_gemm_q16(panels.as_ptr(), r_chk, k_chk, ab.as_ptr(), 4, 1, out_pan.as_mut_ptr());
        }
        if out_ref != out_pan {
            return Err("ARKTPN01 16-row Base-3 panel self-test failed 0-LSB parity".to_string());
        }
        // Also verify standalone `0-MUL` 64-bit SWAR Base-3 decoder & 16-row dot-product kernel (`--gc-sections` anchor + 0-LSB check)
        let mut st64 = Aligned64Buf::new_zeroed(64);
        let mut cd64 = Aligned64Buf::new_zeroed(64);
        st64.as_mut_ptr().wrapping_add(0);
        let p_sl = panels.as_slice();
        let st_sl = unsafe { std::slice::from_raw_parts_mut(st64.as_mut_ptr(), 64) };
        st_sl.copy_from_slice(&p_sl[0..64]);
        let q4_chk: [i8; 4] = [-127, 0, 73, 127];
        let mut acc_0mul = [0i32; 16];
        unsafe {
            arktpn_decode_chunk_step_64_scalar_0mul(st64.as_mut_ptr(), cd64.as_mut_ptr());
            arktpn_dp4_16rows_scalar_0mul(cd64.as_ptr(), q4_chk.as_ptr(), acc_0mul.as_mut_ptr());
        }
        let cd_sl = cd64.as_slice();
        for r in 0..16 {
            let exp = (cd_sl[r * 4] as i32) * (q4_chk[0] as i32)
                + (cd_sl[r * 4 + 1] as i32) * (q4_chk[1] as i32)
                + (cd_sl[r * 4 + 2] as i32) * (q4_chk[2] as i32)
                + (cd_sl[r * 4 + 3] as i32) * (q4_chk[3] as i32);
            if acc_0mul[r] != exp {
                return Err("ARKTPN01 0-MUL scalar kernel failed 0-LSB check".to_string());
            }
        }
    }

    // 5. Verify OpenAI `/v1/chat/completions` multi-role `messages[]` parser (`last role=user`, escaped braces)
    {
        let body_multi = "{\"model\":\"arkon\",\"messages\":[{\"role\":\"system\",\"content\":\"Sys {ignore} [x]\"},{\"role\":\"user\",\"content\":\"First Q\"},{\"role\":\"assistant\",\"content\":\"First A\"},{\"role\":\"user\",\"content\":\"Final User Question 74918\"}]}";
        if extract_openai_chat_prompt(body_multi).as_deref() != Some("Final User Question 74918") {
            return Err("extract_openai_chat_prompt failed to pick last user message".to_string());
        }
        let body_legacy = "{\"prompt\":\"Legacy Prompt\"}";
        if extract_openai_chat_prompt(body_legacy).as_deref() != Some("Legacy Prompt") {
            return Err("extract_openai_chat_prompt failed legacy prompt fallback".to_string());
        }
    }

    let elapsed_ms = intfmt::ms3(t0.elapsed().as_micros() as u64);
    println!(
        "{{\"status\":\"ok\",\"mode\":\"self_test\",\"casefold_pairs\":{},\"rosa_draft_bytes\":{},\"sha256_nist_ok\":true,\"causal_cone_ok\":true,\"elapsed_ms\":{:.3}}}",
        CASEFOLD_TOTAL_BIJECTIVE_PAIRS,
        draft.predicted_bytes.len(),
        elapsed_ms
    );
    Ok(())
}

fn cmd_bench_q14_18(
    weights_path: &Path,
    tokens_path: &Path,
    skip_mode: i32,
    out_json: Option<&Path>,
    out_state: Option<&Path>,
    out_x: Option<&Path>,
) -> Result<(), String> {
    let t_load0 = Instant::now();
    let model = MountedQ1418Model::open_and_load(weights_path, 0)?;
    let (t_steps, d_model, x0_q16) = load_arkt_tokens_q16(tokens_path)?;
    let load_ms = intfmt::ms3(t_load0.elapsed().as_micros() as u64);

    let n_layers = model.layer_params.len();
    let d_m0 = model.layer_params[0].d_model as usize;
    let c_att = model.layer_params[0].c_att;
    let n_head = model.layer_params[0].n_head as usize;
    if d_model != d_m0 {
        return Err(format!("Token d_model={} != layer d_model={}", d_model, d_m0));
    }

    let mut x_out = vec![0i64; t_steps * d_model];
    let mut active_ffn: i64 = 0;
    let mut total_ffn: i64 = 0;

    let t_run0 = Instant::now();
    let rc = unsafe {
        arkon_hal_run_sequence_q14_18(
            model.layer_slots.as_ptr(),
            n_layers as i32,
            x0_q16.as_ptr(),
            t_steps as i32,
            d_model as i32,
            c_att,
            skip_mode,
            x_out.as_mut_ptr(),
            &mut active_ffn,
            &mut total_ffn,
        )
    };
    let run_us = (t_run0.elapsed().as_micros() as u64).max(1);
    let run_ms = intfmt::ms3(run_us);
    if rc != 0 {
        return Err(format!("arkon_hal_run_sequence_q14_18 failed with rc={}", rc));
    }

    let state_elems_per_layer = n_head * 64 * 64;
    let state_bytes_per_layer = state_elems_per_layer * 4;
    let mut all_states_bytes = Vec::with_capacity(n_layers * state_bytes_per_layer);
    let mut per_layer_sha256 = Vec::with_capacity(n_layers);

    for &slot_id in &model.layer_slots {
        let mut s_buf = Aligned64Buf::new_zeroed(state_bytes_per_layer);
        let rc_e = unsafe {
            arkon_hal_state_op(
                ARKON_STATE_OP_EXPORT_Q18,
                slot_id,
                s_buf.as_mut_ptr(),
                state_bytes_per_layer,
            )
        };
        if rc_e != 0 {
            return Err(format!("EXPORT_Q18 failed on slot {} with rc={}", slot_id, rc_e));
        }
        per_layer_sha256.push(sha256_hex(s_buf.as_slice()));
        all_states_bytes.extend_from_slice(s_buf.as_slice());
    }

    let all_states_sha256 = sha256_hex(&all_states_bytes);
    let last_layer_sha256 = per_layer_sha256.last().cloned().unwrap_or_default();

    let mut x_hasher = Sha256Hasher::new();
    let mut x_raw_bytes = Vec::with_capacity(if out_x.is_some() { x_out.len() * 8 } else { 0 });
    for &v in &x_out {
        let b8 = v.to_le_bytes();
        x_hasher.update(&b8);
        if out_x.is_some() {
            x_raw_bytes.extend_from_slice(&b8);
        }
    }
    let x_out_sha256 = x_hasher.finalize_hex();

    if let Some(sp) = out_state {
        fs::write(sp, &all_states_bytes)
            .map_err(|e| format!("Failed writing {}: {}", sp.display(), e))?;
    }
    if let Some(xp) = out_x {
        fs::write(xp, &x_raw_bytes)
            .map_err(|e| format!("Failed writing {}: {}", xp.display(), e))?;
    }

    let tok_per_s = intfmt::scaled((t_steps as u128) * 1_000_000, run_us as u128, 2);
    let sparsity_pct = if total_ffn > 0 {
        intfmt::pct4((total_ffn - active_ffn).max(0) as u64, total_ffn as u64)
    } else {
        intfmt::Fixed::from("0.0000".to_string())
    };
    let per_layer_json = per_layer_sha256
        .iter()
        .map(|h| format!("\"{}\"", h))
        .collect::<Vec<_>>()
        .join(",");

    let report = format!(
        "{{\"status\":\"ok\",\"mode\":\"bench_q14_18\",\"n_layers\":{},\"t_steps\":{},\"d_model\":{},\"c_att\":{},\"n_head\":{},\"skip_mode\":{},\"load_mmap_ms\":{:.3},\"run_ms\":{:.3},\"tok_per_s\":{:.2},\"ffn_sparsity_pct\":{:.4},\"active_ffn_rows_total\":{},\"total_ffn_rows_total\":{},\"sha256_all_states_q18\":\"{}\",\"sha256_last_layer_state_q18\":\"{}\",\"per_layer_sha256\":[{}],\"sha256_x_out_q16\":\"{}\",\"total_state_bits\":{}}}",
        n_layers,
        t_steps,
        d_model,
        c_att,
        n_head,
        skip_mode,
        load_ms,
        run_ms,
        tok_per_s,
        sparsity_pct,
        active_ffn,
        total_ffn,
        all_states_sha256,
        last_layer_sha256,
        per_layer_json,
        x_out_sha256,
        all_states_bytes.len() * 8
    );

    if let Some(jp) = out_json {
        fs::write(jp, &report).map_err(|e| format!("Failed writing {}: {}", jp.display(), e))?;
    }
    println!("{}", report);
    Ok(())
}

fn cmd_bench_zeroskip(
    cm_path: &Path,
    iters: usize,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let file = File::open(cm_path).map_err(|e| format!("Failed opening {}: {}", cm_path.display(), e))?;
    let fsize = file
        .metadata()
        .map_err(|e| format!("Stat error {}: {}", cm_path.display(), e))?
        .len() as usize;
    if fsize < 64 {
        return Err("ARKCM001 file too small".to_string());
    }
    let mmap = RawFileMmap::map_readonly(file, fsize, true)?;
    let raw = mmap.as_slice();
    if &raw[0..8] != b"ARKCM001" {
        return Err("Invalid ARKCM001 magic".to_string());
    }
    let n_ring = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let d_model = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
    let ffn_dim = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;
    let n_steps = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]) as usize;
    let pay_off = u64::from_le_bytes([
        raw[32], raw[33], raw[34], raw[35], raw[36], raw[37], raw[38], raw[39],
    ]) as usize;

    let mut cur = pay_off;
    let mut take = |nb: usize| -> Result<*const u8, String> {
        if cur + nb > fsize {
            return Err("ARKCM001 payload truncated".to_string());
        }
        let p = unsafe { raw.as_ptr().add(cur) };
        if !is_ptr_aligned64(p as usize) {
            return Err("Unaligned pointer in ARKCM001".to_string());
        }
        cur = align64(cur + nb);
        Ok(p)
    };

    let fk_seq_ptr = take(n_steps * ffn_dim * 8)? as *const i64;
    let mut ring_w: Vec<(*const i8, *const i64, *const i64)> = Vec::with_capacity(n_ring);
    for _ in 0..n_ring {
        let wi8 = take(ffn_dim * d_model)? as *const i8;
        let wm = take(d_model * 8)? as *const i64;
        let wr = take(d_model * 8)? as *const i64;
        ring_w.push((wi8, wm, wr));
    }

    let total_calls = iters.max(n_steps);
    let mut act_sc = vec![0i64; ffn_dim];
    let mut xhi_sc = vec![0i8; ffn_dim];
    let mut xlo_sc = vec![0i8; ffn_dim];
    let mut achi_sc = vec![0i32; d_model];
    let mut aclo_sc = vec![0i32; d_model];

    let mut out_dense = vec![0i64; total_calls * d_model];
    let mut out_skip = vec![0i64; total_calls * d_model];

    // Warmup 2 calls to fault mmap PTEs cleanly
    for w_i in 0..2.min(total_calls) {
        let fk_p = unsafe { fk_seq_ptr.add((w_i % n_steps) * ffn_dim) };
        let (wi8, wm, wr) = ring_w[w_i % n_ring];
        let mut dummy_act: i32 = 0;
        unsafe {
            let _ = arkon_hal_channelmix_relu2_q14_18(
                fk_p,
                ffn_dim as i32,
                d_model as i32,
                wi8,
                wm,
                wr,
                ARKON_SKIP_DENSE,
                act_sc.as_mut_ptr(),
                xhi_sc.as_mut_ptr(),
                xlo_sc.as_mut_ptr(),
                achi_sc.as_mut_ptr(),
                aclo_sc.as_mut_ptr(),
                out_dense.as_mut_ptr(),
                &mut dummy_act,
            );
        }
    }

    let t_d0 = Instant::now();
    for c_i in 0..total_calls {
        let fk_p = unsafe { fk_seq_ptr.add((c_i % n_steps) * ffn_dim) };
        let (wi8, wm, wr) = ring_w[c_i % n_ring];
        let mut act_r: i32 = 0;
        let rc = unsafe {
            arkon_hal_channelmix_relu2_q14_18(
                fk_p,
                ffn_dim as i32,
                d_model as i32,
                wi8,
                wm,
                wr,
                ARKON_SKIP_DENSE,
                act_sc.as_mut_ptr(),
                xhi_sc.as_mut_ptr(),
                xlo_sc.as_mut_ptr(),
                achi_sc.as_mut_ptr(),
                aclo_sc.as_mut_ptr(),
                out_dense.as_mut_ptr().add(c_i * d_model),
                &mut act_r,
            )
        };
        if rc != 0 {
            return Err(format!("Dense channelmix failed rc={}", rc));
        }
    }
    let dense_total_ns = (t_d0.elapsed().as_nanos() as u128).max(1);

    let mut sum_active_rows: u64 = 0;
    let t_s0 = Instant::now();
    for c_i in 0..total_calls {
        let fk_p = unsafe { fk_seq_ptr.add((c_i % n_steps) * ffn_dim) };
        let (wi8, wm, wr) = ring_w[c_i % n_ring];
        let mut act_r: i32 = 0;
        let rc = unsafe {
            arkon_hal_channelmix_relu2_q14_18(
                fk_p,
                ffn_dim as i32,
                d_model as i32,
                wi8,
                wm,
                wr,
                ARKON_SKIP_RELU2_EXACT,
                act_sc.as_mut_ptr(),
                xhi_sc.as_mut_ptr(),
                xlo_sc.as_mut_ptr(),
                achi_sc.as_mut_ptr(),
                aclo_sc.as_mut_ptr(),
                out_skip.as_mut_ptr().add(c_i * d_model),
                &mut act_r,
            )
        };
        if rc != 0 {
            return Err(format!("Zero-skip channelmix failed rc={}", rc));
        }
        sum_active_rows += act_r as u64;
    }
    let skip_total_ns = (t_s0.elapsed().as_nanos() as u128).max(1);

    let mut max_abs_diff: i64 = 0;
    let mut diff_bits: u64 = 0;
    let mut h_dense = Sha256Hasher::new();
    let mut h_skip = Sha256Hasher::new();
    for i in 0..out_dense.len() {
        let a = out_dense[i];
        let b = out_skip[i];
        let df = (a - b).abs();
        if df > max_abs_diff {
            max_abs_diff = df;
        }
        diff_bits += ((a ^ b) as u64).count_ones() as u64;
        h_dense.update(&a.to_le_bytes());
        h_skip.update(&b.to_le_bytes());
    }
    let sha_dense = h_dense.finalize_hex();
    let sha_skip = h_skip.finalize_hex();

    let calls_u128 = (total_calls.max(1)) as u128;
    let dense_ms_per_layer = intfmt::scaled(dense_total_ns, calls_u128 * 1_000_000, 4);
    let skip_ms_per_layer = intfmt::scaled(skip_total_ns, calls_u128 * 1_000_000, 4);
    let speedup_x = intfmt::scaled(dense_total_ns, skip_total_ns, 4);
    let total_rows_all = (total_calls as u64) * (ffn_dim as u64);
    let sparsity_pct = intfmt::pct4(total_rows_all.saturating_sub(sum_active_rows), total_rows_all.max(1));
    let mean_active_rows = intfmt::ratio2(sum_active_rows, total_calls.max(1) as u64);
    let dense_bytes_per_layer_mib = intfmt::mib3((ffn_dim as u64).saturating_mul(d_model as u64));
    let skip_bytes_per_layer_mib = intfmt::scaled((sum_active_rows as u128) * (d_model as u128), calls_u128 * 1024 * 1024, 3);

    let report = format!(
        "{{\"status\":\"ok\",\"mode\":\"bench_zeroskip\",\"n_ring_layers\":{},\"ring_buffer_mib\":{:.2},\"d_model\":{},\"ffn_dim\":{},\"calls\":{},\"dense_ms_per_layer\":{:.4},\"relu2_zeroskip_ms_per_layer\":{:.4},\"speedup_x\":{:.4},\"mean_active_rows\":{:.2},\"mean_sparsity_pct\":{:.4},\"dense_wval_read_mib_per_layer\":{:.3},\"zeroskip_wval_read_mib_per_layer\":{:.3},\"max_abs_diff\":{},\"differing_bits\":{},\"sha256_dense\":\"{}\",\"sha256_zeroskip\":\"{}\",\"bit_exact_match\":{}}}",
        n_ring,
        intfmt::mib2((n_ring as u64).saturating_mul(ffn_dim as u64).saturating_mul(d_model as u64)),
        d_model,
        ffn_dim,
        total_calls,
        dense_ms_per_layer,
        skip_ms_per_layer,
        speedup_x,
        mean_active_rows,
        sparsity_pct,
        dense_bytes_per_layer_mib,
        skip_bytes_per_layer_mib,
        max_abs_diff,
        diff_bits,
        sha_dense,
        sha_skip,
        if max_abs_diff == 0 && diff_bits == 0 && sha_dense == sha_skip { "true" } else { "false" }
    );

    if let Some(jp) = out_json {
        fs::write(jp, &report).map_err(|e| format!("Write failed {}: {}", jp.display(), e))?;
    }
    println!("{}", report);
    Ok(())
}


fn cmd_bench_mmap(
    dir: &Path,
    n_swaps: usize,
    arena_mib: usize,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let budget = arena_mib * 1024 * 1024;
    let mut arena = ArkonMmapArena::new(budget, 2, 1);
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("Failed listing {}: {}", dir.display(), e))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();

    let mut imprints_loaded = 0usize;
    for p in &entries {
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("slot");
        if ext == "arkplug" || ext == "arkdb" {
            arena.register_file(stem, p)?;
        } else if ext == "arkimprint" {
            let imp = ArkImprintSummary::load_from_path(p)?;
            if imp.payload_sha256_verified {
                imprints_loaded += 1;
            }
        }
    }

    let plug_ids = arena.catalog_ids_by_kind(ARKHAL_KIND_ARKPLUG);
    let db_ids = arena.catalog_ids_by_kind(ARKHAL_KIND_ARKDB);
    if plug_ids.is_empty() {
        return Err(format!("No .arkplug files found in {}", dir.display()));
    }

    // Warm initial arena state (`2 x 24 MiB` plugs + `1 x 16 MiB` db = `64 MiB <= 80 MiB`) before measuring steady-state RSS drift
    for warm_i in 0..plug_ids.len().min(2) {
        let _ = arena.activate_slot(&plug_ids[warm_i], false, true)?;
    }
    if !db_ids.is_empty() {
        let _ = arena.activate_slot(&db_ids[0], false, true)?;
    }
    let rss_steady_start_kib = read_linux_vm_rss_kib();

    let mut latencies_us: Vec<u64> = Vec::with_capacity(n_swaps);
    let mut all_aligned64 = true;
    let mut xor_guard: u8 = 0;

    for i in 0..n_swaps {
        let sid = &plug_ids[(i * 7 + 3) % plug_ids.len()];
        let (_, addr, swap_us) = arena.activate_slot(sid, false, true)?;
        if !is_ptr_aligned64(addr) {
            all_aligned64 = false;
        }
        if let Some(slot) = arena.active_plug(sid) {
            xor_guard ^= slot.touch_xor;
            let pfv_l0 = slot.arkplug_layer_pfv_ptr(0)?;
            let rc = unsafe {
                arkon_hal_bind_adapter_mmap(0, slot.header.dim0 as i32, pfv_l0, 65536)
            };
            if rc != 0 {
                return Err(format!("arkon_hal_bind_adapter_mmap failed rc={}", rc));
            }
        }
        if !db_ids.is_empty() && (i % 10 == 9) {
            let dsid = &db_ids[(i / 10) % db_ids.len()];
            let (_, daddr, _) = arena.activate_slot(dsid, false, true)?;
            if !is_ptr_aligned64(daddr) {
                all_aligned64 = false;
            }
        }
        latencies_us.push(swap_us);
    }

    unsafe {
        let _ = arkon_hal_bind_adapter_mmap(0, 0, std::ptr::null(), 0);
    }
    let rss_steady_end_kib = read_linux_vm_rss_kib();
    let peak_arena_bytes = arena.peak_mapped_bytes;
    let evictions = arena.evictions;
    arena.clear_all();
    let rss_after_clear_kib = read_linux_vm_rss_kib();

    latencies_us.sort_unstable();
    let sum_us: u128 = latencies_us.iter().map(|&v| v as u128).sum();
    let mean_ms = intfmt::scaled(sum_us, (latencies_us.len().max(1) as u128) * 1_000, 4);
    let p50_ms = intfmt::ms4(intfmt::percentile_u64(&latencies_us, 50, 100));
    let p95_ms = intfmt::ms4(intfmt::percentile_u64(&latencies_us, 95, 100));
    let steady_rss_leak_kib = rss_steady_end_kib.saturating_sub(rss_steady_start_kib);

    let report = format!(
        "{{\"status\":\"ok\",\"mode\":\"bench_mmap\",\"registered_plugs\":{},\"registered_dbs\":{},\"verified_imprints\":{},\"swaps\":{},\"arena_budget_mib\":{:.2},\"peak_mapped_mib\":{:.3},\"within_80mib_budget\":{},\"all_ptrs_64b_aligned\":{},\"swap_p50_ms\":{:.4},\"swap_p95_ms\":{:.4},\"swap_mean_ms\":{:.4},\"evictions\":{},\"rss_steady_start_mib\":{:.3},\"rss_steady_end_mib\":{:.3},\"rss_after_clear_mib\":{:.3},\"rss_steady_leak_mib\":{:.3},\"touch_xor\":{}}}",
        plug_ids.len(),
        db_ids.len(),
        imprints_loaded,
        n_swaps,
        intfmt::mib2(budget as u64),
        intfmt::mib3(peak_arena_bytes as u64),
        if peak_arena_bytes <= budget { "true" } else { "false" },
        if all_aligned64 { "true" } else { "false" },
        p50_ms,
        p95_ms,
        mean_ms,
        evictions,
        intfmt::kib_to_mib3(rss_steady_start_kib),
        intfmt::kib_to_mib3(rss_steady_end_kib),
        intfmt::kib_to_mib3(rss_after_clear_kib),
        intfmt::kib_to_mib3(steady_rss_leak_kib),
        xor_guard
    );

    if let Some(jp) = out_json {
        fs::write(jp, &report).map_err(|e| format!("Write failed {}: {}", jp.display(), e))?;
    }
    println!("{}", report);
    Ok(())
}


fn cmd_bench_rosa(
    corpus_path: &Path,
    n_queries: usize,
    draft_k: usize,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let raw = fs::read(corpus_path)
        .map_err(|e| format!("Failed reading {}: {}", corpus_path.display(), e))?;
    if raw.is_empty() {
        return Err("Empty ROSA corpus".to_string());
    }

    let t_cf0 = Instant::now();
    let folded = casefold_bijective_vec(&raw);
    let cf_ns = (t_cf0.elapsed().as_nanos() as u128).max(1);
    let cf_mb_per_s = intfmt::scaled((raw.len() as u128) * 1_000_000_000, cf_ns * 1024 * 1024, 2);
    let bijection_exact = folded.len() == raw.len();

    let text = String::from_utf8_lossy(&raw);
    let modules: Vec<&str> = text.split("\n\n").filter(|s| !s.trim().is_empty()).collect();

    let t_ing0 = Instant::now();
    let mut rosa = AlphabetRosa256::with_capacity(raw.len());
    for (idx, blk) in modules.iter().enumerate() {
        let mod_name = format!("mod_{:04}", idx);
        rosa.ingest_scope(&mod_name, blk.as_bytes());
    }
    let ing_ns = (t_ing0.elapsed().as_nanos() as u128).max(1);
    let ingest_ms = intfmt::scaled(ing_ns, 1_000_000, 3);
    let ingest_mb_per_s =
        intfmt::scaled((rosa.num_bytes() as u128) * 1_000_000_000, ing_ns * 1024 * 1024, 2);

    // Collect valid UTF-8 query slices from interior prefixes of ingested modules
    let mut queries: Vec<&[u8]> = Vec::with_capacity(n_queries);
    for m_i in 0..n_queries {
        let blk = modules[m_i % modules.len()].as_bytes();
        let target_end = (blk.len() / 2).max(16).min(blk.len());
        let mut end = target_end;
        while end < blk.len() && (blk[end] & 0xC0) == 0x80 {
            end += 1;
        }
        queries.push(&blk[..end]);
    }

    let mut draft_ns: Vec<u64> = Vec::with_capacity(queries.len());
    let mut valid_utf8_count = 0usize;
    let mut non_empty_drafts = 0usize;
    let mut total_drafted_bytes = 0usize;

    for q in &queries {
        let t_q0 = Instant::now();
        let res = rosa.draft_burst(q, draft_k, None);
        let ns = t_q0.elapsed().as_nanos() as u64;
        draft_ns.push(ns);
        if res.valid_utf8 {
            valid_utf8_count += 1;
        }
        if !res.predicted_bytes.is_empty() {
            non_empty_drafts += 1;
            total_drafted_bytes += res.predicted_bytes.len();
        }
    }

    draft_ns.sort_unstable();
    let p50_us = intfmt::ns_to_us3(intfmt::percentile_u64(&draft_ns, 50, 100));
    let p95_us = intfmt::ns_to_us3(intfmt::percentile_u64(&draft_ns, 95, 100));
    let sum_ns: u128 = draft_ns.iter().map(|&v| v as u128).sum();
    let mean_us = intfmt::scaled(sum_ns, (draft_ns.len().max(1) as u128) * 1_000, 3);

    let report = format!(
        "{{\"status\":\"ok\",\"mode\":\"bench_rosa\",\"corpus_bytes\":{},\"num_scopes\":{},\"num_sam_nodes\":{},\"casefold_929_bijection_exact\":{},\"casefold_mb_per_s\":{:.2},\"ingest_ms\":{:.3},\"ingest_mb_per_s\":{:.2},\"queries\":{},\"draft_k\":{},\"draft_p50_us\":{:.3},\"draft_p95_us\":{:.3},\"draft_mean_us\":{:.3},\"non_empty_drafts\":{},\"total_drafted_bytes\":{},\"valid_utf8_pct\":{:.2}}}",
        raw.len(),
        rosa.num_scopes(),
        rosa.num_nodes(),
        if bijection_exact { "true" } else { "false" },
        cf_mb_per_s,
        ingest_ms,
        ingest_mb_per_s,
        queries.len(),
        draft_k,
        p50_us,
        p95_us,
        mean_us,
        non_empty_drafts,
        total_drafted_bytes,
        intfmt::pct2(valid_utf8_count as u64, queries.len().max(1) as u64)
    );

    if let Some(jp) = out_json {
        fs::write(jp, &report).map_err(|e| format!("Write failed {}: {}", jp.display(), e))?;
    }
    println!("{}", report);
    Ok(())
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn cmd_bench_plain(plain_human: bool, out_json: Option<&Path>) -> Result<(), String> {
    use openset_accel::{
        BayesianSpecDepthControllerQ18, DivergenceKind, DivergenceSigArkdbPool,
        OovGuardedShortlistHeadQ16,
    };

    // 1. `ARKTPN01` 16-Row Base-3 (`1.60 bpw`) Panel GEMM + `-sum(q)` + `ReLU^2` Zero-Skip
    let rows = 1024usize;
    let k = 4096usize;
    let kp = unsafe { arktpn_kpad(k) };
    let nblk = kp / 32;
    let ngrp = kp / 128;
    let npan = (rows + 15) / 16;
    let pstr = unsafe { arktpn_panel_stride(k) };
    let panel_bytes = npan * pstr;
    let int8_bytes = rows * k;

    let mut seed = 20261218u64;
    let mut w_i8 = vec![0i8; int8_bytes];
    for v in &mut w_i8 {
        *v = ((splitmix64_next(&mut seed) % 3) as i8) - 1;
    }
    let g_sc = vec![16384i32; ngrp * rows];
    let mut panels = Aligned64Buf::new_zeroed(panel_bytes);
    unsafe {
        arktpn_repack_from_i8(w_i8.as_ptr(), g_sc.as_ptr(), rows, k, panels.as_mut_ptr());
    }

    let mut x_q16 = vec![0i64; 8 * k];
    let mut ab = vec![ArktpnActBlock32::default(); 8 * nblk];
    for t in 0..8 {
        for b in 0..(k / 32) {
            if (b * 7 + t * 3) % 32 < 7 {
                for j in 0..32 {
                    x_q16[t * k + b * 32 + j] = (splitmix64_next(&mut seed) % 131072) as i64;
                }
            }
        }
        unsafe {
            arktpn_quantize_act_q16(x_q16[t * k..].as_ptr(), k, ab[t * nblk..].as_mut_ptr());
        }
    }

    let mut out_ref = vec![0i64; 8 * rows];
    let mut out_m8 = vec![0i64; 8 * rows];
    let mut out_m1 = vec![0i64; 8 * rows];
    unsafe {
        arktpn_reference_scalar_q16(w_i8.as_ptr(), g_sc.as_ptr(), rows, k, ab.as_ptr(), 8, out_ref.as_mut_ptr());
        let _ = arktpn_gemm_q16(panels.as_ptr(), rows, k, ab.as_ptr(), 8, 1, out_m8.as_mut_ptr());
        for t in 0..8 {
            let _ = arktpn_gemm_q16(
                panels.as_ptr(),
                rows,
                k,
                ab[t * nblk..].as_ptr(),
                1,
                1,
                out_m1[t * rows..].as_mut_ptr(),
            );
        }
    }
    let mut diff_bits: u64 = 0;
    let mut h_out = Sha256Hasher::new();
    for i in 0..(8 * rows) {
        let r = out_ref[i];
        diff_bits += ((r ^ out_m8[i]) as u64).count_ones() as u64;
        diff_bits += ((r ^ out_m1[i]) as u64).count_ones() as u64;
        h_out.update(&out_m8[i].to_le_bytes());
    }
    if diff_bits != 0 {
        return Err(format!("ARKTPN01 bench_plain detected {} differing bits", diff_bits));
    }
    let out_sha256 = h_out.finalize_hex();

    let iters = 24usize;
    let t_sc0 = Instant::now();
    for _ in 0..iters {
        unsafe {
            arktpn_reference_scalar_q16(w_i8.as_ptr(), g_sc.as_ptr(), rows, k, ab.as_ptr(), 1, out_ref.as_mut_ptr());
        }
    }
    let scalar_us = ((t_sc0.elapsed().as_nanos() as u128) / ((iters as u128) * 1_000)).max(1) as u64;

    let t_p1 = Instant::now();
    for _ in 0..iters {
        unsafe {
            let _ = arktpn_gemm_q16(panels.as_ptr(), rows, k, ab.as_ptr(), 1, 1, out_m1.as_mut_ptr());
        }
    }
    let panel_m1_us = ((t_p1.elapsed().as_nanos() as u128) / ((iters as u128) * 1_000)).max(1) as u64;

    let t_p8 = Instant::now();
    for _ in 0..iters {
        unsafe {
            let _ = arktpn_gemm_q16(panels.as_ptr(), rows, k, ab.as_ptr(), 8, 1, out_m8.as_mut_ptr());
        }
    }
    let panel_m8_tok_us = ((t_p8.elapsed().as_nanos() as u128) / ((iters as u128) * 8_000)).max(1) as u64;

    let simd_name = match unsafe { arktpn_simd_backend_code() } {
        1 => "x86_64_avx2",
        2 => "arm64_neon_v8",
        3 => "arm64_neon_dotprod",
        4 => "riscv64_rvv_0mul",
        5 => "riscv64gc_scalar_0mul",
        _ => "portable_c11_scalar",
    };

    // 2. Pure-Integer `Q14.18` Bayesian Speculation Depth Controller (`120` paired CRN prose->code->prose steps)
    let mut ctrl = BayesianSpecDepthControllerQ18::new_default(1_000, 140);
    let mut fixed_toks: u64 = 0;
    let mut fixed_us: u64 = 0;
    let mut bayes_toks: u64 = 0;
    let mut bayes_us: u64 = 0;
    for step_i in 0..120u64 {
        let thr_permille: u64 = if step_i < 40 || step_i >= 80 { 25 } else { 910 };
        // Paired Common-Random-Numbers realization: draw the 16-position outcome once per step
        let mut max_run = 0usize;
        let mut run_continuous = true;
        for _ in 0..16 {
            let hit = (splitmix64_next(&mut seed) % 1000) < thr_permille;
            if run_continuous && hit {
                max_run += 1;
            } else {
                run_continuous = false;
            }
        }
        fixed_toks += 1 + (max_run as u64);
        fixed_us += 1_000 + 16 * 140;

        let dec = ctrl.select_depth(true);
        let kd = dec.chosen_depth;
        let accd = max_run.min(kd);
        let c_us = 1_000 + (kd as u64) * 140;
        if kd == 0 {
            // Free `O(1)` CPU ROSA suffix-link counterfactual `pos=0` check (`0` extra neural tokens)
            ctrl.observe_shadow_pos0(max_run >= 1);
        } else {
            ctrl.observe_outcome(kd, accd, Some(c_us));
        }
        bayes_toks += 1 + (accd as u64);
        bayes_us += c_us;
    }

    // 3. `DivergenceSigArkdbPool` vs `3-Slot Naive LRU` (`32` agentic turns)
    let mut val_pool = DivergenceSigArkdbPool::new(3, 8);
    let sys_base: Vec<u32> = (1..=256).collect();
    let tool_thread: Vec<u32> = sys_base.iter().copied().chain(1000..1256).collect();
    val_pool.store_checkpoint("sys_base", &sys_base, 0xA1, DivergenceKind::Append);
    val_pool.store_checkpoint("tool_thread", &tool_thread, 0xB2, DivergenceKind::ToolSplice);
    let mut lru: Vec<Vec<u32>> = vec![sys_base.clone(), tool_thread.clone()];
    let mut val_reused = 0usize;
    let mut lru_reused = 0usize;
    let mut tot_prompt = 0usize;
    for turn in 0..32u32 {
        let (q, kind) = if turn % 4 != 3 {
            let start = 10_000 + turn * 20;
            ((start..start + 12).collect::<Vec<u32>>(), DivergenceKind::TransientQuery)
        } else {
            let mut v = tool_thread.clone();
            v.extend(50_000 + turn * 8..50_016 + turn * 8);
            (v, DivergenceKind::ToolSplice)
        };
        tot_prompt += q.len();
        let hit = val_pool.lookup_best_resume(&q);
        val_reused += hit.lcp_tokens_reused;
        if hit.lcp_tokens_reused == 0 {
            val_pool.store_checkpoint(&format!("tr_{}", turn), &q, turn as u64, kind);
        }

        let mut best_l = 0usize;
        let mut hit_i: Option<usize> = None;
        for (li, st_t) in lru.iter().enumerate() {
            if st_t.len() <= q.len() && st_t.len() > best_l && q[..st_t.len()] == st_t[..] {
                best_l = st_t.len();
                hit_i = Some(li);
            }
        }
        lru_reused += best_l;
        if let Some(hi) = hit_i {
            let it = lru.remove(hi);
            lru.push(it);
        } else {
            if lru.len() >= 3 {
                lru.remove(0);
            }
            lru.push(q);
        }
    }

    // 4. `OovGuardedShortlistHeadQ16` (`1,024 / 16,384` = `16x` shortlist + Cyrillic UTF-8 guard)
    let v_sz = 16384usize;
    let d_h = 64usize;
    let mut head_q16 = vec![0i16; v_sz * d_h];
    for val in &mut head_q16 {
        *val = ((splitmix64_next(&mut seed) % 4096) as i16) - 2048;
    }
    for c in 0..8usize {
        for r in 0..v_sz {
            head_q16[r * d_h + c] = 0;
            head_q16[r * d_h + c + 16] = 0;
        }
        head_q16[(64 + c * 11) * d_h + c] = 16_000;
        head_q16[(8_000 + c * 29) * d_h + c + 16] = 16_000;
    }
    let sh_head = OovGuardedShortlistHeadQ16::new(v_sz, d_h, (0..1024).collect(), 1024, 80);
    let mut ascii_ok = 0usize;
    let mut ru_ok = 0usize;
    let mut ascii_rows = 0usize;
    for c in 0..8usize {
        let mut xa = vec![0i64; d_h];
        xa[c] = 65_536;
        let ra = sh_head.predict_next_token(&head_q16, &xa, b"fn step_q14_18(x: i64)", &[]);
        if ra.pred_token_id == 64 + c * 11 {
            ascii_ok += 1;
        }
        ascii_rows += ra.rows_evaluated;

        let mut xr = vec![0i64; d_h];
        xr[c + 16] = 65_536;
        let rr = sh_head.predict_next_token(&head_q16, &xr, "Проверка модели Arkon".as_bytes(), &[]);
        if rr.pred_token_id == 8_000 + c * 29 && rr.used_full_vocab_fallback {
            ru_ok += 1;
        }
    }

    let report_json = format!(
        "{{\"status\":\"ok\",\"mode\":\"bench_plain\",\"zero_float\":true,\"simd_backend\":\"{}\",\"arktpn01_rows\":{},\"arktpn01_k\":{},\"int8_mib\":{},\"arktpn01_mib\":{},\"compression_x\":{},\"scalar_m1_us\":{},\"panel_zeroskip_m1_us\":{},\"panel_zeroskip_m8_tok_us\":{},\"speedup_m1_x\":{},\"speedup_m8_x\":{},\"differing_bits\":{},\"arktpn01_out_sha256\":\"{}\",\"bayes_fixed_k16_tps\":{},\"bayes_adaptive_q18_tps\":{},\"arkdb_lru_saved_pct\":{},\"arkdb_value_pool_saved_pct\":{},\"shortlist_ascii_exact\":\"{}/8\",\"shortlist_mac_reduction_x\":{},\"shortlist_cyrillic_exact\":\"{}/8\"}}",
        simd_name,
        rows,
        k,
        intfmt::mib2(int8_bytes as u64),
        intfmt::mib2(panel_bytes as u64),
        intfmt::ratio2(int8_bytes as u64, panel_bytes as u64),
        scalar_us,
        panel_m1_us,
        panel_m8_tok_us,
        intfmt::ratio2(scalar_us, panel_m1_us),
        intfmt::ratio2(scalar_us, panel_m8_tok_us),
        diff_bits,
        out_sha256,
        intfmt::scaled((fixed_toks as u128) * 1_000_000, fixed_us as u128, 2),
        intfmt::scaled((bayes_toks as u128) * 1_000_000, bayes_us as u128, 2),
        intfmt::pct2(lru_reused as u64, tot_prompt.max(1) as u64),
        intfmt::pct2(val_reused as u64, tot_prompt.max(1) as u64),
        ascii_ok,
        intfmt::ratio2((v_sz * 8) as u64, ascii_rows.max(1) as u64),
        ru_ok
    );

    if let Some(jp) = out_json {
        fs::write(jp, &report_json).map_err(|e| format!("Write failed {}: {}", jp.display(), e))?;
    }

    if plain_human {
        println!("arkond v{} — Zero-Float Plain CPU & Agentic Benchmark", env!("CARGO_PKG_VERSION"));
        println!("  [1] ARKTPN01 16-Row Base-3 (1.60 bpw) Panel GEMM ({}x{}, backend={})", rows, k, simd_name);
        println!("      Weight footprint : {} MiB (INT8) -> {} MiB (ARKTPN01, {}x smaller)",
                 intfmt::mib2(int8_bytes as u64), intfmt::mib2(panel_bytes as u64), intfmt::ratio2(int8_bytes as u64, panel_bytes as u64));
        println!("      Latency          : scalar={} us | panel_m1={} us ({}x) | panel_m8={} us/tok ({}x)",
                 scalar_us, panel_m1_us, intfmt::ratio2(scalar_us, panel_m1_us), panel_m8_tok_us, intfmt::ratio2(scalar_us, panel_m8_tok_us));
        println!("      Bit-exact parity : {} differing bits (M=1 == M=8 == Scalar, sha256={})", diff_bits, &out_sha256[..16]);
        println!("  [2] Q14.18 Bayesian ROSA Burst Depth Controller : fixed_K16={} tok/s -> adaptive={} tok/s",
                 intfmt::scaled((fixed_toks as u128) * 1_000_000, fixed_us as u128, 2),
                 intfmt::scaled((bayes_toks as u128) * 1_000_000, bayes_us as u128, 2));
        println!("  [3] 4-Token Divergence-Signature .arkdb Pool    : 3-slot LRU={} saved -> Value-Pool={}% prefill saved",
                 intfmt::pct2(lru_reused as u64, tot_prompt.max(1) as u64),
                 intfmt::pct2(val_reused as u64, tot_prompt.max(1) as u64));
        println!("  [4] OOV-Guarded Shortlist Draft Head (1K/16K)   : ASCII={}/8 ({}x MAC reduction), Cyrillic={}/8",
                 ascii_ok, intfmt::ratio2((v_sz * 8) as u64, ascii_rows.max(1) as u64), ru_ok);
    } else {
        println!("{}", report_json);
    }
    Ok(())
}

// ============================================================================
// 4. Zero-Dep Pure Rust HTTP/1.1 JSON Micro-Daemon (`std::net::TcpListener`)
//    Endpoints: `/v1/health`, `/v1/step`, `/v1/rosa_draft`, `/v1/mmap_swap`,
//               `/v1/imprints`, `/v1/shutdown`
// ============================================================================

#[allow(dead_code)]
struct DaemonCartridgeMeta {
    slot_id: String,
    kind: u16,
    addr: usize,
}

struct DaemonState {
    boot_instant: Instant,
    asset_dir_canon: Option<PathBuf>,
    arena: ArkonMmapArena,
    slot_pool: arkond_cmd::SlotPool<DaemonCartridgeMeta>,
    slot_handles: Vec<(String, arkond_cmd::GenHandle)>,
    rosa: AlphabetRosa256,
    imprints: Vec<ArkImprintSummary>,
    episodes_v3: Vec<ArkdbV3Episode>,
    model: Option<MountedQ1418Model>,
    arkql: Option<arkql_engine::ArkqlLiveEngine>,
    mosaic_session: Option<arkond_cmd::NativeMosaicSession>,
    should_shutdown: bool,
}

const HTTP_MAX_HEADER_BYTES: usize = 16 * 1024;
const HTTP_MAX_BODY_BYTES: usize = 1024 * 1024;

fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let n = a.len().min(b.len());
    for i in 0..n {
        diff |= (a[i] ^ b[i]) as usize;
    }
    diff == 0
}

fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn normalize_http_target_path(raw_target: &str) -> String {
    let no_q = raw_target.split('?').next().unwrap_or("/");
    if let Some(after_scheme) = no_q.strip_prefix("http://").or_else(|| no_q.strip_prefix("https://")) {
        if let Some(slash_idx) = after_scheme.find('/') {
            return after_scheme[slash_idx..].to_string();
        }
        return "/".to_string();
    }
    if no_q.is_empty() {
        "/".to_string()
    } else {
        no_q.to_string()
    }
}

fn validate_daemon_file_path(
    asset_dir_canon: Option<&Path>,
    raw_path: &str,
    allowed_exts: &[&str],
) -> Result<PathBuf, (u16, &'static str, String)> {
    let p = Path::new(raw_path);
    if let Some(root_canon) = asset_dir_canon {
        let p_canon = fs::canonicalize(p).map_err(|e| {
            (
                400,
                "Bad Request",
                format!("{{\"status\":\"error\",\"error\":\"invalid path: {}\"}}", json_escape(&e.to_string())),
            )
        })?;
        if !p_canon.starts_with(root_canon) {
            return Err((
                403,
                "Forbidden",
                "{\"status\":\"error\",\"error\":\"path outside --dir sandbox\"}".to_string(),
            ));
        }
        let ext = p_canon.extension().and_then(|s| s.to_str()).unwrap_or("");
        if !allowed_exts.iter().any(|&ae| ae.eq_ignore_ascii_case(ext)) {
            return Err((
                403,
                "Forbidden",
                "{\"status\":\"error\",\"error\":\"file extension not allowed in --dir sandbox\"}".to_string(),
            ));
        }
        Ok(p_canon)
    } else {
        if p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            return Err((
                403,
                "Forbidden",
                "{\"status\":\"error\",\"error\":\"path traversal rejected\"}".to_string(),
            ));
        }
        Ok(p.to_path_buf())
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Option<String>, String), (u16, &'static str, String)> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(10)));

    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end: usize;

    loop {
        let prev_len = buf.len();
        let n = stream.read(&mut tmp).map_err(|e| {
            let code = if e.kind() == std::io::ErrorKind::TimedOut || e.kind() == std::io::ErrorKind::WouldBlock {
                408
            } else {
                400
            };
            (code, if code == 408 { "Request Timeout" } else { "Bad Request" }, format!("read err: {}", e))
        })?;
        if n == 0 {
            return Err((400, "Bad Request", "eof".to_string()));
        }
        buf.extend_from_slice(&tmp[..n]);
        // O(N) incremental search for `\r\n\r\n` starting at `prev_len.saturating_sub(3)`
        let scan_start = prev_len.saturating_sub(3);
        if let Some(rel) = buf[scan_start..].windows(4).position(|w| w == b"\r\n\r\n") {
            let he = scan_start + rel + 4;
            if he > HTTP_MAX_HEADER_BYTES {
                return Err((431, "Request Header Fields Too Large", "HTTP header exceeded 16 KiB".to_string()));
            }
            header_end = he;
            break;
        }
        if buf.len() > HTTP_MAX_HEADER_BYTES {
            return Err((431, "Request Header Fields Too Large", "HTTP header exceeded 16 KiB".to_string()));
        }
    }

    let hdr_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = hdr_str.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_uppercase();
    let raw_path = parts.next().unwrap_or("/");
    let path = normalize_http_target_path(raw_path);

    let mut content_len: usize = 0;
    let mut saw_content_len = false;
    let mut auth_tok: Option<String> = None;
    for ln in lines {
        let low = ln.to_ascii_lowercase();
        if low.starts_with("transfer-encoding:") {
            return Err((501, "Not Implemented", "Transfer-Encoding not supported".to_string()));
        }
        if low.starts_with("authorization:") {
            let val = ln["authorization:".len()..].trim();
            if val.len() >= 7 && val[..7].eq_ignore_ascii_case("bearer ") {
                auth_tok = Some(val[7..].trim().to_string());
            } else if !val.is_empty() {
                auth_tok = Some(val.to_string());
            }
        } else if low.starts_with("x-api-key:") {
            let val = ln["x-api-key:".len()..].trim();
            if !val.is_empty() {
                auth_tok = Some(val.to_string());
            }
        }
        if let Some(rest) = low.strip_prefix("content-length:") {
            if saw_content_len {
                return Err((400, "Bad Request", "duplicate Content-Length header".to_string()));
            }
            saw_content_len = true;
            let parsed = rest
                .trim()
                .parse::<usize>()
                .map_err(|_| (400, "Bad Request", "invalid Content-Length".to_string()))?;
            if parsed > HTTP_MAX_BODY_BYTES {
                return Err((413, "Payload Too Large", "HTTP body exceeded 1 MiB".to_string()));
            }
            content_len = parsed;
        }
    }

    let expected_total = header_end
        .checked_add(content_len)
        .ok_or((400, "Bad Request", "request size overflow".to_string()))?;
    while buf.len() < expected_total {
        let need = (expected_total - buf.len()).min(tmp.len());
        let n = stream.read(&mut tmp[..need]).map_err(|e| {
            let code = if e.kind() == std::io::ErrorKind::TimedOut || e.kind() == std::io::ErrorKind::WouldBlock {
                408
            } else {
                400
            };
            (code, if code == 408 { "Request Timeout" } else { "Bad Request" }, format!("body read err: {}", e))
        })?;
        if n == 0 {
            return Err((400, "Bad Request", "premature EOF in HTTP body".to_string()));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = String::from_utf8_lossy(&buf[header_end..expected_total]).to_string();
    Ok((method, path, auth_tok, body))
}

fn write_http_json(stream: &mut TcpStream, code: u16, status_text: &str, json_body: &str) {
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        code,
        status_text,
        json_body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(json_body.as_bytes());
    let _ = stream.flush();
}

struct ChatReqOverrides {
    prompt: String,
    max_toks: usize,
    include_ids: bool,
    mode_ov: Option<i32>,
    calc_ov: Option<bool>,
    ee_ov: Option<bool>,
    spec_ov: Option<bool>,
    sw_ov: Option<bool>,
    pad_cache_ov: Option<bool>,
    ee_thr_ov: Option<i32>,
    ee_min_rosa_ov: Option<i32>,
    ee_hi_conf_ov: Option<i32>,
    ee_margin_ov: Option<i32>,
    sft_ov: Option<bool>,
    sync_r_ov: Option<bool>,
    rep_pen_ov: Option<i32>,
    rep_win_ov: Option<usize>,
    stop_ov: Vec<String>,
    profile_ov: bool,
    do_reset: bool,
}

fn parse_chat_req_overrides(body: &str) -> ChatReqOverrides {
    let prompt = extract_openai_chat_prompt(body).unwrap_or_else(|| "Arkon".to_string());
    let ark_sub = json_extract_object_slice(body, "arkond").unwrap_or("");
    let max_toks = json_extract_i64(body, "max_tokens")
        .or_else(|| json_extract_i64(body, "max_completion_tokens"))
        .unwrap_or(16)
        .clamp(1, 512) as usize;
    let include_ids = json_extract_bool(ark_sub, "include_ids").or_else(|| json_extract_bool(body, "include_ids")).unwrap_or(false);
    let mode_ov = json_extract_i64(ark_sub, "mode").or_else(|| json_extract_i64(body, "mode")).map(|v| v.clamp(0, 3) as i32);
    let calc_ov = json_extract_bool(ark_sub, "calc_shunt").or_else(|| json_extract_bool(body, "calc_shunt"));
    let ee_ov = json_extract_bool(ark_sub, "early_exit").or_else(|| json_extract_bool(body, "early_exit"));
    let spec_ov = json_extract_bool(ark_sub, "spec_draft").or_else(|| json_extract_bool(body, "spec_draft"));
    let sw_ov = json_extract_bool(ark_sub, "swork_i16").or_else(|| json_extract_bool(body, "swork_i16"));
    let ee_thr_ov = json_extract_i64(ark_sub, "ee_thresh_q18").or_else(|| json_extract_i64(body, "ee_thresh_q18")).map(|v| v as i32);
    let ee_min_rosa_ov = json_extract_i64(ark_sub, "ee_min_rosa").or_else(|| json_extract_i64(body, "ee_min_rosa")).map(|v| v as i32);
    let ee_hi_conf_ov = json_extract_i64(ark_sub, "ee_hi_conf_q18").or_else(|| json_extract_i64(body, "ee_hi_conf_q18")).map(|v| v as i32);
    let ee_margin_ov = json_extract_i64(ark_sub, "ee_margin_q18").or_else(|| json_extract_i64(body, "ee_margin_q18")).map(|v| v as i32);
    let pad_cache_ov = json_extract_bool(ark_sub, "pad_cache").or_else(|| json_extract_bool(body, "pad_cache"));
    let sft_ov = json_extract_bool(ark_sub, "sft_align").or_else(|| json_extract_bool(body, "sft_align"));
    let sync_r_ov = json_extract_bool(ark_sub, "sync_r").or_else(|| json_extract_bool(body, "sync_r"));
    let rep_pen_ov = json_extract_i64(ark_sub, "rep_penalty_q18")
        .or_else(|| json_extract_i64(body, "rep_penalty_q18"))
        .map(|v| v.clamp(0, 16 * 262144) as i32)
        .or_else(|| json_extract_q18_decimal(ark_sub, "repetition_penalty").or_else(|| json_extract_q18_decimal(body, "repetition_penalty")).map(|q| (q - 262144).clamp(0, 16 * 262144)))
        .or_else(|| json_extract_q18_decimal(ark_sub, "frequency_penalty").or_else(|| json_extract_q18_decimal(body, "frequency_penalty")).map(|q| q.clamp(0, 524288)))
        .or_else(|| json_extract_q18_decimal(ark_sub, "presence_penalty").or_else(|| json_extract_q18_decimal(body, "presence_penalty")).map(|q| q.clamp(0, 524288)));
    let rep_win_ov = json_extract_i64(ark_sub, "rep_window").or_else(|| json_extract_i64(body, "rep_window")).map(|v| v.clamp(0, 512) as usize);
    let mut stop_ov = json_extract_string_array(body, "stop");
    if stop_ov.is_empty() {
        if let Some(s1) = json_extract_string(body, "stop") {
            if !s1.is_empty() {
                stop_ov.push(s1);
            }
        }
    }
    let do_reset = json_extract_bool(ark_sub, "reset_state").or_else(|| json_extract_bool(body, "reset_state")).unwrap_or(false);
    let profile_ov = json_extract_bool(ark_sub, "profile").or_else(|| json_extract_bool(body, "profile")).unwrap_or(false);
    ChatReqOverrides {
        prompt,
        max_toks,
        include_ids,
        mode_ov,
        calc_ov,
        ee_ov,
        spec_ov,
        sw_ov,
        pad_cache_ov,
        ee_thr_ov,
        ee_min_rosa_ov,
        ee_hi_conf_ov,
        ee_margin_ov,
        sft_ov,
        sync_r_ov,
        rep_pen_ov,
        rep_win_ov,
        stop_ov,
        profile_ov,
        do_reset,
    }
}

fn handle_daemon_request(st: &mut DaemonState, method: &str, path: &str, body: &str) -> (u16, &'static str, String) {
    if path == "/v1/chat/completions" {
        if method != "POST" {
            return (405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/chat/completions\"}".to_string());
        }
        let ov = parse_chat_req_overrides(body);
        let prompt = ov.prompt;
        let max_toks = ov.max_toks;
        let include_ids = ov.include_ids;
        let mode_ov = ov.mode_ov;
        let calc_ov = ov.calc_ov;
        let ee_ov = ov.ee_ov;
        let spec_ov = ov.spec_ov;
        let sw_ov = ov.sw_ov;
        let ee_thr_ov = ov.ee_thr_ov;
        let ee_min_rosa_ov = ov.ee_min_rosa_ov;
        let ee_hi_conf_ov = ov.ee_hi_conf_ov;
        let ee_margin_ov = ov.ee_margin_ov;
        let pad_cache_ov = ov.pad_cache_ov;
        let sft_ov = ov.sft_ov;
        let sync_r_ov = ov.sync_r_ov;
        let rep_pen_ov = ov.rep_pen_ov;
        let rep_win_ov = ov.rep_win_ov;
        let stop_ov = ov.stop_ov;
        let do_reset = ov.do_reset;
        if let Some(ref mut ms) = st.mosaic_session {
            if do_reset {
                ms.reset_session();
            }
            let prev_mode = ms.mode_override;
            let prev_calc = ms.enable_calc_shunt;
            let prev_ee = ms.enable_early_exit;
            let prev_spec = ms.enable_spec_draft;
            let prev_sw = ms.enable_swork_i16;
            let prev_pc = ms.enable_pad_cache;
            let prev_ee_thr = ms.ee_thresh_lp_q18;
            let prev_ee_min_rosa = ms.ee_min_rosa_q18;
            let prev_ee_hi_conf = ms.ee_hi_conf_q18;
            let prev_ee_margin = ms.ee_margin_q18;
            let prev_sft = ms.sft_align_override;
            let prev_sync_r = ms.sync_r_override;
            let prev_rep_pen = ms.rep_penalty_q18;
            let prev_rep_win = ms.rep_window;
            let prev_stops = std::mem::take(&mut ms.stop_seqs);
            if !stop_ov.is_empty() {
                ms.stop_seqs = stop_ov;
            }
            if mode_ov.is_some() {
                ms.mode_override = mode_ov;
            }
            if let Some(cs) = calc_ov {
                ms.enable_calc_shunt = cs;
            }
            if let Some(ee) = ee_ov {
                ms.enable_early_exit = ee;
            }
            if let Some(sp) = spec_ov {
                ms.enable_spec_draft = sp;
            }
            if let Some(sw) = sw_ov {
                let _ = ms.set_swork_i16(sw);
            }
            if let Some(pc) = pad_cache_ov {
                ms.enable_pad_cache = pc;
            }
            if let Some(th) = ee_thr_ov {
                ms.ee_thresh_lp_q18 = th;
            }
            if let Some(mr) = ee_min_rosa_ov {
                ms.ee_min_rosa_q18 = mr;
            }
            if let Some(hc) = ee_hi_conf_ov {
                ms.ee_hi_conf_q18 = hc;
            }
            if let Some(mg) = ee_margin_ov {
                ms.ee_margin_q18 = mg;
            }
            if let Some(sa) = sft_ov {
                ms.sft_align_override = Some(sa);
            }
            if let Some(sr) = sync_r_ov {
                ms.sync_r_override = Some(sr);
            }
            if let Some(rp) = rep_pen_ov {
                ms.rep_penalty_q18 = rp;
            }
            if let Some(rw) = rep_win_ov {
                ms.rep_window = rw;
            }
            if ov.profile_ov {
                ms.set_profiler(true);
            }
            let gen_res = ms.generate_reply_ex(&prompt, max_toks, include_ids);
            let prof_arr = if ov.profile_ov {
                let p = ms.get_profiler();
                ms.set_profiler(false);
                Some(p)
            } else {
                None
            };
            let calc_ev = ms.last_calc_events;
            let spec_acc = ms.last_spec_accepted;
            let spec_stp = ms.last_spec_steps;
            let ee_hits = ms.last_ee_hits;
            let ee_tot = ms.last_ee_total;
            let pad_toks = ms.last_pad_cached_toks;
            let st_l_fnv = ms.last_state_l_fnv64;
            let r_pend_toks = ms.last_r_pending_toks;
            let p_toks = ms.last_prompt_toks;
            let c_toks = ms.last_completion_toks;
            let fin_reason = if ms.last_stopped_on_eos { "stop" } else { "length" };
            let ids_json = ms.last_gen_ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
            ms.mode_override = prev_mode;
            ms.enable_calc_shunt = prev_calc;
            ms.enable_early_exit = prev_ee;
            ms.enable_spec_draft = prev_spec;
            if sw_ov.is_some() && ms.enable_swork_i16 != prev_sw {
                let _ = ms.set_swork_i16(prev_sw);
            }
            ms.enable_pad_cache = prev_pc;
            ms.ee_thresh_lp_q18 = prev_ee_thr;
            ms.ee_min_rosa_q18 = prev_ee_min_rosa;
            ms.ee_hi_conf_q18 = prev_ee_hi_conf;
            ms.ee_margin_q18 = prev_ee_margin;
            ms.sft_align_override = prev_sft;
            ms.sync_r_override = prev_sync_r;
            ms.rep_penalty_q18 = prev_rep_pen;
            ms.rep_window = prev_rep_win;
            ms.stop_seqs = prev_stops;
            return match gen_res {
                Ok((reply, mode, state_fnv, gen_us)) => {
                    let created = unix_now_secs();
                    let prof_field = if let Some(p) = prof_arr {
                        format!(
                            ",\"stage_profile_us\":{{\"steps\":{},\"emb_us\":{},\"trunk_us\":{},\"tm_brick_us\":{},\"lora_wkv_us\":{},\"moe_us\":{},\"ffn_brick_us\":{},\"callosum_us\":{},\"lm_head_us\":{},\"fuse_us\":{},\"total_us\":{}}}",
                            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]
                        )
                    } else {
                        String::new()
                    };
                    let resp = format!(
                        "{{\"id\":\"chatcmpl-arkond-v3\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"arkon-mosaic-2x2-q14.18\",\"routed_mode\":{},\"calc_events\":{},\"spec_accepted\":{},\"spec_steps\":{},\"early_exit_hits\":{},\"early_exit_total\":{},\"pad_cached_toks\":{},\"r_pending_toks\":{},\"state_l_fnv64\":\"{:016x}\",\"state_fnv64\":\"{}\",\"elapsed_ms\":{}{},\"token_ids\":[{}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}]}}",
                        created,
                        mode,
                        calc_ev,
                        spec_acc,
                        spec_stp,
                        ee_hits,
                        ee_tot,
                        pad_toks,
                        r_pend_toks,
                        st_l_fnv,
                        state_fnv,
                        intfmt::ms3(gen_us),
                        prof_field,
                        ids_json,
                        p_toks,
                        c_toks,
                        p_toks + c_toks,
                        json_escape(&reply),
                        fin_reason
                    );
                    (200, "OK", resp)
                }
                Err(e) => (500, "Internal Server Error", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e))),
            };
        }
        return (400, "Bad Request", "{\"status\":\"error\",\"error\":\"no --mosaic .arkpwr2 session mounted\"}".to_string());
    }

    if path == "/v1/shutdown" {
        if method != "POST" {
            return (405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/shutdown\"}".to_string());
        }
        st.should_shutdown = true;
        return (200, "OK", "{\"status\":\"ok\",\"shutting_down\":true}".to_string());
    }

    if path == "/v1/rosa_draft" {
        if method != "POST" {
            return (405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/rosa_draft\"}".to_string());
        }
        let t0 = Instant::now();
        if let Some(ingest_txt) = json_extract_string(body, "ingest_text") {
            if !ingest_txt.is_empty() {
                let mod_name = json_extract_string(body, "module_name")
                    .unwrap_or_else(|| format!("http_scope_{}", st.rosa.num_scopes()));
                st.rosa.ingest_scope(&mod_name, ingest_txt.as_bytes());
            }
        }
        let ctx = json_extract_string(body, "context").unwrap_or_default();
        let k = json_extract_i64(body, "k").unwrap_or(16).clamp(1, 128) as usize;
        let hint = json_extract_i64(body, "scope_id").and_then(|v| if v >= 0 { Some(v as u16) } else { None });
        let res = st.rosa.draft_burst(ctx.as_bytes(), k, hint);
        let elapsed_us = intfmt::scaled(t0.elapsed().as_nanos(), 1_000, 2);
        let draft_str = String::from_utf8_lossy(&res.predicted_bytes);
        let resp = format!(
            "{{\"status\":\"ok\",\"draft_utf8\":\"{}\",\"draft_hex\":\"{}\",\"draft_bytes_len\":{},\"matched_byte_len\":{},\"winning_scope_id\":{},\"candidate_scopes\":{},\"branch_count\":{},\"valid_utf8\":{},\"rosa_total_bytes\":{},\"elapsed_us\":{:.2}}}",
            json_escape(&draft_str),
            bytes_to_hex(&res.predicted_bytes),
            res.predicted_bytes.len(),
            res.matched_byte_len,
            res.winning_scope_id,
            res.candidate_scopes_count,
            res.intra_scope_branch_count,
            if res.valid_utf8 { "true" } else { "false" },
            st.rosa.num_bytes(),
            elapsed_us
        );
        return (200, "OK", resp);
    }

    if path == "/v1/mmap_swap" {
        if method != "POST" {
            return (405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/mmap_swap\"}".to_string());
        }
        if let Some(reg_path) = json_extract_string(body, "path") {
            let p = match validate_daemon_file_path(st.asset_dir_canon.as_deref(), &reg_path, &["arkplug", "arkdb"]) {
                Ok(vp) => vp,
                Err(err_resp) => return err_resp,
            };
            let sid = json_extract_string(body, "slot_id").unwrap_or_else(|| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("slot0")
                    .to_string()
            });
            if let Err(e) = st.arena.register_file(&sid, &p) {
                return (400, "Bad Request", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e)));
            }
            if let Some(tau) = json_extract_i64(body, "tau_wall_ms") {
                let br = json_extract_string(body, "branch").unwrap_or_else(|| "main".to_string());
                let rev = json_extract_i64(body, "s_rev").unwrap_or(1).max(1) as u32;
                let lk = json_extract_string(body, "lineage_key").unwrap_or_default();
                st.episodes_v3.push(ArkdbV3Episode {
                    episode_id: format!("ep_{}", st.episodes_v3.len()),
                    arkdb_slot_id: sid.clone(),
                    tau_wall_ms: tau,
                    branch_lineage: normalize_branch_lineage(&br),
                    s_rev: rev,
                    lineage_key: lk,
                });
            }
        }

        let Some(slot_id) = json_extract_string(body, "slot_id") else {
            return (400, "Bad Request", "{\"status\":\"error\",\"error\":\"missing slot_id\"}".to_string());
        };

        // Optional `.arkdb v3` causal light-cone gate enforcement
        let mut causal_allowed = true;
        if let (Some(q_tau), Some(q_br)) = (
            json_extract_i64(body, "query_tau_ms"),
            json_extract_string(body, "query_branch"),
        ) {
            if !st.episodes_v3.is_empty() {
                let winners = filter_arkdb_v3_causal_cone(&st.episodes_v3, q_tau, &q_br);
                causal_allowed = winners.iter().any(|w| w.arkdb_slot_id == slot_id);
                if !causal_allowed {
                    return (
                        200,
                        "OK",
                        format!(
                            "{{\"status\":\"blocked_by_causal_cone\",\"slot_id\":\"{}\",\"causal_allowed\":false,\"eligible_episodes\":{}}}",
                            json_escape(&slot_id),
                            winners.len()
                        ),
                    );
                }
            }
        }

        return match st.arena.activate_slot(&slot_id, false, true) {
            Ok((kind, addr, swap_us)) => {
                // Two-phase generational `SlotPool` hot-swap (`detach` old generation -> quiescent recycle -> `insert` new generation!)
                let evict_thresh = st.slot_pool.capacity().saturating_sub(4);
                if let Some(pos) = st.slot_handles.iter().position(|(id, _)| id == &slot_id) {
                    let (_, old_h) = st.slot_handles.swap_remove(pos);
                    let _ = st.slot_pool.detach(old_h);
                    let _ = st.slot_pool.finish_detached_recycle();
                } else if st.slot_pool.live_count() >= evict_thresh {
                    if !st.slot_handles.is_empty() {
                        let (_, ev_h) = st.slot_handles.remove(0);
                        let _ = st.slot_pool.detach(ev_h);
                        let _ = st.slot_pool.finish_detached_recycle();
                    }
                }
                let gen_h = match st.slot_pool.insert(DaemonCartridgeMeta {
                    slot_id: slot_id.clone(),
                    kind,
                    addr,
                }) {
                    Ok(h) => h,
                    Err(err_s) => {
                        return (
                            503,
                            "Service Unavailable",
                            format!("{{\"status\":\"error\",\"error\":\"{}\"}}", err_s),
                        );
                    }
                };
                st.slot_handles.push((slot_id.clone(), gen_h));

                let aligned64 = is_ptr_aligned64(addr);
                if kind == ARKHAL_KIND_ARKPLUG {
                    if let Some(slot) = st.arena.active_plug(&slot_id) {
                        if let Ok(pfv_ptr) = slot.arkplug_layer_pfv_ptr(0) {
                            unsafe {
                                let _ = arkon_hal_bind_adapter_mmap(0, slot.header.dim0 as i32, pfv_ptr, 65536);
                            }
                        }
                    }
                }
                let swap_ms = intfmt::ms4(swap_us);
                let resp = format!(
                    "{{\"status\":\"ok\",\"slot_id\":\"{}\",\"kind\":{},\"aligned64\":{},\"swap_ms\":{:.4},\"arena_mapped_bytes\":{},\"arena_peak_bytes\":{},\"evictions\":{},\"slot_pool_slot\":{},\"slot_pool_generation\":{},\"slot_pool_live\":{},\"slot_pool_recycled\":{},\"causal_allowed\":{}}}",
                    json_escape(&slot_id),
                    kind,
                    if aligned64 { "true" } else { "false" },
                    swap_ms,
                    st.arena.current_mapped_bytes(),
                    st.arena.peak_mapped_bytes,
                    st.arena.evictions,
                    gen_h.slot,
                    gen_h.generation,
                    st.slot_pool.live_count(),
                    st.slot_pool.total_recycled_count(),
                    if causal_allowed { "true" } else { "false" }
                );
                (200, "OK", resp)
            }
            Err(e) => (400, "Bad Request", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e))),
        };
    }

    if path == "/v1/imprints" {
        if method == "POST" {
            if let Some(imp_path) = json_extract_string(body, "load_path") {
                let vp = match validate_daemon_file_path(st.asset_dir_canon.as_deref(), &imp_path, &["arkimprint"]) {
                    Ok(p) => p,
                    Err(err_resp) => return err_resp,
                };
                match ArkImprintSummary::load_from_path(&vp) {
                    Ok(imp) => {
                        if !st.imprints.iter().any(|x| x.imprint_id == imp.imprint_id) {
                            st.imprints.push(imp);
                        }
                    }
                    Err(e) => {
                        return (400, "Bad Request", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e)));
                    }
                }
            }
        }
        let mode = json_extract_string(body, "mode").unwrap_or_else(|| "single".to_string());
        let prompt = json_extract_string(body, "prompt").unwrap_or_default();
        let auto_gate = json_extract_bool(body, "epistemic_auto_gate").unwrap_or(false);

        let items_json: Vec<String> = st
            .imprints
            .iter()
            .map(|imp| {
                let cue = imp.build_second_opinion_cue(&mode, &prompt, auto_gate);
                format!(
                    "{{\"imprint_id\":\"{}\",\"uri\":\"{}\",\"display_name\":\"{}\",\"subject_kind\":\"{}\",\"voice_tag\":\"{}\",\"zlib_compressed\":{},\"uncompressed_payload_bytes\":{},\"payload_sha256\":\"{}\",\"payload_sha256_verified\":{},\"second_opinion_cue\":\"{}\"}}",
                    json_escape(&imp.imprint_id),
                    json_escape(&imp.uri),
                    json_escape(&imp.display_name),
                    json_escape(&imp.subject_kind),
                    json_escape(&imp.second_opinion_voice_tag),
                    if imp.zlib_compressed { "true" } else { "false" },
                    imp.uncompressed_payload_bytes,
                    json_escape(&imp.payload_sha256),
                    if imp.payload_sha256_verified { "true" } else { "false" },
                    json_escape(&cue)
                )
            })
            .collect();
        let resp = format!(
            "{{\"status\":\"ok\",\"count\":{},\"mode\":\"{}\",\"imprints\":[{}]}}",
            st.imprints.len(),
            json_escape(&mode),
            items_json.join(",")
        );
        return (200, "OK", resp);
    }

    if path == "/v1/arkql" {
        if method != "POST" {
            return (405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"POST required for /v1/arkql\"}".to_string());
        }
        let Some(query) = json_extract_string(body, "query") else {
            return (400, "Bad Request", "{\"status\":\"error\",\"error\":\"missing query field\"}".to_string());
        };
        let Some(ref model) = st.model else {
            return (400, "Bad Request", "{\"status\":\"error\",\"error\":\"no Q14.18 model loaded for /v1/arkql\"}".to_string());
        };
        let (nl, nh, cur_wkv) = match export_live_model_wkv_q18(model) {
            Ok(v) => v,
            Err(e) => return (400, "Bad Request", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e))),
        };
        if st.arkql.is_none() {
            match arkql_engine::ArkqlLiveEngine::new(
                nl,
                nh,
                cur_wkv,
                None,
                Vec::new(),
                st.asset_dir_canon.clone(),
            ) {
                Ok(eng) => st.arkql = Some(eng),
                Err(e) => return (500, "Internal Server Error", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e.to_string()))),
            }
        } else if let Some(ref mut eng) = st.arkql {
            if eng.n_layers != nl || eng.n_heads != nh {
                match arkql_engine::ArkqlLiveEngine::new(
                    nl,
                    nh,
                    cur_wkv,
                    None,
                    Vec::new(),
                    st.asset_dir_canon.clone(),
                ) {
                    Ok(new_eng) => *eng = new_eng,
                    Err(e) => return (500, "Internal Server Error", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e.to_string()))),
                }
            } else if eng.wkv_q18 != cur_wkv {
                eng.wkv_q18 = cur_wkv;
                eng.active_patches.clear();
                eng.savepoints.clear();
            }
        }
        let eng = st.arkql.as_mut().unwrap();
        match eng.execute_script_json(&query) {
            Ok(js) => {
                if let Err(e) = import_live_model_wkv_q18(model, &eng.wkv_q18) {
                    return (500, "Internal Server Error", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e)));
                }
                return (200, "OK", js);
            }
            Err(e) => {
                let code = match e {
                    arkql_engine::ArkqlError::SecurityViolation(_) => 403,
                    arkql_engine::ArkqlError::IntegrityMismatch(_) => 409,
                    _ => 400,
                };
                return (code, "ARKQL Error", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e.to_string())));
            }
        }
    }

    if path == "/v1/step" {
        if method != "POST" {
            return (405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/step\"}".to_string());
        }
        let Some(ref model) = st.model else {
            return (400, "Bad Request", "{\"status\":\"error\",\"error\":\"no Q14.18 model loaded\"}".to_string());
        };
        let t0 = Instant::now();
        if let Some(op_str) = json_extract_string(body, "state_op") {
            let op_code = match op_str.as_str() {
                "reset" => ARKON_STATE_OP_RESET,
                "snapshot_save" => ARKON_STATE_OP_SNAPSHOT_SAVE,
                "snapshot_rollback" => ARKON_STATE_OP_SNAPSHOT_ROLLBACK,
                "sherman_morrison_unread" => ARKON_STATE_OP_SHERMAN_MORRISON_UNREAD,
                _ => -1,
            };
            if op_code >= 0 {
                for &slot_id in &model.layer_slots {
                    unsafe {
                        let _ = arkon_hal_state_op(op_code, slot_id, std::ptr::null_mut(), 0);
                    }
                }
            }
        }

        let d_m = model.layer_params[0].d_model as usize;
        let c_att = model.layer_params[0].c_att as usize;
        let n_head = model.layer_params[0].n_head as usize;
        let skip_mode = json_extract_i64(body, "skip_mode").unwrap_or(1) as i32;
        let return_full_x = body.contains("\"return_full_x\":true")
            || body.contains("\"return_full_x\": true")
            || json_extract_i64(body, "return_full_x").unwrap_or(0) != 0;

        if let Some(arkt_path) = json_extract_string(body, "arkt_path") {
            let vp = match validate_daemon_file_path(st.asset_dir_canon.as_deref(), &arkt_path, &["arkt", "bin"]) {
                Ok(p) => p,
                Err(err_resp) => return err_resp,
            };
            let (t_steps, d_tok, x0_q16) = match load_arkt_tokens_q16(&vp) {
                Ok(v) => v,
                Err(e) => {
                    return (400, "Bad Request", format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&e)));
                }
            };
            if d_tok != d_m {
                return (400, "Bad Request", "{\"status\":\"error\",\"error\":\"d_model mismatch\"}".to_string());
            }
            let mut x_seq_out = vec![0i64; t_steps * d_m];
            let mut sum_act: i64 = 0;
            let mut sum_tot: i64 = 0;
            let rc = unsafe {
                arkon_hal_run_sequence_q14_18(
                    model.layer_slots.as_ptr(),
                    model.layer_slots.len() as i32,
                    x0_q16.as_ptr(),
                    t_steps as i32,
                    d_m as i32,
                    c_att as i32,
                    skip_mode,
                    x_seq_out.as_mut_ptr(),
                    &mut sum_act,
                    &mut sum_tot,
                )
            };
            if rc != 0 {
                return (500, "Internal Server Error", format!("{{\"status\":\"error\",\"rc\":{}}}", rc));
            }
            let last_x = &x_seq_out[(t_steps - 1) * d_m..t_steps * d_m];
            let last_slot = *model.layer_slots.last().unwrap();
            let st_bytes = n_head * 64 * 64 * 4;
            let mut s_buf = Aligned64Buf::new_zeroed(st_bytes);
            unsafe {
                let _ = arkon_hal_state_op(ARKON_STATE_OP_EXPORT_Q18, last_slot, s_buf.as_mut_ptr(), st_bytes);
            }
            let state_sha = sha256_hex(s_buf.as_slice());
            let elapsed_us = intfmt::scaled(t0.elapsed().as_nanos(), 1_000, 2);
            let head_str = last_x.iter().take(8).map(|v| v.to_string()).collect::<Vec<_>>().join(",");
            let sp_pct = if sum_tot > 0 {
                intfmt::pct3((sum_tot - sum_act).max(0) as u64, sum_tot as u64)
            } else {
                intfmt::Fixed::from("0.000".to_string())
            };
            let full_field = if return_full_x {
                format!(",\"x_out_q16\":[{}]", last_x.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
            } else {
                String::new()
            };
            let resp = format!(
                "{{\"status\":\"ok\",\"layers_executed\":{},\"t_steps\":{},\"skip_mode\":{},\"ffn_sparsity_pct\":{:.3},\"last_layer_state_q18_sha256\":\"{}\",\"x_out_head8_q16\":[{}]{},\"elapsed_us\":{:.2}}}",
                model.layer_slots.len(),
                t_steps,
                skip_mode,
                sp_pct,
                state_sha,
                head_str,
                full_field,
                elapsed_us
            );
            return (200, "OK", resp);
        }

        let mut x_cur = vec![0i64; d_m];
        if let Some(vals) = json_extract_i64_array(body, "x_q16") {
            for (i, &v) in vals.iter().take(d_m).enumerate() {
                x_cur[i] = v;
            }
        } else {
            let seed = json_extract_i64(body, "token_id").unwrap_or(187);
            for i in 0..d_m {
                x_cur[i] = (((seed.wrapping_mul(1103515245).wrapping_add((i as i64) * 12345)) >> 8) & 0xFFFF) - 32768;
            }
        }

        let mut x_nxt = vec![0i64; d_m];
        let mut vf_a = vec![0i64; c_att];
        let mut vf_b = vec![0i64; c_att];
        let mut vf_in: *const i64 = std::ptr::null();
        let mut stats = ArkonHalQ1418Stats::default();
        let mut sum_act: i64 = 0;
        let mut sum_tot: i64 = 0;

        for (li, &slot_id) in model.layer_slots.iter().enumerate() {
            let vf_out_ptr = if li % 2 == 0 { vf_a.as_mut_ptr() } else { vf_b.as_mut_ptr() };
            let rc = unsafe {
                arkon_hal_step_q14_18(
                    slot_id,
                    x_cur.as_ptr(),
                    vf_in,
                    x_nxt.as_mut_ptr(),
                    vf_out_ptr,
                    skip_mode,
                    &mut stats,
                )
            };
            if rc != 0 {
                return (500, "Internal Server Error", format!("{{\"status\":\"error\",\"rc\":{}}}", rc));
            }
            sum_act += stats.active_ffn_rows as i64;
            sum_tot += stats.total_ffn_rows as i64;
            std::mem::swap(&mut x_cur, &mut x_nxt);
            vf_in = vf_out_ptr as *const i64;
        }

        let last_slot = *model.layer_slots.last().unwrap();
        let st_bytes = n_head * 64 * 64 * 4;
        let mut s_buf = Aligned64Buf::new_zeroed(st_bytes);
        unsafe {
            let _ = arkon_hal_state_op(ARKON_STATE_OP_EXPORT_Q18, last_slot, s_buf.as_mut_ptr(), st_bytes);
        }
        let state_sha = sha256_hex(s_buf.as_slice());
        let elapsed_us = intfmt::scaled(t0.elapsed().as_nanos(), 1_000, 2);
        let head_str = x_cur
            .iter()
            .take(8)
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let sp_pct = if sum_tot > 0 {
            intfmt::pct3((sum_tot - sum_act).max(0) as u64, sum_tot as u64)
        } else {
            intfmt::Fixed::from("0.000".to_string())
        };
        let full_field = if return_full_x {
            format!(",\"x_out_q16\":[{}]", x_cur.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))
        } else {
            String::new()
        };

        let resp = format!(
            "{{\"status\":\"ok\",\"layers_executed\":{},\"skip_mode\":{},\"ffn_sparsity_pct\":{:.3},\"last_layer_state_q18_sha256\":\"{}\",\"x_out_head8_q16\":[{}]{},\"step_count\":{},\"elapsed_us\":{:.2}}}",
            model.layer_slots.len(),
            skip_mode,
            sp_pct,
            state_sha,
            head_str,
            full_field,
            stats.step_count,
            elapsed_us
        );
        return (200, "OK", resp);
    }

    (404, "Not Found", format!("{{\"status\":\"not_found\",\"path\":\"{}\"}}", json_escape(path)))
}

#[derive(Clone, Copy, Default)]
struct HealthSnapshot {
    loaded_q14_18_layers: usize,
    mosaic_2x2_loaded: bool,
    tokenizer_loaded: bool,
    is_arkpwr03: bool,
    is_causal_r2l_zero: bool,
    arkpwr_flags: u32,
    active_threads_t1: i32,
    active_threads_pf: i32,
    pool_max_threads: i32,
    autotune_t1_4_us: u64,
    autotune_t1_max_us: u64,
    autotune_pf_4_us: u64,
    autotune_pf_max_us: u64,
    autotune_probe_kib: u32,
    early_exit_hits_last: u64,
    early_exit_total_last: u64,
    early_exit_hits_cum: u64,
    early_exit_total_cum: u64,
    pad_cache_hits_cum: u64,
    r_pending_toks: i32,
    host_ram_mib: u64,
    swork_i16: bool,
    arena_mapped_bytes: usize,
    arena_budget_bytes: usize,
    slot_pool_live: usize,
    slot_pool_recycled: u64,
    rosa_bytes: usize,
    rosa_scopes: usize,
    imprints_count: usize,
}

struct DaemonTelemetry {
    boot_instant: Instant,
    requests_served: AtomicU64,
    mosaic_2x2_loaded: AtomicBool,
    snap: Mutex<HealthSnapshot>,
    engine_busy: AtomicBool,
    should_shutdown: AtomicBool,
}

impl DaemonTelemetry {
    fn snapshot_health_json(&self) -> String {
        let up_ms = intfmt::ms3(self.boot_instant.elapsed().as_micros() as u64);
        let reqs = self.requests_served.load(Ordering::Acquire);
        let busy = self.engine_busy.load(Ordering::Acquire);
        let s = *self.snap.lock().unwrap_or_else(|e| e.into_inner());
        let unpadded_sft = (s.arkpwr_flags & arkond_cmd::ARKPWR03_FLAG_UNPADDED_SFT) != 0;
        let emb_i4_g32 = (s.arkpwr_flags & arkond_cmd::ARKPWR03_FLAG_EMB_I4_G32) != 0;
        format!(
            "{{\"status\":\"ok\",\"daemon\":\"arkond\",\"version\":\"{}\",\"zero_python\":true,\"zero_crates\":true,\"zero_float_elf\":true,\"non_blocking_health\":true,\"engine_busy\":{},\"pid\":{},\"uptime_ms\":{:.3},\"requests_served\":{},\"loaded_q14_18_layers\":{},\"mosaic_2x2_loaded\":{},\"arktok02_loaded\":{},\"is_arkpwr03\":{},\"causal_r2l_zero\":{},\"arkpwr_flags\":{},\"container_schema\":\"{}\",\"arkpwr_profile\":\"{}\",\"unpadded_sft\":{},\"emb_i4_g32\":{},\"swork_i16\":{},\"pad_cache_hits_cum\":{},\"r_pending_toks\":{},\"host_ram_mib\":{},\"active_threads_t1\":{},\"active_threads_pf\":{},\"pool_max_threads\":{},\"autotune_t1_4_us\":{},\"autotune_t1_max_us\":{},\"autotune_pf_4_us\":{},\"autotune_pf_max_us\":{},\"autotune_probe_kib\":{},\"early_exit_hits\":{},\"early_exit_total\":{},\"early_exit_hits_cum\":{},\"early_exit_total_cum\":{},\"arena_mapped_bytes\":{},\"arena_budget_bytes\":{},\"slot_pool_live\":{},\"slot_pool_recycled\":{},\"rosa_bytes\":{},\"rosa_scopes\":{},\"imprints_count\":{}}}",
            env!("CARGO_PKG_VERSION"),
            if busy { "true" } else { "false" },
            std::process::id(),
            up_ms,
            reqs,
            s.loaded_q14_18_layers,
            if s.mosaic_2x2_loaded { "true" } else { "false" },
            if s.tokenizer_loaded { "true" } else { "false" },
            if s.is_arkpwr03 { "true" } else { "false" },
            if s.is_causal_r2l_zero { "true" } else { "false" },
            s.arkpwr_flags,
            arkond_cmd::arkpwr_schema_name(s.arkpwr_flags),
            arkond_cmd::arkpwr_profile_name(s.arkpwr_flags),
            if unpadded_sft { "true" } else { "false" },
            if emb_i4_g32 { "true" } else { "false" },
            if s.swork_i16 { "true" } else { "false" },
            s.pad_cache_hits_cum,
            s.r_pending_toks,
            s.host_ram_mib,
            s.active_threads_t1,
            s.active_threads_pf,
            s.pool_max_threads,
            s.autotune_t1_4_us,
            s.autotune_t1_max_us,
            s.autotune_pf_4_us,
            s.autotune_pf_max_us,
            s.autotune_probe_kib,
            s.early_exit_hits_last,
            s.early_exit_total_last,
            s.early_exit_hits_cum,
            s.early_exit_total_cum,
            s.arena_mapped_bytes,
            s.arena_budget_bytes,
            s.slot_pool_live,
            s.slot_pool_recycled,
            s.rosa_bytes,
            s.rosa_scopes,
            s.imprints_count
        )
    }

    fn sync_from_state(&self, st: &DaemonState) {
        let mut next = HealthSnapshot {
            loaded_q14_18_layers: st.model.as_ref().map(|m| m.layer_params.len()).unwrap_or(0),
            mosaic_2x2_loaded: st.mosaic_session.is_some(),
            tokenizer_loaded: st.mosaic_session.as_ref().map(|ms| ms.has_tokenizer()).unwrap_or(false),
            arena_mapped_bytes: st.arena.current_mapped_bytes(),
            arena_budget_bytes: st.arena.arena_budget_bytes,
            slot_pool_live: st.slot_pool.live_count(),
            slot_pool_recycled: st.slot_pool.total_recycled_count(),
            rosa_bytes: st.rosa.num_bytes(),
            rosa_scopes: st.rosa.num_scopes(),
            imprints_count: st.imprints.len(),
            ..HealthSnapshot::default()
        };
        if let Some(ref ms) = st.mosaic_session {
            next.is_arkpwr03 = ms.is_arkpwr03;
            next.is_causal_r2l_zero = ms.is_causal_r2l_zero;
            next.arkpwr_flags = ms.arkpwr_flags;
            next.swork_i16 = ms.enable_swork_i16;
            next.pad_cache_hits_cum = ms.total_pad_cache_hits;
            next.r_pending_toks = ms.current_pending_r_toks();
            next.host_ram_mib = ms.host_ram_mib;
            next.active_threads_t1 = ms.active_threads_t1;
            next.active_threads_pf = ms.active_threads_pf;
            next.pool_max_threads = ms.pool_max_threads;
            next.autotune_t1_4_us = ms.autotune_t1_4_us;
            next.autotune_t1_max_us = ms.autotune_t1_max_us;
            next.autotune_pf_4_us = ms.autotune_pf_4_us;
            next.autotune_pf_max_us = ms.autotune_pf_max_us;
            next.autotune_probe_kib = ms.autotune_probe_kib;
            next.early_exit_hits_last = ms.last_ee_hits;
            next.early_exit_total_last = ms.last_ee_total;
            next.early_exit_hits_cum = ms.total_ee_hits;
            next.early_exit_total_cum = ms.total_ee_total;
        }
        self.mosaic_2x2_loaded.store(next.mosaic_2x2_loaded, Ordering::Release);
        *self.snap.lock().unwrap_or_else(|e| e.into_inner()) = next;
    }
}

enum SseEvent {
    Delta(String),
    Done(Result<&'static str, String>),
}

enum DaemonCmd {
    Json {
        method: String,
        path: String,
        body: String,
        resp_tx: mpsc::SyncSender<(u16, &'static str, String)>,
    },
    ChatStream {
        prompt: String,
        max_toks: usize,
        mode_ov: Option<i32>,
        calc_ov: Option<bool>,
        ee_ov: Option<bool>,
        spec_ov: Option<bool>,
        sw_ov: Option<bool>,
        pc_ov: Option<bool>,
        ee_thr_ov: Option<i32>,
        ee_min_rosa_ov: Option<i32>,
        ee_hi_conf_ov: Option<i32>,
        ee_margin_ov: Option<i32>,
        sft_ov: Option<bool>,
        sync_r_ov: Option<bool>,
        rep_pen_ov: Option<i32>,
        rep_win_ov: Option<usize>,
        stop_ov: Vec<String>,
        reset_state: bool,
        cancel_flag: Arc<AtomicBool>,
        event_tx: mpsc::SyncSender<SseEvent>,
    },
    Shutdown,
}

fn write_http_sse_start(stream: &mut TcpStream) -> bool {
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_http_sse_chunk(stream: &mut TcpStream, delta: &str) -> bool {
    let frame = format!(
        "data: {{\"id\":\"chatcmpl-arkond-v3\",\"object\":\"chat.completion.chunk\",\"model\":\"arkon-mosaic-2x2-q14.18\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
        json_escape(delta)
    );
    stream.write_all(frame.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_http_sse_finish(stream: &mut TcpStream, finish_reason: &str) {
    let frame = format!(
        "data: {{\"id\":\"chatcmpl-arkond-v3\",\"object\":\"chat.completion.chunk\",\"model\":\"arkon-mosaic-2x2-q14.18\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
        json_escape(finish_reason)
    );
    let _ = stream.write_all(frame.as_bytes());
    let _ = stream.flush();
}

fn write_http_sse_done(stream: &mut TcpStream) {
    let _ = stream.write_all(b"data: [DONE]\n\n");
    let _ = stream.flush();
}

fn handle_sse_chat_request(
    stream: &mut TcpStream,
    body: &str,
    tel_w: &DaemonTelemetry,
    tx_w: &mpsc::SyncSender<DaemonCmd>,
) {
    let ov = parse_chat_req_overrides(body);
    if !tel_w.mosaic_2x2_loaded.load(Ordering::Acquire) {
        write_http_json(stream, 400, "Bad Request", "{\"status\":\"error\",\"error\":\"no --mosaic .arkpwr2 session mounted\"}");
        return;
    }
    let (etx, erx) = mpsc::sync_channel::<SseEvent>(32);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    if tx_w
        .try_send(DaemonCmd::ChatStream {
            prompt: ov.prompt,
            max_toks: ov.max_toks,
            mode_ov: ov.mode_ov,
            calc_ov: ov.calc_ov,
            ee_ov: ov.ee_ov,
            spec_ov: ov.spec_ov,
            sw_ov: ov.sw_ov,
            pc_ov: ov.pad_cache_ov,
            ee_thr_ov: ov.ee_thr_ov,
            ee_min_rosa_ov: ov.ee_min_rosa_ov,
            ee_hi_conf_ov: ov.ee_hi_conf_ov,
            ee_margin_ov: ov.ee_margin_ov,
            sft_ov: ov.sft_ov,
            sync_r_ov: ov.sync_r_ov,
            rep_pen_ov: ov.rep_pen_ov,
            rep_win_ov: ov.rep_win_ov,
            stop_ov: ov.stop_ov,
            reset_state: ov.do_reset,
            cancel_flag: Arc::clone(&cancel_flag),
            event_tx: etx,
        })
        .is_err()
    {
        write_http_json(stream, 503, "Service Unavailable", "{\"status\":\"error\",\"error\":\"engine queue full\"}");
        return;
    }
    if write_http_sse_start(stream) {
        for ev in erx {
            match ev {
                SseEvent::Delta(d) => {
                    if !write_http_sse_chunk(stream, &d) {
                        cancel_flag.store(true, Ordering::Release);
                        break;
                    }
                }
                SseEvent::Done(Ok(fin_reason)) => {
                    write_http_sse_finish(stream, fin_reason);
                    write_http_sse_done(stream);
                    break;
                }
                SseEvent::Done(Err(err_s)) => {
                    let _ = write_http_sse_chunk(stream, &format!("[ERROR: {}]", err_s));
                    write_http_sse_finish(stream, "stop");
                    write_http_sse_done(stream);
                    break;
                }
            }
        }
    } else {
        cancel_flag.store(true, Ordering::Release);
    }
}

fn wake_listener(local_addr: std::net::SocketAddr) {
    let target = if local_addr.ip().is_unspecified() {
        std::net::SocketAddr::from(([127, 0, 0, 1], local_addr.port()))
    } else {
        local_addr
    };
    let _ = TcpStream::connect_timeout(&target, std::time::Duration::from_millis(250));
}

fn cmd_serve(
    bind_addr: &str,
    asset_dir: Option<&Path>,
    weights_path: Option<&Path>,
    mosaic_path: Option<&Path>,
    tokenizer_path: Option<&Path>,
    unit_cartridge_path: Option<&Path>,
    spec_draft: bool,
    early_exit: bool,
    swork_i16: bool,
    enable_pad_cache: bool,
    ee_thresh_lp_q18: i32,
    ee_min_rosa_q18: i32,
    ee_hi_conf_opt: Option<i32>,
    ee_margin_opt: Option<i32>,
    n_threads: i32,
    max_requests: Option<u64>,
    api_key_opt: Option<String>,
) -> Result<(), String> {
    let api_key_shared: Option<Arc<String>> = api_key_opt
        .or_else(|| env::var("ARKOND_API_KEY").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(Arc::new);
    let boot_instant = Instant::now();
    let listener = TcpListener::bind(bind_addr)
        .map_err(|e| format!("TcpListener::bind({}) failed: {}", bind_addr, e))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {}", e))?;

    let telemetry = Arc::new(DaemonTelemetry {
        boot_instant,
        requests_served: AtomicU64::new(0),
        mosaic_2x2_loaded: AtomicBool::new(false),
        snap: Mutex::new(HealthSnapshot {
            arena_budget_bytes: DEFAULT_ARENA_BUDGET_BYTES,
            ..HealthSnapshot::default()
        }),
        engine_busy: AtomicBool::new(false),
        should_shutdown: AtomicBool::new(false),
    });

    // Bounded engine command channel (`sync_channel(4)`) -> instant HTTP `503` under saturation.
    // All non-Send FFI handles (`NativeMosaicSession`, `MountedQ1418Model`) live EXCLUSIVELY on this single owner thread!
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<DaemonCmd>(4);
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let asset_dir_owned = asset_dir.map(|p| p.to_path_buf());
    let weights_owned = weights_path.map(|p| p.to_path_buf());
    let mosaic_owned = mosaic_path.map(|p| p.to_path_buf());
    let tok_owned = tokenizer_path.map(|p| p.to_path_buf());
    let unit_owned = unit_cartridge_path.map(|p| p.to_path_buf());
    let tel_eng = Arc::clone(&telemetry);

    let engine_thread = thread::Builder::new()
        .name("arkond-engine".to_string())
        .spawn(move || {
            let init_res = (|| -> Result<DaemonState, String> {
                let mut arena = ArkonMmapArena::new(DEFAULT_ARENA_BUDGET_BYTES, 2, 1);
                let mut rosa = AlphabetRosa256::with_capacity(4096);
                let mut imprints = Vec::new();
                if let Some(ref dir) = asset_dir_owned {
                    if let Ok(rd) = fs::read_dir(dir) {
                        let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
                        paths.sort();
                        for p in paths {
                            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("slot");
                            if ext == "arkplug" || ext == "arkdb" {
                                let _ = arena.register_file(stem, &p);
                            } else if ext == "arkimprint" {
                                if let Ok(imp) = ArkImprintSummary::load_from_path(&p) {
                                    imprints.push(imp);
                                }
                            } else if matches!(ext, "rosa" | "txt" | "md" | "rs" | "py" | "c") {
                                if let Ok(bytes) = fs::read(&p) {
                                    rosa.ingest_scope(stem, &bytes);
                                }
                            }
                        }
                    }
                }
                let model = match weights_owned {
                    Some(ref wp) => Some(MountedQ1418Model::open_and_load(wp, 0)?),
                    None => None,
                };
                let mosaic_session = match mosaic_owned {
                    Some(ref mp) => {
                        let mut ms = arkond_cmd::NativeMosaicSession::open_arkpwr02_mmap(mp, n_threads)?;
                        if let Some(ref tp) = tok_owned {
                            ms.attach_tokenizer_file(tp)?;
                        }
                        if let Some(ref up) = unit_owned {
                            let _ = ms.attach_unit_cartridge(up)?;
                        }
                        ms.enable_spec_draft = spec_draft;
                        ms.enable_early_exit = early_exit;
                        ms.enable_pad_cache = enable_pad_cache;
                        if swork_i16 {
                            ms.set_swork_i16(true)?;
                        }
                        ms.ee_thresh_lp_q18 = ee_thresh_lp_q18;
                        ms.ee_min_rosa_q18 = ee_min_rosa_q18;
                        if let Some(hc) = ee_hi_conf_opt {
                            ms.ee_hi_conf_q18 = hc;
                        }
                        if let Some(mg) = ee_margin_opt {
                            ms.ee_margin_q18 = mg;
                        }
                        Some(ms)
                    }
                    None => None,
                };
                let asset_dir_canon = asset_dir_owned.as_deref().and_then(|d| fs::canonicalize(d).ok());
                Ok(DaemonState {
                    boot_instant,
                    asset_dir_canon,
                    arena,
                    slot_pool: arkond_cmd::SlotPool::with_fixed_capacity(64),
                    slot_handles: Vec::with_capacity(64),
                    rosa,
                    imprints,
                    episodes_v3: Vec::new(),
                    model,
                    arkql: None,
                    mosaic_session,
                    should_shutdown: false,
                })
            })();

            let mut state = match init_res {
                Ok(st) => {
                    tel_eng.sync_from_state(&st);
                    let _ = ready_tx.send(Ok(()));
                    st
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };

            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    DaemonCmd::Shutdown => {
                        state.should_shutdown = true;
                        break;
                    }
                    DaemonCmd::Json { method, path, body, resp_tx } => {
                        tel_eng.engine_busy.store(true, Ordering::Release);
                        let resp = handle_daemon_request(&mut state, &method, &path, &body);
                        tel_eng.sync_from_state(&state);
                        if state.should_shutdown {
                            tel_eng.should_shutdown.store(true, Ordering::SeqCst);
                        }
                        tel_eng.engine_busy.store(false, Ordering::Release);
                        let _ = resp_tx.send(resp);
                        if state.should_shutdown {
                            break;
                        }
                    }
                    DaemonCmd::ChatStream { prompt, max_toks, mode_ov, calc_ov, ee_ov, spec_ov, sw_ov, pc_ov, ee_thr_ov, ee_min_rosa_ov, ee_hi_conf_ov, ee_margin_ov, sft_ov, sync_r_ov, rep_pen_ov, rep_win_ov, stop_ov, reset_state, cancel_flag, event_tx } => {
                        tel_eng.engine_busy.store(true, Ordering::Release);
                        let stream_res = if let Some(ref mut ms) = state.mosaic_session {
                            if reset_state {
                                ms.reset_session();
                            }
                            let prev_mode = ms.mode_override;
                            let prev_calc = ms.enable_calc_shunt;
                            let prev_ee = ms.enable_early_exit;
                            let prev_spec = ms.enable_spec_draft;
                            let prev_sw = ms.enable_swork_i16;
                            let prev_pc = ms.enable_pad_cache;
                            let prev_ee_thr = ms.ee_thresh_lp_q18;
                            let prev_ee_min_rosa = ms.ee_min_rosa_q18;
                            let prev_ee_hi_conf = ms.ee_hi_conf_q18;
                            let prev_ee_margin = ms.ee_margin_q18;
                            let prev_sft = ms.sft_align_override;
                            let prev_sync_r = ms.sync_r_override;
                            let prev_rep_pen = ms.rep_penalty_q18;
                            let prev_rep_win = ms.rep_window;
                            let prev_stops = std::mem::take(&mut ms.stop_seqs);
                            if !stop_ov.is_empty() {
                                ms.stop_seqs = stop_ov;
                            }
                            if mode_ov.is_some() {
                                ms.mode_override = mode_ov;
                            }
                            if let Some(cs) = calc_ov {
                                ms.enable_calc_shunt = cs;
                            }
                            if let Some(ee) = ee_ov {
                                ms.enable_early_exit = ee;
                            }
                            if let Some(sp) = spec_ov {
                                ms.enable_spec_draft = sp;
                            }
                            if let Some(sw) = sw_ov {
                                let _ = ms.set_swork_i16(sw);
                            }
                            if let Some(pc) = pc_ov {
                                ms.enable_pad_cache = pc;
                            }
                            if let Some(th) = ee_thr_ov {
                                ms.ee_thresh_lp_q18 = th;
                            }
                            if let Some(mr) = ee_min_rosa_ov {
                                ms.ee_min_rosa_q18 = mr;
                            }
                            if let Some(hc) = ee_hi_conf_ov {
                                ms.ee_hi_conf_q18 = hc;
                            }
                            if let Some(mg) = ee_margin_ov {
                                ms.ee_margin_q18 = mg;
                            }
                            if let Some(sa) = sft_ov {
                                ms.sft_align_override = Some(sa);
                            }
                            if let Some(sr) = sync_r_ov {
                                ms.sync_r_override = Some(sr);
                            }
                            if let Some(rp) = rep_pen_ov {
                                ms.rep_penalty_q18 = rp;
                            }
                            if let Some(rw) = rep_win_ov {
                                ms.rep_window = rw;
                            }
                            let res = ms.generate_reply_stream_cancellable(
                                &prompt,
                                max_toks,
                                false,
                                || cancel_flag.load(Ordering::Acquire) || tel_eng.should_shutdown.load(Ordering::Acquire),
                                |delta| {
                                    if event_tx.send(SseEvent::Delta(delta.to_string())).is_err() {
                                        cancel_flag.store(true, Ordering::Release);
                                    }
                                },
                            );
                            let fin_reason = if ms.last_stopped_on_eos { "stop" } else { "length" };
                            ms.mode_override = prev_mode;
                            ms.enable_calc_shunt = prev_calc;
                            ms.enable_early_exit = prev_ee;
                            ms.enable_spec_draft = prev_spec;
                            if sw_ov.is_some() && ms.enable_swork_i16 != prev_sw {
                                let _ = ms.set_swork_i16(prev_sw);
                            }
                            ms.enable_pad_cache = prev_pc;
                            ms.ee_thresh_lp_q18 = prev_ee_thr;
                            ms.ee_min_rosa_q18 = prev_ee_min_rosa;
                            ms.ee_hi_conf_q18 = prev_ee_hi_conf;
                            ms.ee_margin_q18 = prev_ee_margin;
                            ms.sft_align_override = prev_sft;
                            ms.sync_r_override = prev_sync_r;
                            ms.rep_penalty_q18 = prev_rep_pen;
                            ms.rep_window = prev_rep_win;
                            ms.stop_seqs = prev_stops;
                            res.map(|_| fin_reason)
                        } else {
                            Err("no --mosaic .arkpwr2 session mounted".to_string())
                        };
                        tel_eng.sync_from_state(&state);
                        tel_eng.engine_busy.store(false, Ordering::Release);
                        let _ = event_tx.send(SseEvent::Done(stream_res));
                    }
                }
            }
        })
        .map_err(|e| format!("Failed to spawn engine thread: {}", e))?;

    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            let _ = engine_thread.join();
            return Err(e);
        }
        Err(_) => {
            let _ = engine_thread.join();
            return Err("Engine thread exited before signaling readiness".to_string());
        }
    }

    println!("ARKOND_READY http://{}", local_addr);
    let _ = std::io::stdout().flush();

    // Bounded pool of 4 HTTP worker threads + max 16 queued sockets (`0` unbounded thread spawning on 4 GB RAM!)
    let conn_q: Arc<(Mutex<VecDeque<TcpStream>>, Condvar)> =
        Arc::new((Mutex::new(VecDeque::with_capacity(16)), Condvar::new()));
    let mut workers = Vec::with_capacity(4);
    for wi in 0..4 {
        let q_w = Arc::clone(&conn_q);
        let tel_w = Arc::clone(&telemetry);
        let tx_w = cmd_tx.clone();
        let key_w = api_key_shared.clone();
        let handle = thread::Builder::new()
            .name(format!("arkond-http-{}", wi))
            .spawn(move || {
                loop {
                    let stream_opt = {
                        let (lk, cv) = &*q_w;
                        let mut guard = lk.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.is_empty() && !tel_w.should_shutdown.load(Ordering::Acquire) {
                            guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        guard.pop_front()
                    };
                    let Some(mut stream) = stream_opt else {
                        if tel_w.should_shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        continue;
                    };
                    if tel_w.should_shutdown.load(Ordering::Acquire) {
                        continue;
                    }
                    let _ = stream.set_nodelay(true);
                    let req = read_http_request(&mut stream);
                    let req_num = tel_w.requests_served.fetch_add(1, Ordering::AcqRel) + 1;
                    match req {
                        Ok((method, path, auth_tok, body)) => {
                            // Fast-path `< 1 ms` lock-free `/v1/health` and `/v1/models` directly from atomics!
                            if path == "/v1/health" {
                                let js = tel_w.snapshot_health_json();
                                write_http_json(&mut stream, 200, "OK", &js);
                            } else if path == "/v1/models" {
                                write_http_json(
                                    &mut stream,
                                    200,
                                    "OK",
                                    "{\"object\":\"list\",\"data\":[{\"id\":\"arkond-local\",\"object\":\"model\",\"created\":0,\"owned_by\":\"arkon\",\"context_window\":65536,\"aliases\":[\"default\",\"arkon-mosaic-2x2-q14.18\"]}]}",
                                );
                            } else if let Some(ref req_key) = key_w {
                                let ok_auth = auth_tok
                                    .as_deref()
                                    .map(|t| ct_eq_bytes(t.as_bytes(), req_key.as_bytes()))
                                    .unwrap_or(false);
                                if !ok_auth {
                                    write_http_json(&mut stream, 401, "Unauthorized", "{\"status\":\"error\",\"error\":\"invalid or missing API key\"}");
                                } else if path == "/v1/shutdown" && method != "POST" {
                                    write_http_json(&mut stream, 405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/shutdown\"}");
                                } else if path == "/v1/shutdown" && method == "POST" {
                                    let (rtx, rrx) = mpsc::sync_channel(1);
                                    let _ = tx_w.try_send(DaemonCmd::Json { method, path, body, resp_tx: rtx });
                                    tel_w.should_shutdown.store(true, Ordering::SeqCst);
                                    let _ = rrx.recv_timeout(std::time::Duration::from_millis(250));
                                    write_http_json(&mut stream, 200, "OK", "{\"status\":\"ok\",\"shutting_down\":true}");
                                    q_w.1.notify_all();
                                    wake_listener(local_addr);
                                } else if path == "/v1/chat/completions" && method != "POST" {
                                    write_http_json(&mut stream, 405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/chat/completions\"}");
                                } else if path == "/v1/chat/completions" && json_extract_bool(&body, "stream").unwrap_or(false) {
                                    handle_sse_chat_request(&mut stream, &body, &tel_w, &tx_w);
                                } else {
                                    let (rtx, rrx) = mpsc::sync_channel(1);
                                    match tx_w.try_send(DaemonCmd::Json { method, path, body, resp_tx: rtx }) {
                                        Ok(()) => match rrx.recv_timeout(std::time::Duration::from_secs(300)) {
                                            Ok((code, st_txt, js)) => write_http_json(&mut stream, code, st_txt, &js),
                                            Err(_) => write_http_json(&mut stream, 504, "Gateway Timeout", "{\"status\":\"error\",\"error\":\"engine request timeout\"}"),
                                        },
                                        Err(_) => write_http_json(&mut stream, 503, "Service Unavailable", "{\"status\":\"error\",\"error\":\"engine queue full\"}"),
                                    }
                                }
                            } else if path == "/v1/shutdown" && method != "POST" {
                                write_http_json(&mut stream, 405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/shutdown\"}");
                            } else if path == "/v1/shutdown" && method == "POST" {
                                let (rtx, rrx) = mpsc::sync_channel(1);
                                let _ = tx_w.try_send(DaemonCmd::Json { method, path, body, resp_tx: rtx });
                                tel_w.should_shutdown.store(true, Ordering::SeqCst);
                                let _ = rrx.recv_timeout(std::time::Duration::from_millis(250));
                                write_http_json(&mut stream, 200, "OK", "{\"status\":\"ok\",\"shutting_down\":true}");
                                q_w.1.notify_all();
                                wake_listener(local_addr);
                            } else if path == "/v1/chat/completions" && method != "POST" {
                                write_http_json(&mut stream, 405, "Method Not Allowed", "{\"status\":\"error\",\"error\":\"use POST /v1/chat/completions\"}");
                            } else if path == "/v1/chat/completions"
                                && json_extract_bool(&body, "stream").unwrap_or(false)
                            {
                                handle_sse_chat_request(&mut stream, &body, &tel_w, &tx_w);
                            } else {
                                let (rtx, rrx) = mpsc::sync_channel(1);
                                match tx_w.try_send(DaemonCmd::Json { method, path, body, resp_tx: rtx }) {
                                    Ok(()) => match rrx.recv_timeout(std::time::Duration::from_secs(300)) {
                                        Ok((code, st_txt, js)) => write_http_json(&mut stream, code, st_txt, &js),
                                        Err(_) => write_http_json(&mut stream, 504, "Gateway Timeout", "{\"status\":\"error\",\"error\":\"engine request timeout\"}"),
                                    },
                                    Err(_) => write_http_json(&mut stream, 503, "Service Unavailable", "{\"status\":\"error\",\"error\":\"engine queue full\"}"),
                                }
                            }
                        }
                        Err((code, status_txt, msg)) => {
                            let err_js = format!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&msg));
                            write_http_json(&mut stream, code, status_txt, &err_js);
                        }
                    }
                    if let Some(lim) = max_requests {
                        if req_num >= lim {
                            tel_w.should_shutdown.store(true, Ordering::SeqCst);
                            let _ = tx_w.try_send(DaemonCmd::Shutdown);
                            q_w.1.notify_all();
                            wake_listener(local_addr);
                        }
                    }
                }
            })
            .map_err(|e| format!("Failed to spawn HTTP worker: {}", e))?;
        workers.push(handle);
    }

    for incoming in listener.incoming() {
        if telemetry.should_shutdown.load(Ordering::Acquire) {
            break;
        }
        match incoming {
            Ok(mut stream) => {
                if telemetry.should_shutdown.load(Ordering::Acquire) {
                    break;
                }
                let (lk, cv) = &*conn_q;
                let mut guard = lk.lock().unwrap_or_else(|e| e.into_inner());
                if guard.len() >= 16 {
                    drop(guard);
                    write_http_json(&mut stream, 503, "Service Unavailable", "{\"status\":\"error\",\"error\":\"connection queue full\"}");
                    continue;
                }
                guard.push_back(stream);
                cv.notify_one();
            }
            Err(_) => continue,
        }
    }

    telemetry.should_shutdown.store(true, Ordering::SeqCst);
    conn_q.1.notify_all();
    let _ = cmd_tx.try_send(DaemonCmd::Shutdown);
    drop(cmd_tx);
    for w in workers {
        let _ = w.join();
    }
    let _ = engine_thread.join();
    Ok(())
}

// ============================================================================
// 4B. v1.0.7 Pure-Integer `ARKR1418` Readout + Built-In `RWKV World` Byte-Trie
//     Zero-Python / Zero-Float Native `--generate` Mode
// ============================================================================

struct ByteTrieTokenizer {
    next_idx: Vec<i32>,   // [n_nodes * 256], -1 if no transition
    tok_at: Vec<i32>,     // [n_nodes], 0 if internal node else token_id 1..65535
    id_to_bytes: Vec<Vec<u8>>,
}

impl ByteTrieTokenizer {
    fn from_vocab_blob(raw_vocab: &[u8], vocab_size: usize) -> Result<Self, String> {
        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        let mut next_idx: Vec<i32> = vec![-1i32; 256];
        let mut tok_at: Vec<i32> = vec![0i32; 1];

        let mut cur = 0usize;
        while cur + 4 <= raw_vocab.len() {
            let tid = u16::from_le_bytes([raw_vocab[cur], raw_vocab[cur + 1]]) as usize;
            let blen = u16::from_le_bytes([raw_vocab[cur + 2], raw_vocab[cur + 3]]) as usize;
            cur += 4;
            if tid == 0 && blen == 0 {
                break;
            }
            if cur + blen > raw_vocab.len() {
                return Err("Truncated ARKR1418 embedded vocabulary table".to_string());
            }
            let bslice = &raw_vocab[cur..cur + blen];
            cur += blen;
            if tid > 0 && tid < vocab_size {
                id_to_bytes[tid] = bslice.to_vec();
                let mut node = 0usize;
                for &b in bslice {
                    let edge_off = node * 256 + (b as usize);
                    let nxt = next_idx[edge_off];
                    if nxt >= 0 {
                        node = nxt as usize;
                    } else {
                        let new_id = tok_at.len();
                        tok_at.push(0);
                        next_idx.resize((new_id + 1) * 256, -1i32);
                        next_idx[edge_off] = new_id as i32;
                        node = new_id;
                    }
                }
                tok_at[node] = tid as i32;
            }
        }
        Ok(Self { next_idx, tok_at, id_to_bytes })
    }

    fn encode_greedy(&self, text_bytes: &[u8]) -> Result<Vec<usize>, String> {
        let mut ids = Vec::with_capacity(text_bytes.len() / 2 + 4);
        let mut pos = 0usize;
        while pos < text_bytes.len() {
            let mut node = 0usize;
            let mut best_tid: i32 = 0;
            let mut best_len: usize = 0;
            let mut step = 0usize;
            while pos + step < text_bytes.len() {
                let b = text_bytes[pos + step];
                let nxt = self.next_idx[node * 256 + (b as usize)];
                if nxt < 0 {
                    break;
                }
                node = nxt as usize;
                step += 1;
                let tid = self.tok_at[node];
                if tid > 0 {
                    best_tid = tid;
                    best_len = step;
                }
            }
            if best_len == 0 {
                return Err(format!("Byte {:#04x} at offset {} not covered by vocabulary", text_bytes[pos], pos));
            }
            ids.push(best_tid as usize);
            pos += best_len;
        }
        Ok(ids)
    }

    fn decode_bytes(&self, tids: &[usize]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tids.len() * 4);
        for &tid in tids {
            if tid < self.id_to_bytes.len() {
                out.extend_from_slice(&self.id_to_bytes[tid]);
            }
        }
        out
    }
}

struct MountedArkReadout {
    _mmap: RawFileMmap,
    pub vocab_size: usize,
    pub d_model: usize,
    pub emb_bf16_ptr: *const u16,
    pub ln_out_w_q16: *const i32,
    pub ln_out_b_q16: *const i32,
    pub head_i8: *const i8,
    pub head_mult_q24: *const i64,
    pub head_rshift: *const i64,
    pub tokenizer: Option<ByteTrieTokenizer>,
}

impl MountedArkReadout {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed opening {}: {}", path.display(), e))?;
        let fsize = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if fsize < 64 {
            return Err("ARKR1418 file smaller than 64 bytes".to_string());
        }
        let mmap = RawFileMmap::map_readonly(file, fsize, true)?;
        let raw = mmap.as_slice();
        if &raw[0..8] != b"ARKR1418" {
            return Err("Invalid ARKR1418 magic header".to_string());
        }
        let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let vocab_size = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        let d_model = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let vocab_blob_bytes = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;
        if ver != 1 || vocab_size == 0 || vocab_size > 524_288 || d_model == 0 || d_model > 32_768 {
            return Err(format!("Invalid ARKR1418 header ver={} V={} D={}", ver, vocab_size, d_model));
        }

        let mut cur = 64usize;
        let mut take = |nb: usize| -> Result<*const u8, String> {
            let end = cur.checked_add(nb).ok_or_else(|| "ARKR1418 offset overflow".to_string())?;
            if end > fsize {
                return Err("ARKR1418 payload truncated".to_string());
            }
            let p = unsafe { raw.as_ptr().add(cur) };
            if !is_ptr_aligned64(p as usize) {
                return Err("Unaligned tensor in ARKR1418".to_string());
            }
            cur = align64(end);
            Ok(p)
        };

        let vd = vocab_size.checked_mul(d_model).ok_or_else(|| "V*D overflow".to_string())?;
        let emb_bf16_ptr = take(vd.checked_mul(2).ok_or("V*D*2 overflow")?)? as *const u16;
        let ln_out_w_q16 = take(d_model * 4)? as *const i32;
        let ln_out_b_q16 = take(d_model * 4)? as *const i32;
        let head_i8 = take(vd)? as *const i8;
        let head_mult_q24 = take(vocab_size * 8)? as *const i64;
        let head_rshift = take(vocab_size * 8)? as *const i64;

        let tokenizer = if vocab_blob_bytes > 0 {
            let vptr = take(vocab_blob_bytes)?;
            let vslice = unsafe { std::slice::from_raw_parts(vptr, vocab_blob_bytes) };
            Some(ByteTrieTokenizer::from_vocab_blob(vslice, vocab_size)?)
        } else {
            None
        };

        Ok(Self {
            _mmap: mmap,
            vocab_size,
            d_model,
            emb_bf16_ptr,
            ln_out_w_q16,
            ln_out_b_q16,
            head_i8,
            head_mult_q24,
            head_rshift,
            tokenizer,
        })
    }

    fn embed_tokens_q16(&self, tids: &[usize]) -> Result<Vec<i32>, String> {
        let mut out = vec![0i32; tids.len() * self.d_model];
        for (ti, &tid) in tids.iter().enumerate() {
            if tid >= self.vocab_size {
                return Err(format!("Token id {} >= vocab_size {}", tid, self.vocab_size));
            }
            let src = unsafe { self.emb_bf16_ptr.add(tid * self.d_model) };
            let dst = unsafe { out.as_mut_ptr().add(ti * self.d_model) };
            unsafe {
                arkon_hal_bf16_u16_to_q16(src, dst, self.d_model);
            }
        }
        Ok(out)
    }
}

fn cmd_generate(
    weights_path: &Path,
    readout_path: &Path,
    prompt_opt: Option<&str>,
    toks_path_opt: Option<&Path>,
    max_tokens: usize,
    skip_mode: i32,
    rep_pen_q16: i64,
    rosa_burst: bool,
    reach_prune_mode: i32,
    reach_check: bool,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let t_load0 = Instant::now();
    let model = MountedQ1418Model::open_and_load(weights_path, 0)?;
    let ro = MountedArkReadout::open(readout_path)?;
    let load_ms = intfmt::ms3(t_load0.elapsed().as_micros() as u64);

    let n_layers = model.layer_params.len();
    let d_m = model.layer_params[0].d_model as usize;
    let c_att = model.layer_params[0].c_att as usize;
    let n_head = model.layer_params[0].n_head as usize;
    let head_dim = c_att / n_head.max(1);
    if ro.d_model != d_m {
        return Err(format!("Readout d_model={} != weights d_model={}", ro.d_model, d_m));
    }

    let prompt_ids: Vec<usize> = if let Some(tp) = toks_path_opt {
        let txt = fs::read_to_string(tp).map_err(|e| format!("Failed reading {}: {}", tp.display(), e))?;
        txt.split_whitespace()
            .filter_map(|s| s.parse::<usize>().ok())
            .collect()
    } else if let Some(p_str) = prompt_opt {
        let Some(ref trie) = ro.tokenizer else {
            return Err("ARKR1418 readout file has no embedded vocabulary; pass --toks <file>".to_string());
        };
        trie.encode_greedy(p_str.as_bytes())?
    } else {
        return Err("Provide either --prompt \"...\" or --toks <tokens.txt>".to_string());
    };
    if prompt_ids.is_empty() {
        return Err("Prompt produced 0 tokens".to_string());
    }

    let v_sz = ro.vocab_size;
    let mut ln_sc = vec![0i64; 2 * d_m];
    let mut x_hilo = vec![0i8; 2 * d_m];
    let mut acc_hilo = vec![0i32; 2 * v_sz];
    let mut logits_q16 = vec![0i64; v_sz];

    let prune_idx_opt: Option<ArkuhxReadoutPruneIndex> = if reach_prune_mode > 0 {
        let mut pidx = ArkuhxReadoutPruneIndex::default();
        let rank_r = if reach_prune_mode == 2 { 16 } else { 0 };
        let rc_i = unsafe {
            arkuhx_init_readout_prune_index(
                &mut pidx,
                ro.head_i8,
                ro.head_mult_q24,
                ro.head_rshift,
                v_sz as i32,
                d_m as i32,
                rank_r,
            )
        };
        if rc_i != 0 {
            return Err(format!("arkuhx_init_readout_prune_index failed rc={}", rc_i));
        }
        Some(pidx)
    } else {
        None
    };
    let mut rep_mask = vec![0u8; v_sz];
    let mut reach_rows_skipped_total: u64 = 0;
    let mut reach_rows_eval_calls: u64 = 0;
    let mut reach_bad_skips_total: u64 = 0;

    let mut pick_next_token = |x_last: &[i64], recent: &[usize], ln_sc: &mut [i64], x_hilo: &mut [i8], acc_hilo: &mut [i32], logits: &mut [i64]| -> Result<usize, String> {
        if let Some(ref pidx) = prune_idx_opt {
            let (sc_a, sc_b) = ln_sc.split_at_mut(d_m);
            let rc_ln = unsafe {
                arkon_hal_layernorm_only_q16(
                    x_last.as_ptr(),
                    d_m as i32,
                    ro.ln_out_w_q16,
                    ro.ln_out_b_q16,
                    sc_a.as_mut_ptr(),
                    sc_b.as_mut_ptr(),
                )
            };
            if rc_ln != 0 {
                return Err(format!("arkon_hal_layernorm_only_q16 failed rc={}", rc_ln));
            }
            rep_mask.fill(0u8);
            if rep_pen_q16 > 0 && !recent.is_empty() {
                let win_start = recent.len().saturating_sub(64);
                for &tid in &recent[win_start..] {
                    if tid < v_sz {
                        rep_mask[tid] = 1u8;
                    }
                }
            }
            let mut sk: usize = 0;
            let mut bd: usize = 0;
            let mut best_lv: i64 = 0;
            let best_r = unsafe {
                arkuhx_pruned_readout_argmax_q14_18(
                    pidx as *const ArkuhxReadoutPruneIndex,
                    sc_b.as_ptr(),
                    ro.head_mult_q24,
                    ro.head_rshift,
                    if rep_pen_q16 > 0 { rep_mask.as_ptr() } else { std::ptr::null() },
                    rep_pen_q16,
                    reach_prune_mode,
                    if reach_check { 1 } else { 0 },
                    &mut sk,
                    &mut bd,
                    &mut best_lv,
                )
            };
            if best_r < 0 {
                return Err(format!("arkuhx_pruned_readout_argmax_q14_18 failed rc={}", best_r));
            }
            reach_rows_skipped_total += sk as u64;
            reach_rows_eval_calls += 1;
            reach_bad_skips_total += bd as u64;
            if bd != 0 {
                return Err(format!("CRITICAL: reach_bad_skips={} != 0", bd));
            }
            return Ok(best_r as usize);
        }

        let rc_r = unsafe {
            arkon_hal_readout_logits_q14_18(
                x_last.as_ptr(),
                d_m as i32,
                v_sz as i32,
                ro.ln_out_w_q16,
                ro.ln_out_b_q16,
                ro.head_i8,
                ro.head_mult_q24,
                ro.head_rshift,
                ln_sc.as_mut_ptr(),
                x_hilo.as_mut_ptr(),
                acc_hilo.as_mut_ptr(),
                logits.as_mut_ptr(),
            )
        };
        if rc_r != 0 {
            return Err(format!("arkon_hal_readout_logits_q14_18 failed rc={}", rc_r));
        }
        if rep_pen_q16 > 0 && !recent.is_empty() {
            let win_start = recent.len().saturating_sub(64);
            let win = &recent[win_start..];
            for (i, &tid) in win.iter().enumerate() {
                if tid < v_sz && !win[..i].contains(&tid) {
                    logits[tid] -= rep_pen_q16;
                }
            }
        }
        if logits.is_empty() {
            return Ok(0);
        }
        let mut best_id = 0usize;
        let mut best_val = logits[0];
        for (tid, &lv) in logits.iter().enumerate().skip(1) {
            if lv > best_val {
                best_val = lv;
                best_id = tid;
            }
        }
        Ok(best_id)
    };

    // 1. Tiled Multi-Layer Prefill
    let t_pref0 = Instant::now();
    let x0_pref = ro.embed_tokens_q16(&prompt_ids)?;
    let mut x_pref_out = vec![0i64; prompt_ids.len() * d_m];
    let mut act_ffn_pref: i64 = 0;
    let mut tot_ffn_pref: i64 = 0;
    let rc_p = unsafe {
        arkon_hal_run_sequence_q14_18(
            model.layer_slots.as_ptr(),
            n_layers as i32,
            x0_pref.as_ptr(),
            prompt_ids.len() as i32,
            d_m as i32,
            c_att as i32,
            skip_mode,
            x_pref_out.as_mut_ptr(),
            &mut act_ffn_pref,
            &mut tot_ffn_pref,
        )
    };
    if rc_p != 0 {
        return Err(format!("Prefill failed rc={}", rc_p));
    }

    let mut out_ids: Vec<usize> = Vec::with_capacity(max_tokens);
    let last_pref_x = &x_pref_out[(prompt_ids.len() - 1) * d_m..prompt_ids.len() * d_m];
    let first_tok = pick_next_token(last_pref_x, &out_ids, &mut ln_sc, &mut x_hilo, &mut acc_hilo, &mut logits_q16)?;
    let ttft_us = (t_pref0.elapsed().as_micros() as u64).max(1);
    let ttft_ms = intfmt::ms3(ttft_us);

    if max_tokens > 0 && first_tok != 0 {
        out_ids.push(first_tok);
    }

    // 2. Pure-Integer Autoregressive Decode (Plain `B=1` OR Lossless `ROSA-256 + Bayesian Q14.18` Speculative Burst!)
    let mut x_cur = vec![0i64; d_m];
    let mut x_nxt = vec![0i64; d_m];
    let mut vf_a = vec![0i64; c_att];
    let mut vf_b = vec![0i64; c_att];
    let mut stats = ArkonHalQ1418Stats::default();
    let mut act_ffn_dec: i64 = 0;
    let mut tot_ffn_dec: i64 = 0;

    let rosa_opt: Option<AlphabetRosa256> = if rosa_burst {
        let mut r = AlphabetRosa256::with_capacity(prompt_ids.len() * 6 + 256);
        let init_bytes: Vec<u8> = if let Some(ref trie) = ro.tokenizer {
            let mut b = trie.decode_bytes(&prompt_ids);
            b.extend_from_slice(&trie.decode_bytes(&out_ids));
            b
        } else if let Some(ps) = prompt_opt {
            ps.as_bytes().to_vec()
        } else {
            Vec::new()
        };
        if !init_bytes.is_empty() {
            r.ingest_scope("prompt_ctx", &init_bytes);
        }
        Some(r)
    } else {
        None
    };
    let mut bayes_ctrl = openset_accel::BayesianSpecDepthControllerQ18::new_default(800, 110);
    let mut rosa_drafted_total = 0usize;
    let mut rosa_accepted_total = 0usize;
    let mut forward_sweeps = 0usize;

    let t_dec0 = Instant::now();
    let mut dec_steps_run = 0usize;
    while out_ids.len() < max_tokens && !out_ids.is_empty() {
        let rem_budget = max_tokens - out_ids.len();
        let mut draft_toks: Vec<usize> = Vec::new();
        let mut shadow_pos0_tok: Option<usize> = None;
        if rosa_burst && rem_budget >= 2 {
            if let (Some(ref rosa), Some(ref trie)) = (&rosa_opt, &ro.tokenizer) {
                let k_want = bayes_ctrl.select_depth(true).chosen_depth.min(rem_budget - 1).min(15);
                let mut tail_ctx = trie.decode_bytes(&prompt_ids);
                tail_ctx.extend_from_slice(&trie.decode_bytes(&out_ids));
                let ctx_start = tail_ctx.len().saturating_sub(128);
                if k_want >= 2 {
                    let dr = rosa.draft_burst(&tail_ctx[ctx_start..], k_want * 4, None);
                    if !dr.predicted_bytes.is_empty() && dr.valid_utf8 {
                        if let Ok(mut d_ids) = trie.encode_greedy(&dr.predicted_bytes) {
                            d_ids.truncate(k_want);
                            draft_toks = d_ids;
                        }
                    }
                } else {
                    let dr = rosa.draft_burst(&tail_ctx[ctx_start..], 6, None);
                    if !dr.predicted_bytes.is_empty() && dr.valid_utf8 {
                        if let Ok(d_ids) = trie.encode_greedy(&dr.predicted_bytes) {
                            shadow_pos0_tok = d_ids.first().copied();
                        }
                    }
                }
            }
        }

        if !draft_toks.is_empty() {
            let t_b0 = Instant::now();
            for &slot_id in &model.layer_slots {
                unsafe {
                    let _ = arkon_hal_state_op(ARKON_STATE_OP_SNAPSHOT_SAVE, slot_id, std::ptr::null_mut(), 0);
                }
            }
            let prev_tid = *out_ids.last().unwrap();
            let mut batch_ids = Vec::with_capacity(1 + draft_toks.len());
            batch_ids.push(prev_tid);
            batch_ids.extend_from_slice(&draft_toks);
            let m_len = batch_ids.len();
            let x_b0 = ro.embed_tokens_q16(&batch_ids)?;
            let mut x_b_out = vec![0i64; m_len * d_m];
            let mut act_b: i64 = 0;
            let mut tot_b: i64 = 0;
            let rc_b = unsafe {
                arkon_hal_run_sequence_q14_18(
                    model.layer_slots.as_ptr(),
                    n_layers as i32,
                    x_b0.as_ptr(),
                    m_len as i32,
                    d_m as i32,
                    c_att as i32,
                    skip_mode,
                    x_b_out.as_mut_ptr(),
                    &mut act_b,
                    &mut tot_b,
                )
            };
            if rc_b != 0 {
                return Err(format!("ROSA burst verify failed rc={}", rc_b));
            }
            forward_sweeps += 1;

            let mut accepted = 0usize;
            let mut mismatch_replacement: Option<usize> = None;
            let mut hit_eos = false;
            for j in 0..draft_toks.len() {
                let x_j = &x_b_out[j * d_m..(j + 1) * d_m];
                let tgt = pick_next_token(x_j, &out_ids, &mut ln_sc, &mut x_hilo, &mut acc_hilo, &mut logits_q16)?;
                dec_steps_run += 1;
                if tgt == 0 {
                    hit_eos = true;
                    break;
                }
                if tgt == draft_toks[j] {
                    out_ids.push(tgt);
                    accepted += 1;
                    if out_ids.len() >= max_tokens {
                        break;
                    }
                } else {
                    mismatch_replacement = Some(tgt);
                    break;
                }
            }

            rosa_drafted_total += draft_toks.len();
            rosa_accepted_total += accepted;

            if accepted == draft_toks.len() && !hit_eos && mismatch_replacement.is_none() {
                // 100% of draft tokens accepted -> state is ALREADY exact after `m_len` tokens! Emit bonus token too if room left!
                act_ffn_dec += act_b;
                tot_ffn_dec += tot_b;
                if out_ids.len() < max_tokens {
                    let x_last_b = &x_b_out[(m_len - 1) * d_m..m_len * d_m];
                    let bonus = pick_next_token(x_last_b, &out_ids, &mut ln_sc, &mut x_hilo, &mut acc_hilo, &mut logits_q16)?;
                    dec_steps_run += 1;
                    if bonus == 0 {
                        bayes_ctrl.observe_outcome(draft_toks.len(), accepted, Some(t_b0.elapsed().as_micros() as u64));
                        break;
                    }
                    out_ids.push(bonus);
                }
                bayes_ctrl.observe_outcome(draft_toks.len(), accepted, Some(t_b0.elapsed().as_micros() as u64));
            } else {
                // Roll back to snapshot and advance ONLY the exact verified prefix `[prev_tid, d_1..d_accepted]` (`accepted + 1` tokens)
                for &slot_id in &model.layer_slots {
                    unsafe {
                        let _ = arkon_hal_state_op(ARKON_STATE_OP_SNAPSHOT_ROLLBACK, slot_id, std::ptr::null_mut(), 0);
                    }
                }
                let valid_len = 1 + accepted;
                let mut x_v_out = vec![0i64; valid_len * d_m];
                let mut act_v: i64 = 0;
                let mut tot_v: i64 = 0;
                let rc_v = unsafe {
                    arkon_hal_run_sequence_q14_18(
                        model.layer_slots.as_ptr(),
                        n_layers as i32,
                        x_b0.as_ptr(),
                        valid_len as i32,
                        d_m as i32,
                        c_att as i32,
                        skip_mode,
                        x_v_out.as_mut_ptr(),
                        &mut act_v,
                        &mut tot_v,
                    )
                };
                if rc_v != 0 {
                    return Err(format!("ROSA prefix commit failed rc={}", rc_v));
                }
                forward_sweeps += 1;
                act_ffn_dec += act_v;
                tot_ffn_dec += tot_v;
                bayes_ctrl.observe_outcome(draft_toks.len(), accepted, Some(t_b0.elapsed().as_micros() as u64));
                if hit_eos {
                    break;
                }
                if let Some(rep_tok) = mismatch_replacement {
                    if out_ids.len() < max_tokens {
                        out_ids.push(rep_tok);
                    }
                }
            }
            continue;
        }

        let prev_tid = *out_ids.last().unwrap();
        let x1_i32 = ro.embed_tokens_q16(&[prev_tid])?;
        for i in 0..d_m {
            x_cur[i] = x1_i32[i] as i64;
        }
        let mut vf_in: *const i64 = std::ptr::null();
        for (li, &slot_id) in model.layer_slots.iter().enumerate() {
            let vf_out_ptr = if li % 2 == 0 { vf_a.as_mut_ptr() } else { vf_b.as_mut_ptr() };
            let rc_s = unsafe {
                arkon_hal_step_q14_18(
                    slot_id,
                    x_cur.as_ptr(),
                    vf_in,
                    x_nxt.as_mut_ptr(),
                    vf_out_ptr,
                    skip_mode,
                    &mut stats,
                )
            };
            if rc_s != 0 {
                return Err(format!("Decode step failed at layer {} rc={}", li, rc_s));
            }
            act_ffn_dec += stats.active_ffn_rows as i64;
            tot_ffn_dec += stats.total_ffn_rows as i64;
            std::mem::swap(&mut x_cur, &mut x_nxt);
            vf_in = vf_out_ptr as *const i64;
        }
        forward_sweeps += 1;
        let nxt_tid = pick_next_token(&x_cur, &out_ids, &mut ln_sc, &mut x_hilo, &mut acc_hilo, &mut logits_q16)?;
        dec_steps_run += 1;
        if rosa_burst {
            bayes_ctrl.observe_shadow_pos0(shadow_pos0_tok == Some(nxt_tid));
        }
        if nxt_tid == 0 {
            break;
        }
        out_ids.push(nxt_tid);
    }
    let dec_us = (t_dec0.elapsed().as_micros() as u64).max(1);
    let decode_ms = intfmt::ms3(dec_us);

    // 3. Export SHA-256 of Final Last-Layer Recurrent State (`Q14.18`)
    let last_slot = *model.layer_slots.last().unwrap();
    let st_bytes = n_head * head_dim * head_dim * 4;
    let mut s_buf = Aligned64Buf::new_zeroed(st_bytes);
    unsafe {
        let _ = arkon_hal_state_op(ARKON_STATE_OP_EXPORT_Q18, last_slot, s_buf.as_mut_ptr(), st_bytes);
    }
    let last_state_sha = sha256_hex(s_buf.as_slice());

    let decoded_utf8 = if let Some(ref trie) = ro.tokenizer {
        String::from_utf8_lossy(&trie.decode_bytes(&out_ids)).to_string()
    } else {
        String::new()
    };

    let prefill_tps = intfmt::scaled((prompt_ids.len() as u128) * 1_000_000, ttft_us as u128, 2);
    let decode_tps = if dec_steps_run > 0 {
        intfmt::scaled((dec_steps_run as u128) * 1_000_000, dec_us as u128, 2)
    } else {
        intfmt::Fixed::from("0.00".to_string())
    };
    let tot_act = act_ffn_pref + act_ffn_dec;
    let tot_all = tot_ffn_pref + tot_ffn_dec;
    let sp_pct = if tot_all > 0 {
        intfmt::pct3((tot_all - tot_act).max(0) as u64, tot_all as u64)
    } else {
        intfmt::Fixed::from("0.000".to_string())
    };
    let ids_str = out_ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");

    let reach_mode_name = match reach_prune_mode { 1 => "holder_l1_linf", 2 => "isrc_cauchy_r16", _ => "dense" };
    let reach_tot_rows = reach_rows_eval_calls * (v_sz as u64);
    let reach_pct = if reach_tot_rows > 0 { intfmt::pct2(reach_rows_skipped_total, reach_tot_rows) } else { intfmt::Fixed::from("0.00".to_string()) };
    let report = format!(
        "{{\"status\":\"ok\",\"mode\":\"generate\",\"engine\":\"arkond_v1_0_29_native_q14_18\",\"zero_float\":true,\"zero_python\":true,\"reach_prune_mode\":\"{}\",\"reach_rows_skipped\":{},\"reach_rows_total\":{},\"reach_pruned_pct\":{},\"reach_bad_skips\":{},\"rosa_burst\":{},\"forward_sweeps\":{},\"rosa_drafted_tokens\":{},\"rosa_accepted_tokens\":{},\"n_layers\":{},\"d_model\":{},\"n_head\":{},\"head_dim\":{},\"prompt_tokens\":{},\"generated_tokens\":{},\"load_mmap_ms\":{:.3},\"ttft_ms\":{:.3},\"prefill_tok_per_s\":{:.2},\"decode_ms\":{:.3},\"decode_tok_per_s\":{:.2},\"ffn_sparsity_pct\":{:.3},\"last_layer_state_q18_sha256\":\"{}\",\"token_ids\":[{}],\"generated_text\":\"{}\"}}",
        reach_mode_name,
        reach_rows_skipped_total,
        reach_tot_rows,
        reach_pct,
        reach_bad_skips_total,
        if rosa_burst { "true" } else { "false" },
        forward_sweeps,
        rosa_drafted_total,
        rosa_accepted_total,
        n_layers,
        d_m,
        n_head,
        head_dim,
        prompt_ids.len(),
        out_ids.len(),
        load_ms,
        ttft_ms,
        prefill_tps,
        decode_ms,
        decode_tps,
        sp_pct,
        last_state_sha,
        ids_str,
        json_escape(&decoded_utf8)
    );
    if let Some(jp) = out_json {
        fs::write(jp, &report).map_err(|e| format!("Failed writing {}: {}", jp.display(), e))?;
    }
    println!("{}", report);
    Ok(())
}


// ============================================================================
// 4C. v1.0.28 Native FFI & CLI/HTTP Wiring for `hal_unhobblex_dag_q14_18.c`
//     (Barrier-Free Conflict DAG, Transposed Gather, Mode-2/3 Stillness &
//     Certified Hölder / ISRC Readout Pruning) + Live `#![forbid(unsafe_code)]`
//     `ARKQL` State Tomography & Surgery (`--arkql` & `POST /v1/arkql`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ArkuhxSlotTask {
    slots: [i32; 4],
    n_slots: i32,
    decay_q18: i32,
    delta_q18: i32,
    work_iters: i32,
}

const _: [(); 32] = [(); std::mem::size_of::<ArkuhxSlotTask>()];

#[repr(C)]
struct ArkuhxStillnessCtrl {
    exact_only: i32,
    still_linf_eps_q18: i32,
    dwell_steps: i32,
    probe_period: i32,
    wake_drive_q16: i64,
    step_clock: i32,
    stable_count: [i32; 512],
    asleep: [u8; 512],
    exact_col_skips: i64,
    mode3_head_skips: i64,
    probes_run: i64,
    wakes: i64,
}

#[repr(C)]
struct ArkuhxReadoutPruneIndex {
    vocab_size: i32,
    d_model: i32,
    rank_r: i32,
    head_rm_i8: *mut i8,
    panel_smin: *mut i64,
    panel_bound_mult: *mut i64,
    panel_order: *mut i32,
    basis_p_i8: *mut i8,
    coeff_c_i16: *mut i16,
    resid_e_ceil: *mut i64,
}

impl Default for ArkuhxReadoutPruneIndex {
    fn default() -> Self {
        Self {
            vocab_size: 0,
            d_model: 0,
            rank_r: 0,
            head_rm_i8: std::ptr::null_mut(),
            panel_smin: std::ptr::null_mut(),
            panel_bound_mult: std::ptr::null_mut(),
            panel_order: std::ptr::null_mut(),
            basis_p_i8: std::ptr::null_mut(),
            coeff_c_i16: std::ptr::null_mut(),
            resid_e_ceil: std::ptr::null_mut(),
        }
    }
}

impl Drop for ArkuhxReadoutPruneIndex {
    fn drop(&mut self) {
        unsafe {
            arkuhx_free_readout_prune_index(self as *mut ArkuhxReadoutPruneIndex);
        }
    }
}

extern "C" {
    fn arkuhx_dag_serial_ref_q18(
        slots_q18: *mut i32,
        n_slots_total: usize,
        tasks: *const ArkuhxSlotTask,
        n_tasks: usize,
    );
    fn arkuhx_dag_exec_q18(
        slots_q18: *mut i32,
        n_slots_total: usize,
        tasks: *const ArkuhxSlotTask,
        n_tasks: usize,
        n_threads: i32,
        min_tasks_for_parallel: usize,
    ) -> i32;
    fn arkuhx_transposed_gather_q18(
        token_slots_top2: *const i32,
        token_vals_q18: *const i32,
        n_tokens: usize,
        n_slots: usize,
        out_slot_sums_q18: *mut i64,
    );
    fn arkuhx_precompute_panel16_bounds_q16(
        w_i8: *const i8,
        row_scale_q16: *const i32,
        rows: usize,
        d_model: usize,
        out_panel_bound_q16: *mut i64,
    );
    fn arkuhx_reach_bound_argmax_q16(
        w_i8: *const i8,
        row_scale_q16: *const i32,
        panel_bound_q16: *const i64,
        panel_order_lpt: *const usize,
        rows: usize,
        d_model: usize,
        x_q16: *const i64,
        check_mode: i32,
        panels_skipped_out: *mut usize,
        bad_skips_out: *mut usize,
    ) -> usize;
    fn arkuhx_stillness_init(
        ctrl: *mut ArkuhxStillnessCtrl,
        exact_only: i32,
        still_linf_eps_q18: i32,
        dwell_steps: i32,
        probe_period: i32,
        wake_drive_q16: i64,
    );
    fn arkuhx_head_stillness_step_q18(
        ctrl: *mut ArkuhxStillnessCtrl,
        n_heads: i32,
        head_dim: i32,
        state_q18: *mut i32,
        d_q24: *const i64,
        kk_q16: *const i64,
        bb_q16: *const i64,
        v_q16: *const i64,
        ks_q16: *const i64,
        r_q16: *const i64,
        y_out_q16: *mut i64,
    ) -> i32;
    fn arkuhx_init_readout_prune_index(
        idx: *mut ArkuhxReadoutPruneIndex,
        head_colmajor_i8: *const i8,
        head_mult_q24: *const i64,
        head_rshift: *const i64,
        vocab_size: i32,
        d_model: i32,
        rank_r: i32,
    ) -> i32;
    fn arkuhx_free_readout_prune_index(idx: *mut ArkuhxReadoutPruneIndex);
    fn arkuhx_pruned_readout_argmax_q14_18(
        idx: *const ArkuhxReadoutPruneIndex,
        x_ln_q16: *const i64,
        head_mult_q24: *const i64,
        head_rshift: *const i64,
        rep_pen_mask: *const u8,
        rep_pen_q16: i64,
        mode: i32,
        check_mode: i32,
        rows_skipped_out: *mut usize,
        bad_skips_out: *mut usize,
        best_logit_out: *mut i64,
    ) -> i32;
    fn arkon_hal_layernorm_only_q16(
        x_in_q16: *const i64,
        d_model: i32,
        ln_w_q16: *const i32,
        ln_b_q16: *const i32,
        scratch_q16: *mut i64,
        x_ln_out_q16: *mut i64,
    ) -> i32;
}

fn export_live_model_wkv_q18(model: &MountedQ1418Model) -> Result<(usize, usize, Vec<i32>), String> {
    let n_layers = model.layer_slots.len();
    if n_layers == 0 {
        return Err("MountedQ1418Model has 0 layers".to_string());
    }
    let c_att = model.layer_params[0].c_att as usize;
    let n_heads = model.layer_params[0].n_head as usize;
    let hd = c_att / n_heads.max(1);
    if hd != 64 {
        return Err(format!("ARKQL live state bridge requires head_dim == 64, got {}", hd));
    }
    let elems_per_layer = n_heads * 4096;
    let bytes_per_layer = elems_per_layer * 4;
    let mut s_buf = Aligned64Buf::new_zeroed(bytes_per_layer);
    let mut flat = Vec::with_capacity(n_layers * elems_per_layer);
    for &slot_id in &model.layer_slots {
        let rc = unsafe {
            arkon_hal_state_op(ARKON_STATE_OP_EXPORT_Q18, slot_id, s_buf.as_mut_ptr(), bytes_per_layer)
        };
        if rc != 0 {
            return Err(format!("ARKON_STATE_OP_EXPORT_Q18 failed on slot {} rc={}", slot_id, rc));
        }
        let raw = s_buf.as_slice();
        for c in raw.chunks_exact(4) {
            flat.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }
    Ok((n_layers, n_heads, flat))
}

fn import_live_model_wkv_q18(model: &MountedQ1418Model, flat_wkv: &[i32]) -> Result<(), String> {
    let n_layers = model.layer_slots.len();
    let n_heads = model.layer_params[0].n_head as usize;
    let elems_per_layer = n_heads * 4096;
    if flat_wkv.len() != n_layers * elems_per_layer {
        return Err("flat_wkv length mismatch on import".to_string());
    }
    let bytes_per_layer = elems_per_layer * 4;
    let mut s_buf = Aligned64Buf::new_zeroed(bytes_per_layer);
    for (li, &slot_id) in model.layer_slots.iter().enumerate() {
        let src = &flat_wkv[li * elems_per_layer..(li + 1) * elems_per_layer];
        let dst = &mut s_buf.backing[s_buf.offset..s_buf.offset + s_buf.len];
        for (k, &v) in src.iter().enumerate() {
            dst[k * 4..(k + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let rc = unsafe {
            arkon_hal_state_op(ARKON_STATE_OP_IMPORT_Q18, slot_id, s_buf.as_mut_ptr(), bytes_per_layer)
        };
        if rc != 0 {
            return Err(format!("ARKON_STATE_OP_IMPORT_Q18 failed on slot {} rc={}", slot_id, rc));
        }
    }
    Ok(())
}

fn cmd_bench_unhobblex(plain_human: bool, out_json: Option<&Path>) -> Result<(), String> {
    let mut seed: u64 = 20261218;
    let splitmix = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // 1. Non-commutative Q14.18 Table-Order Slot-Conflict DAG across 1, 2, 4, 8 POSIX threads
    let n_slots = 256usize;
    let n_tasks = 1500usize;
    let mut init_st = vec![0i32; n_slots];
    for v in &mut init_st {
        *v = ((splitmix(&mut seed) % 1_000_001) as i32) - 500_000;
    }
    let mut tasks = Vec::with_capacity(n_tasks);
    for _ in 0..n_tasks {
        let ns = 1 + ((splitmix(&mut seed) % 3) as i32);
        let mut sl = [-1i32; 4];
        for k in 0..(ns as usize) {
            sl[k] = (splitmix(&mut seed) % (n_slots as u64)) as i32;
        }
        tasks.push(ArkuhxSlotTask {
            slots: sl,
            n_slots: ns,
            decay_q18: 140_000 + ((splitmix(&mut seed) % 120_000) as i32),
            delta_q18: ((splitmix(&mut seed) % 180_001) as i32) - 90_000,
            work_iters: 256,
        });
    }

    let mut ref_st = init_st.clone();
    let t_s0 = Instant::now();
    unsafe {
        arkuhx_dag_serial_ref_q18(ref_st.as_mut_ptr(), n_slots, tasks.as_ptr(), n_tasks);
    }
    let ser_us = (t_s0.elapsed().as_micros() as u64).max(1);
    let mut h_dag = Sha256Hasher::new();
    for &v in &ref_st {
        h_dag.update(&v.to_le_bytes());
    }
    let dag_sha256 = h_dag.finalize_hex();

    let mut dag_diff_bits: u64 = 0;
    let mut dag_edges: i32 = 0;
    let mut thr_us = [ser_us, 0, 0, 0];
    for (ti, &nthr) in [2i32, 4, 8].iter().enumerate() {
        let mut cur_st = init_st.clone();
        let t0 = Instant::now();
        let ed = unsafe {
            arkuhx_dag_exec_q18(cur_st.as_mut_ptr(), n_slots, tasks.as_ptr(), n_tasks, nthr, 16)
        };
        if ed < 0 {
            return Err(format!("arkuhx_dag_exec_q18 failed rc={}", ed));
        }
        dag_edges = ed;
        thr_us[ti + 1] = (t0.elapsed().as_micros() as u64).max(1);
        for s in 0..n_slots {
            dag_diff_bits += ((ref_st[s] ^ cur_st[s]) as u32).count_ones() as u64;
        }
    }

    // 2. Lock-Free Scatter-to-Counting-Sort Transposed Gather (4,096 tokens -> 64 experts)
    let m_tok = 4096usize;
    let n_exp = 64usize;
    let mut t_slots = vec![0i32; 2 * m_tok];
    let mut t_vals = vec![0i32; 2 * m_tok];
    let mut g_ref = vec![0i64; n_exp];
    let mut g_out = vec![0i64; n_exp];
    for e in 0..(2 * m_tok) {
        let sl = (splitmix(&mut seed) % (n_exp as u64)) as i32;
        let vl = ((splitmix(&mut seed) % 200_001) as i32) - 100_000;
        t_slots[e] = sl;
        t_vals[e] = vl;
        g_ref[sl as usize] += vl as i64;
    }
    unsafe {
        arkuhx_transposed_gather_q18(t_slots.as_ptr(), t_vals.as_ptr(), m_tok, n_exp, g_out.as_mut_ptr());
    }
    let mut gather_diff_bits: u64 = 0;
    let mut h_gat = Sha256Hasher::new();
    for s in 0..n_exp {
        gather_diff_bits += ((g_ref[s] ^ g_out[s]) as u64).count_ones() as u64;
        h_gat.update(&g_out[s].to_le_bytes());
    }
    let gather_sha256 = h_gat.finalize_hex();

    // 3. Mode-2 Exact Frozen-Band Stillness (`48:64` OriginAdmissionGate anchor channels = 0 differing bits!)
    let mut st_ref = vec![0i32; 4 * 64 * 64];
    for v in &mut st_ref {
        *v = ((splitmix(&mut seed) % 524_289) as i32) - 262_144;
    }
    let mut st_m2 = st_ref.clone();
    let mut d_q24 = vec![15_500_000i64; 4 * 64];
    let kk_q16 = vec![12_000i64; 4 * 64];
    let mut bb_q16 = vec![-8_000i64; 4 * 64];
    let v_q16 = vec![20_000i64; 4 * 64];
    let mut ks_q16 = vec![14_000i64; 4 * 64];
    let r_q16 = vec![18_000i64; 4 * 64];
    // Freeze channels 48..64 on heads 0..4 (Mode-2 Exact anchor band: d = Q24_ONE, bb = 0, ks = 0)
    for h in 0..4usize {
        for j in 48..64usize {
            d_q24[h * 64 + j] = 16_777_216;
            bb_q16[h * 64 + j] = 0;
            ks_q16[h * 64 + j] = 0;
        }
    }
    let mut y_m2 = vec![0i64; 4 * 64];
    let mut y_dense = vec![0i64; 4 * 64];
    let mut ctrl_m2: ArkuhxStillnessCtrl = unsafe { std::mem::zeroed() };
    let mut ctrl_dense: ArkuhxStillnessCtrl = unsafe { std::mem::zeroed() };
    unsafe {
        arkuhx_stillness_init(&mut ctrl_m2, 1, 512, 3, 8, 65_536);
        arkuhx_stillness_init(&mut ctrl_dense, 1, 512, 3, 8, 65_536);
        let _ = arkuhx_head_stillness_step_q18(
            &mut ctrl_m2, 4, 64, st_m2.as_mut_ptr(),
            d_q24.as_ptr(), kk_q16.as_ptr(), bb_q16.as_ptr(), v_q16.as_ptr(), ks_q16.as_ptr(), r_q16.as_ptr(),
            y_m2.as_mut_ptr(),
        );
    }
    // Reference full loop over all 64 columns (even frozen ones: `s * Q24_ONE >> 24 == s`)
    for h in 0..4usize {
        for i in 0..64usize {
            let mut dot_kk: i128 = 0;
            for j in 0..64usize {
                dot_kk += (st_ref[(h * 64 + i) * 64 + j] as i128) * (kk_q16[h * 64 + j] as i128);
            }
            let sa_i = ((-dot_kk + (1i128 << 15)) >> 16) as i64;
            let vi = v_q16[h * 64 + i];
            let mut y_raw: i128 = 0;
            for j in 0..64usize {
                let idx = (h * 64 + i) * 64 + j;
                let t1 = (st_ref[idx] as i128) * (d_q24[h * 64 + j] as i128);
                let t2 = ((sa_i as i128) * (bb_q16[h * 64 + j] as i128)) * 256;
                let t3 = ((vi as i128) * (ks_q16[h * 64 + j] as i128)) * 1024;
                let sn = ((t1 + t2 + t3 + (1i128 << 23)) >> 24)
                    .clamp(-2_147_483_647, 2_147_483_647) as i32;
                st_ref[idx] = sn;
                y_raw += (sn as i128) * (r_q16[h * 64 + j] as i128);
            }
            y_dense[h * 64 + i] = ((y_raw + (1i128 << 17)) >> 18) as i64;
        }
    }
    let mut mode2_diff_bits: u64 = 0;
    for k in 0..st_ref.len() {
        mode2_diff_bits += ((st_ref[k] ^ st_m2[k]) as u32).count_ones() as u64;
    }
    for k in 0..y_dense.len() {
        mode2_diff_bits += ((y_dense[k] ^ y_m2[k]) as u64).count_ones() as u64;
    }

    // 4. Certified Reach-Bound Panel Pruning (`65,536 x 128` Zipfian Vocabulary Readout, `check_mode=1`)
    let v_sz = 65_536usize;
    let d_m = 128usize;
    let npan = v_sz / 16;
    let mut hw = vec![0i8; v_sz * d_m];
    for x in &mut hw {
        *x = ((splitmix(&mut seed) % 129) as i32 - 64) as i8;
    }
    let mut hs = vec![0i32; v_sz];
    for r in 0..v_sz {
        hs[r] = (65_536usize / (1 + (r / 32))) as i32;
    }
    let mut pb = vec![0i64; npan];
    unsafe {
        arkuhx_precompute_panel16_bounds_q16(hw.as_ptr(), hs.as_ptr(), v_sz, d_m, pb.as_mut_ptr());
    }
    let po: Vec<usize> = (0..npan).collect();
    let mut xq = vec![0i64; d_m];
    let mut sum_skipped = 0usize;
    let mut sum_bad = 0usize;
    let nq = 16usize;
    for qi in 0..nq {
        for j in 0..d_m {
            xq[j] = ((splitmix(&mut seed) % 65_537) as i64) - 32_768;
        }
        let plant_r = (qi * 137) % 2048;
        for j in 0..d_m {
            hw[plant_r * d_m + j] = if xq[j] >= 0 { 120 } else { -120 };
        }
        unsafe {
            arkuhx_precompute_panel16_bounds_q16(hw.as_ptr(), hs.as_ptr(), 2048, d_m, pb.as_mut_ptr());
        }
        let mut sk = 0usize;
        let mut bd = 0usize;
        let _ = unsafe {
            arkuhx_reach_bound_argmax_q16(
                hw.as_ptr(), hs.as_ptr(), pb.as_ptr(), po.as_ptr(),
                v_sz, d_m, xq.as_ptr(), 1, &mut sk, &mut bd,
            )
        };
        sum_skipped += sk;
        sum_bad += bd;
    }

    if dag_diff_bits != 0 || gather_diff_bits != 0 || mode2_diff_bits != 0 || sum_bad != 0 {
        return Err(format!(
            "UnhobbleX invariant failure: dag_diff={} gather_diff={} mode2_diff={} bad_skips={}",
            dag_diff_bits, gather_diff_bits, mode2_diff_bits, sum_bad
        ));
    }

    let rep_json = format!(
        "{{\"status\":\"ok\",\"mode\":\"bench_unhobblex\",\"zero_float\":true,\"dag_tasks\":{},\"dag_slots\":{},\"dag_edges\":{},\"dag_1thr_us\":{},\"dag_2thr_us\":{},\"dag_4thr_us\":{},\"dag_8thr_us\":{},\"dag_speedup_4thr_x\":{},\"dag_diff_bits\":{},\"dag_sha256\":\"{}\",\"gather_tokens\":{},\"gather_slots\":{},\"gather_diff_bits\":{},\"gather_sha256\":\"{}\",\"mode2_exact_col_skips\":{},\"mode2_diff_bits\":{},\"reach_queries\":{},\"reach_mean_panels_skipped\":{},\"reach_total_panels\":{},\"reach_pruned_pct\":{},\"reach_bad_skips\":{}}}",
        n_tasks,
        n_slots,
        dag_edges,
        thr_us[0],
        thr_us[1],
        thr_us[2],
        thr_us[3],
        intfmt::ratio2(thr_us[0], thr_us[2].max(1)),
        dag_diff_bits,
        dag_sha256,
        m_tok,
        n_exp,
        gather_diff_bits,
        gather_sha256,
        ctrl_m2.exact_col_skips,
        mode2_diff_bits,
        nq,
        sum_skipped / nq,
        npan,
        intfmt::pct2((sum_skipped / nq) as u64, npan as u64),
        sum_bad
    );
    if let Some(jp) = out_json {
        fs::write(jp, &rep_json).map_err(|e| format!("Failed writing {}: {}", jp.display(), e))?;
    }
    if plain_human {
        println!("arkond v{} — Zero-Float UnhobbleX Deterministic Parallelism & Pruning", env!("CARGO_PKG_VERSION"));
        println!("  [1] Non-Commutative Q14.18 Conflict DAG ({} tasks, {} edges): 1T={} us | 2T={} us | 4T={} us ({}x) | diff_bits={} | sha256={}",
                 n_tasks, dag_edges, thr_us[0], thr_us[1], thr_us[2], intfmt::ratio2(thr_us[0], thr_us[2].max(1)), dag_diff_bits, &dag_sha256[..16]);
        println!("  [2] Lock-Free Counting-Sort Transposed Gather ({}x2 -> {} slots): diff_bits={} | sha256={}",
                 m_tok, n_exp, gather_diff_bits, &gather_sha256[..16]);
        println!("  [3] Mode-2 Exact WKV-7 Frozen-Band Skip (48:64 anchor): skipped={} cols | diff_bits={}",
                 ctrl_m2.exact_col_skips, mode2_diff_bits);
        println!("  [4] Certified Panel Holder L1xL_inf Readout Pruning (Zipf 65536x128): pruned={}% | bad_skips={}",
                 intfmt::pct2((sum_skipped / nq) as u64, npan as u64), sum_bad);
    } else {
        println!("{}", rep_json);
    }
    Ok(())
}

fn cmd_arkql_live_weights(
    weights_path: &Path,
    arkt_opt: Option<&Path>,
    query: &str,
    out_arkdb_opt: Option<&Path>,
    sandbox_opt: Option<&Path>,
) -> Result<(), String> {
    let model = MountedQ1418Model::open_and_load(weights_path, 0)?;
    let d_m = model.layer_params[0].d_model as usize;
    let c_att = model.layer_params[0].c_att as usize;
    if let Some(arkt_p) = arkt_opt {
        let (t_steps, d_tok, x0_q16) = load_arkt_tokens_q16(arkt_p)?;
        if d_tok != d_m {
            return Err(format!("ARKT d_model={} != weights d_model={}", d_tok, d_m));
        }
        let mut x_seq_out = vec![0i64; t_steps * d_m];
        let mut act: i64 = 0;
        let mut tot: i64 = 0;
        let rc = unsafe {
            arkon_hal_run_sequence_q14_18(
                model.layer_slots.as_ptr(),
                model.layer_slots.len() as i32,
                x0_q16.as_ptr(),
                t_steps as i32,
                d_m as i32,
                c_att as i32,
                ARKON_SKIP_RELU2_EXACT,
                x_seq_out.as_mut_ptr(),
                &mut act,
                &mut tot,
            )
        };
        if rc != 0 {
            return Err(format!("Prefill before ARKQL failed rc={}", rc));
        }
    }
    let (nl, nh, wkv) = export_live_model_wkv_q18(&model)?;
    let mut eng = arkql_engine::ArkqlLiveEngine::new(
        nl,
        nh,
        wkv,
        None,
        Vec::new(),
        sandbox_opt.map(|p| p.to_path_buf()),
    )
    .map_err(|e| e.to_string())?;
    let res_json = eng.execute_script_json(query).map_err(|e| e.to_string())?;
    import_live_model_wkv_q18(&model, &eng.wkv_q18)?;
    if let Some(out_p) = out_arkdb_opt {
        let bytes = arkql_engine::serialize_arkqdb01(
            eng.n_layers,
            eng.n_heads,
            &eng.wkv_q18,
            eng.ref_q18.as_deref(),
            &eng.tape,
        );
        fs::write(out_p, bytes).map_err(|e| e.to_string())?;
    }
    println!("{}", res_json);
    Ok(())
}


// ============================================================================
// 5. Minimal Zero-Crate CLI Entrypoint + Helper Test Container Generator
// ============================================================================

fn cmd_make_synthetic_arkplug(path: &Path, n_layers: u32, rank: u32, d_model: u32, d_ffn: u32) -> Result<(), String> {
    let (_, nb_po, off_pfk, nb_pfk, off_pfv, nb_pfv, pay_nb) = arkdb_imprint::arkplug_offsets(
        n_layers as usize,
        rank as usize,
        d_model as usize,
        d_ffn as usize,
        2,
    );
    let mut payload = vec![0u8; pay_nb];
    // Deterministic lightweight FP16 marker values (`0x3000 = 0.125`)
    for i in (0..nb_po).step_by(4096) {
        payload[i] = 0x00;
        payload[i + 1] = 0x30;
    }
    let pfk_rel = off_pfk - 64;
    for i in (0..nb_pfk).step_by(4096) {
        payload[pfk_rel + i] = 0x00;
        payload[pfk_rel + i + 1] = 0x2C;
    }
    let pfv_rel = off_pfv - 64;
    for i in (0..nb_pfv).step_by(4096) {
        payload[pfv_rel + i] = 0x00;
        payload[pfv_rel + i + 1] = 0x28;
    }
    let csum = compute_arkhal_checksum64(&payload);
    let tag = path.file_stem().and_then(|s| s.to_str()).unwrap_or("plug0000");
    let hdr = write_arkhal_header_bytes(
        ARKHAL_KIND_ARKPLUG,
        ARKHAL_DTYPE_FLOAT16,
        n_layers,
        rank,
        d_model,
        d_ffn,
        pay_nb,
        csum,
        tag,
    );
    let mut f = File::create(path).map_err(|e| format!("Create error {}: {}", path.display(), e))?;
    f.write_all(&hdr).map_err(|e| e.to_string())?;
    f.write_all(&payload).map_err(|e| e.to_string())?;
    Ok(())
}

fn parse_threads_opt(args: &[String]) -> i32 {
    match find_opt(args, "--threads") {
        None => 0,
        Some(s) if s.eq_ignore_ascii_case("auto") => 0,
        Some(s) => s.parse::<i32>().unwrap_or(0).max(0),
    }
}

fn find_opt(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() <= 1 || args[1] == "--help" || args[1] == "-h" {
        println!(
            "arkond v{} — Unified Sovereign Rust + 11 Zero-Float C11 Q14.18 Deterministic Engine & Micro-Daemon\n\
             Usage:\n  \
               arkond --self-test\n  \
               arkond --self-test-all [--out-json <p>]\n  \
               arkond --audit-disasm <disasm_file> [--arch auto|arm64-msvc|aarch64-gnu|x86_64-gnu|riscv64-gnu] [--kernels k1,k2,...] [--json]\n  \
               arkond chat --mosaic <model.arkpwr2|.arkpwr3> [--tokenizer <tok.arktok2>] [--unit-cartridge <mem.arkunit>] [--mode 0..3] [--sft-align|--no-sft-align] [--no-pad-cache] [--spec-draft] [--calc-shunt] [--early-exit] [--swork-i16] [--ee-thresh-q18 N] [--ee-min-rosa N] [--ee-hi-conf-q18 N] [--ee-margin-q18 N] [--mmap] [--threads auto|N] [--prompt \"...\"] [--max-tokens N] [--json] [--make-mini <out.arkpwr2>] [--serve <host:port> [--api-key <k>]]\n  \
               arkond arktok-selftest\n  \
               arkond pack-arktok <rwkv_vocab.txt> <out.arktok2> [--append-to <model.arkpwr2>] [--pad-vocab 65536] [--json]\n  \
               arkond pack-arkpwr3 <in.arkpwr2|.arkpwr3> <out.arkpwr3> [--profile compact|speed_aligned64] [--with-coarse4|--no-coarse4] [--wide256|--no-wide256] [--wide256-brick|--no-wide256-brick] [--pack-4in13|--no-pack-4in13] [--unpadded-sft|--no-unpadded-sft] [--emb-i4|--emb-i8] [--arkpwr4] [--json]\n  \
               arkond run-arkar [--backend auto|4plane|nibble] [--threads N] [--mmap] (--self-test | --bench-24l ... | <model.arkar> <csv> <n>)\n  \
               arkond merge-diloco [--workers K] [--elems N] [--ties] [--out <merged.bin>]\n  \
               arkond grow-ckpt [--layers L] [--d-model D] [--out-json <p>]\n  \
               arkond [--]arkql <selftest | exec | exec-file | bench-inspect | live-weights> [options]\n  \
               arkond bench --plain [--json] [--out-json <p>]\n  \
               arkond --bench-unhobblex [--json] [--out-json <p>]\n  \
               arkond --generate <weights.arkhal> --readout <weights.arkro> [--prompt <text> | --toks <p.toks>] [--tokens 32] [--rosa-burst] [--reach-prune | --reach-prune-holder] [--reach-check] [--skip-mode 0|1] [--out-json <p>]\n  \
               arkond --bench-q14-18 <weights.arkhal> <tokens.bin> [--skip-mode 0|1] [--out-json <p>] [--out-state <p>] [--out-x <p>]\n  \
               arkond --bench-zeroskip <channelmix.arkcm> [--iters N] [--out-json <p>]\n  \
               arkond --bench-mmap <dir> [--swaps 200] [--arena-mib 80] [--out-json <p>]\n  \
               arkond --bench-rosa <corpus.txt> [--queries 200] [--draft-k 16] [--out-json <p>]\n  \
               arkond --serve <host:port> [--dir <asset_dir>] [--api-key <key>] [--weights <weights.arkhal>] [--mosaic <model.arkpwr2|.arkpwr3>] [--tokenizer <tok.arktok2>] [--unit-cartridge <mem.arkunit>] [--no-pad-cache] [--spec-draft] [--early-exit] [--swork-i16] [--ee-thresh-q18 N] [--ee-min-rosa N] [--ee-hi-conf-q18 N] [--ee-margin-q18 N] [--threads auto|N] [--max-requests N]",
            env!("CARGO_PKG_VERSION")
        );
        return;
    }

    let res = if args[1] == "--self-test" {
        cmd_self_test()
    } else if args[1] == "--self-test-all" {
        let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
        arkond_cmd::cmd_self_test_all(out_j.as_deref())
    } else if args[1] == "--audit-disasm" {
        if args.len() < 3 {
            Err("Usage: arkond --audit-disasm <disasm_file> [--arch auto|arm64-msvc|aarch64-gnu|x86_64-gnu|riscv64-gnu] [--kernels csv] [--json]".to_string())
        } else {
            let arch = find_opt(&args, "--arch").unwrap_or_else(|| "auto".to_string());
            let kcsv = find_opt(&args, "--kernels");
            let wj = args.iter().any(|a| a == "--json");
            arkond_cmd::cmd_audit_disasm(Path::new(&args[2]), &arch, kcsv.as_deref(), wj)
        }
    } else if args[1] == "arktok-selftest" {
        arktok02::run_arktok02_selftest().map(|js| println!("{}", js))
    } else if args[1] == "pack-arkpwr3" {
        if args.len() < 4 {
            Err("Usage: arkond pack-arkpwr3 <in.arkpwr2|.arkpwr3> <out.arkpwr3> [--profile compact|speed_aligned64] [--with-coarse4|--no-coarse4] [--wide256|--no-wide256] [--wide256-brick|--no-wide256-brick] [--pack-4in13|--no-pack-4in13] [--unpadded-sft|--no-unpadded-sft] [--emb-i4|--emb-i8] [--arkpwr4] [--json]".to_string())
        } else {
            let prof_opt = find_opt(&args, "--profile");
            let prof_res: Result<(bool, Option<bool>), String> = match prof_opt.as_deref() {
                None => Ok((false, None)),
                Some("compact") => Ok((true, Some(true))),
                Some("speed_aligned64") => Ok((true, Some(false))),
                Some(bad) => Err(format!("Unknown --profile '{}': expected compact or speed_aligned64", bad)),
            };
            match prof_res {
                Err(e) => Err(e),
                Ok((p_ok, p_p13)) => {
                    let with_c4 = if args.iter().any(|a| a == "--with-coarse4") {
                        Some(true)
                    } else if args.iter().any(|a| a == "--no-coarse4") {
                        Some(false)
                    } else if p_ok {
                        Some(false)
                    } else {
                        None
                    };
                    let unpadded_opt = if args.iter().any(|a| a == "--unpadded-sft") {
                        Some(true)
                    } else if args.iter().any(|a| a == "--no-unpadded-sft") {
                        Some(false)
                    } else if p_ok {
                        Some(true)
                    } else {
                        None
                    };
                    let emb_i4_opt = if args.iter().any(|a| a == "--emb-i4") {
                        Some(true)
                    } else if args.iter().any(|a| a == "--emb-i8") {
                        Some(false)
                    } else if p_ok {
                        Some(true)
                    } else {
                        None
                    };
                    let with_w256 = !args.iter().any(|a| a == "--no-wide256");
                    let with_w256_br = !args.iter().any(|a| a == "--no-wide256-brick");
                    let with_p13 = if let Some(pp) = p_p13 {
                        if args.iter().any(|a| a == "--pack-4in13") { true } else if args.iter().any(|a| a == "--no-pack-4in13") { false } else { pp }
                    } else {
                        !args.iter().any(|a| a == "--no-pack-4in13")
                    };
                    let want_p4 = p_ok || args.iter().any(|a| a == "--arkpwr4");
                    let wj = args.iter().any(|a| a == "--json");
                    arkond_cmd::cmd_pack_arkpwr3_ex2(
                        Path::new(&args[2]),
                        Path::new(&args[3]),
                        with_c4,
                        with_w256,
                        with_w256_br,
                        with_p13,
                        unpadded_opt,
                        emb_i4_opt,
                        want_p4,
                        wj,
                    )
                }
            }
        }
    } else if args[1] == "pack-arktok" {
        if args.len() < 4 {
            Err("Usage: arkond pack-arktok <rwkv_vocab.txt> <out.arktok2> [--append-to <model.arkpwr2>] [--pad-vocab 65536] [--json]".to_string())
        } else {
            let app = find_opt(&args, "--append-to").map(PathBuf::from);
            let pad_v = find_opt(&args, "--pad-vocab").and_then(|s| s.parse::<usize>().ok()).unwrap_or(65_536);
            let wj = args.iter().any(|a| a == "--json");
            arktok02::cmd_pack_arktok(Path::new(&args[2]), Path::new(&args[3]), app.as_deref(), pad_v, wj)
        }
    } else if args[1] == "chat" {
        let mp = find_opt(&args, "--mosaic").map(PathBuf::from);
        let mk_mini = find_opt(&args, "--make-mini").map(PathBuf::from);
        let tp = find_opt(&args, "--tokenizer").map(PathBuf::from);
        let up = find_opt(&args, "--unit-cartridge").map(PathBuf::from);
        let sd = args.iter().any(|a| a == "--spec-draft");
        let cs = args.iter().any(|a| a == "--calc-shunt");
        let ee = args.iter().any(|a| a == "--early-exit");
        let sw16 = args.iter().any(|a| a == "--swork-i16");
        let pcache = !args.iter().any(|a| a == "--no-pad-cache");
        let ee_thr = find_opt(&args, "--ee-thresh-q18").and_then(|s| s.parse::<i32>().ok()).unwrap_or(-524_288);
        let ee_mr = find_opt(&args, "--ee-min-rosa").and_then(|s| s.parse::<i32>().ok()).unwrap_or(196_608);
        let ee_hc = find_opt(&args, "--ee-hi-conf-q18").and_then(|s| s.parse::<i32>().ok());
        let ee_mg = find_opt(&args, "--ee-margin-q18").and_then(|s| s.parse::<i32>().ok());
        let mov = find_opt(&args, "--mode").and_then(|s| s.parse::<i32>().ok());
        let sft_ov = if args.iter().any(|a| a == "--sft-align") {
            Some(true)
        } else if args.iter().any(|a| a == "--no-sft-align") {
            Some(false)
        } else {
            None
        };
        let nth = parse_threads_opt(&args);
        let pr = find_opt(&args, "--prompt");
        let mt = find_opt(&args, "--max-tokens").and_then(|s| s.parse::<usize>().ok()).unwrap_or(16);
        let wj = args.iter().any(|a| a == "--json");
        if let Some(srv) = find_opt(&args, "--serve") {
            let max_r = find_opt(&args, "--max-requests").and_then(|s| s.parse::<u64>().ok());
            let dir = find_opt(&args, "--dir").map(PathBuf::from);
            let api_k = find_opt(&args, "--api-key");
            if let Some(ref sp) = mk_mini {
                let _ = arkond_cmd::cmd_chat_mosaic(None, Some(sp.as_path()), None, None, false, false, false, false, true, -524_288, 196_608, None, None, None, None, nth, Some("/savepoint"), 1, true);
            }
            let eff_mp = mp.or(mk_mini);
            cmd_serve(&srv, dir.as_deref(), None, eff_mp.as_deref(), tp.as_deref(), up.as_deref(), sd, ee, sw16, pcache, ee_thr, ee_mr, ee_hc, ee_mg, nth, max_r, api_k)
        } else {
            arkond_cmd::cmd_chat_mosaic(mp.as_deref(), mk_mini.as_deref(), tp.as_deref(), up.as_deref(), sd, cs, ee, sw16, pcache, ee_thr, ee_mr, ee_hc, ee_mg, mov, sft_ov, nth, pr.as_deref(), mt, wj)
        }
    } else if args[1] == "run-arkar" {
        arkond_cmd::cmd_run_arkar(&args[2..])
    } else if args[1] == "merge-diloco" {
        let kw = find_opt(&args, "--workers").and_then(|s| s.parse::<usize>().ok()).unwrap_or(3);
        let ne = find_opt(&args, "--elems").and_then(|s| s.parse::<usize>().ok()).unwrap_or(4096);
        let mu = find_opt(&args, "--mu-q18").and_then(|s| s.parse::<i32>().ok()).unwrap_or(196_608);
        let eta = find_opt(&args, "--eta-q18").and_then(|s| s.parse::<i32>().ok()).unwrap_or(262_144);
        let ties = args.iter().any(|a| a == "--ties") || !args.iter().any(|a| a == "--no-ties");
        let out_p = find_opt(&args, "--out").map(PathBuf::from);
        arkond_cmd::cmd_merge_diloco(kw, ne, mu, eta, ties, out_p.as_deref())
    } else if args[1] == "grow-ckpt" {
        let nl = find_opt(&args, "--layers").and_then(|s| s.parse::<usize>().ok()).unwrap_or(3);
        let dm = find_opt(&args, "--d-model").and_then(|s| s.parse::<usize>().ok()).unwrap_or(16);
        let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
        arkond_cmd::cmd_grow_ckpt(nl, dm, out_j.as_deref())
    } else if args[1] == "arkql" || args[1] == "--arkql" {
        if args.len() >= 3 && args[2] == "live-weights" {
            let Some(wp) = find_opt(&args, "--weights") else {
                eprintln!("{{\"status\":\"error\",\"error\":\"missing --weights <weights.arkhal>\"}}");
                std::process::exit(1);
            };
            let Some(q) = find_opt(&args, "--query") else {
                eprintln!("{{\"status\":\"error\",\"error\":\"missing --query <ARKQL>\"}}");
                std::process::exit(1);
            };
            let arkt_p = find_opt(&args, "--arkt").map(PathBuf::from);
            let out_db = find_opt(&args, "--out-arkdb").map(PathBuf::from);
            let sb = find_opt(&args, "--sandbox").map(PathBuf::from);
            cmd_arkql_live_weights(Path::new(&wp), arkt_p.as_deref(), &q, out_db.as_deref(), sb.as_deref())
        } else {
            let mut sub_args = vec!["arkql".to_string()];
            if args.len() >= 2 {
                sub_args.extend_from_slice(&args[2..]);
            }
            let rc = arkql_engine::cli_entry(&sub_args);
            if rc == 0 { Ok(()) } else { Err(format!("arkql exited with code {}", rc)) }
        }
    } else if args[1] == "--bench-unhobblex" {
        let want_json = args.iter().any(|a| a == "--json");
        let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
        cmd_bench_unhobblex(!want_json, out_j.as_deref())
    } else if args[1] == "--generate" {
        if args.len() < 3 {
            Err("Usage: arkond --generate <weights.arkhal> --readout <weights.arkro> [--prompt <text> | --toks <p.toks>]".to_string())
        } else {
            let Some(ro_s) = find_opt(&args, "--readout") else {
                eprintln!("{{\"status\":\"error\",\"error\":\"missing --readout <weights.arkro>\"}}");
                std::process::exit(1);
            };
            let prompt_s = find_opt(&args, "--prompt");
            let toks_p = find_opt(&args, "--toks").map(PathBuf::from);
            let max_t = find_opt(&args, "--tokens").and_then(|s| s.parse::<usize>().ok()).unwrap_or(32);
            let skip = find_opt(&args, "--skip-mode").and_then(|s| s.parse::<i32>().ok()).unwrap_or(ARKON_SKIP_RELU2_EXACT);
            let rep_q16 = find_opt(&args, "--rep-pen-q16").and_then(|s| s.parse::<i64>().ok()).unwrap_or(16_384);
            let rosa_b = args.iter().any(|a| a == "--rosa-burst");
            let rp_mode = if args.iter().any(|a| a == "--reach-prune" || a == "--reach-prune-isrc") {
                2
            } else if args.iter().any(|a| a == "--reach-prune-holder") {
                1
            } else {
                0
            };
            let r_chk = args.iter().any(|a| a == "--reach-check");
            let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
            cmd_generate(
                Path::new(&args[2]),
                Path::new(&ro_s),
                prompt_s.as_deref(),
                toks_p.as_deref(),
                max_t,
                skip,
                rep_q16,
                rosa_b,
                rp_mode,
                r_chk,
                out_j.as_deref(),
            )
        }
    } else if args[1] == "bench" || args[1] == "--bench-plain" {
        let want_json = args.iter().any(|a| a == "--json");
        let plain_human = !want_json && (args.iter().any(|a| a == "--plain") || args[1] == "bench");
        let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
        cmd_bench_plain(plain_human, out_j.as_deref())
    } else if args[1] == "--bench-q14-18" {
        if args.len() < 4 {
            Err("Usage: arkond --bench-q14-18 <weights.arkhal> <tokens.bin>".to_string())
        } else {
            let skip = find_opt(&args, "--skip-mode")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(ARKON_SKIP_RELU2_EXACT);
            let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
            let out_s = find_opt(&args, "--out-state").map(PathBuf::from);
            let out_x = find_opt(&args, "--out-x").map(PathBuf::from);
            cmd_bench_q14_18(
                Path::new(&args[2]),
                Path::new(&args[3]),
                skip,
                out_j.as_deref(),
                out_s.as_deref(),
                out_x.as_deref(),
            )
        }
    } else if args[1] == "--bench-zeroskip" {
        if args.len() < 3 {
            Err("Usage: arkond --bench-zeroskip <channelmix.arkcm>".to_string())
        } else {
            let iters = find_opt(&args, "--iters")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
            cmd_bench_zeroskip(Path::new(&args[2]), iters, out_j.as_deref())
        }
    } else if args[1] == "--bench-mmap" {
        if args.len() < 3 {
            Err("Usage: arkond --bench-mmap <dir>".to_string())
        } else {
            let swaps = find_opt(&args, "--swaps")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200);
            let arena_mib = find_opt(&args, "--arena-mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(80);
            let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
            cmd_bench_mmap(Path::new(&args[2]), swaps, arena_mib, out_j.as_deref())
        }
    } else if args[1] == "--bench-rosa" {
        if args.len() < 3 {
            Err("Usage: arkond --bench-rosa <corpus.txt>".to_string())
        } else {
            let queries = find_opt(&args, "--queries")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(200);
            let draft_k = find_opt(&args, "--draft-k")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(16);
            let out_j = find_opt(&args, "--out-json").map(PathBuf::from);
            cmd_bench_rosa(Path::new(&args[2]), queries, draft_k, out_j.as_deref())
        }
    } else if args[1] == "--make-arkplug" {
        if args.len() < 3 {
            Err("Usage: arkond --make-arkplug <out.arkplug>".to_string())
        } else {
            cmd_make_synthetic_arkplug(Path::new(&args[2]), 32, 16, 4096, 16384)
        }
    } else if args[1] == "--serve" {
        if args.len() < 3 {
            Err("Usage: arkond --serve <host:port>".to_string())
        } else {
            let dir = find_opt(&args, "--dir").map(PathBuf::from);
            let wp = find_opt(&args, "--weights").map(PathBuf::from);
            let mp = find_opt(&args, "--mosaic").map(PathBuf::from);
            let tp = find_opt(&args, "--tokenizer").map(PathBuf::from);
            let up = find_opt(&args, "--unit-cartridge").map(PathBuf::from);
            let sd = args.iter().any(|a| a == "--spec-draft");
            let ee = args.iter().any(|a| a == "--early-exit");
            let sw16 = args.iter().any(|a| a == "--swork-i16");
            let pcache = !args.iter().any(|a| a == "--no-pad-cache");
            let ee_thr = find_opt(&args, "--ee-thresh-q18").and_then(|s| s.parse::<i32>().ok()).unwrap_or(-524_288);
            let ee_mr = find_opt(&args, "--ee-min-rosa").and_then(|s| s.parse::<i32>().ok()).unwrap_or(196_608);
            let ee_hc = find_opt(&args, "--ee-hi-conf-q18").and_then(|s| s.parse::<i32>().ok());
            let ee_mg = find_opt(&args, "--ee-margin-q18").and_then(|s| s.parse::<i32>().ok());
            let nth = parse_threads_opt(&args);
            let max_r = find_opt(&args, "--max-requests").and_then(|s| s.parse::<u64>().ok());
            let api_k = find_opt(&args, "--api-key");
            cmd_serve(&args[2], dir.as_deref(), wp.as_deref(), mp.as_deref(), tp.as_deref(), up.as_deref(), sd, ee, sw16, pcache, ee_thr, ee_mr, ee_hc, ee_mg, nth, max_r, api_k)
        }
    } else {
        Err(format!("Unknown subcommand: {}", args[1]))
    };

    if let Err(err) = res {
        eprintln!("{{\"status\":\"error\",\"error\":\"{}\"}}", json_escape(&err));
        std::process::exit(1);
    }
}
