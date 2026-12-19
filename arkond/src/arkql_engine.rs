#![forbid(unsafe_code)]
#![allow(dead_code)]
//! Wave 15 — Stand 15.3 (`Task #25`):
//! `arkql_engine.rs` — Zero-Crate Safe Native Rust (`#![forbid(unsafe_code)]`, `0` External Crates)
//! Live `.arkdb` Tomography & Reversible `.arkpatch` Micro-Surgery Engine (`ARKQL`).
//!
//! Compiles BOTH standalone:
//!   `rustc --edition=2021 -C opt-level=3 arkond_native/src/arkql_engine.rs -o /tmp/arkql_native`
//! AND cleanly as `pub mod arkql_engine;` inside `arkond_native/src/main.rs`!
//!
//! Guarantees `100.000000%` bit-exact `Q14.18` (`i32`) & cryptographic `SHA-256` parity with
//! `tpu_pallas_wkv7/arkon_arkql_live_tomography.py` across `x86_64` and `ARM64` (`0` float ops in engine core).

use std::collections::HashMap;
use std::env;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

// ============================================================================
// 0. Fixed-Point `Q14.18` / `Q16` / `Q24` Constants & Pure-Integer Math
// ============================================================================

pub const Q16_SHIFT: u32 = 16;
pub const Q18_SHIFT: u32 = 18;
pub const Q24_SHIFT: u32 = 24;

pub const Q16_ONE: i64 = 1i64 << Q16_SHIFT; // 65,536
pub const Q18_ONE: i64 = 1i64 << Q18_SHIFT; // 262,144
pub const Q24_ONE: i64 = 1i64 << Q24_SHIFT; // 16,777,216

pub const I32_SYM_MAX: i64 = 2_147_483_647;
pub const I32_SYM_MIN: i64 = -2_147_483_647;

pub const DRIFT_DENOM_FLOOR_Q18: u128 = 262;
pub const SM_TIKHONOV_GUARD_Q24: i64 = 168;

pub const ARKQDB_MAGIC: &[u8; 8] = b"ARKQDB01";
pub const ARKPCH_MAGIC: &[u8; 8] = b"ARKPCH01";
pub const ARKFTR_MAGIC: &[u8; 8] = b"ARKFTR01";
pub const ARKHAL_ALIGN: usize = 64;

pub const PATCH_OP_APPLY_RANK_R: u16 = 1;
pub const PATCH_OP_EXCISE_SUBSPACE: u16 = 2;
pub const PATCH_OP_UNREAD_TAPE: u16 = 3;

pub const MAX_PATCH_RANK: usize = 8;
pub const MAX_UNREAD_STEPS: usize = 64;
pub const MAX_INSPECT_LIMIT: usize = 2048;
pub const MAX_AST_DEPTH: usize = 16;
pub const MAX_QUERY_BYTES: usize = 262_144;

const FORBIDDEN_KEYWORDS: &[&str] = &[
    "DROP",
    "DELETE",
    "ALTER",
    "TRUNCATE",
    "INSERT",
    "UPDATE",
    "UNION",
    "EXEC",
    "EXECUTE",
    "SYSTEM",
    "SHELL",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "COPY",
    "LOAD_EXTENSION",
    "GRANT",
    "REVOKE",
    "CREATE",
    "IMPORT",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArkqlError {
    Syntax(String),
    SecurityViolation(String),
    IntegrityMismatch(String),
    Execution(String),
    Io(String),
}

impl fmt::Display for ArkqlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArkqlError::Syntax(s) => write!(f, "ArkqlSyntaxError: {}", s),
            ArkqlError::SecurityViolation(s) => write!(f, "ArkqlSecurityError: {}", s),
            ArkqlError::IntegrityMismatch(s) => write!(f, "ArkqlIntegrityError: {}", s),
            ArkqlError::Execution(s) => write!(f, "ArkqlExecutionError: {}", s),
            ArkqlError::Io(s) => write!(f, "ArkqlIoError: {}", s),
        }
    }
}

#[inline]
pub const fn align64(n: usize) -> usize {
    (n + (ARKHAL_ALIGN - 1)) & !(ARKHAL_ALIGN - 1)
}

#[inline]
pub fn clamp_i32_sym(val: i64) -> i32 {
    if val > I32_SYM_MAX {
        I32_SYM_MAX as i32
    } else if val < I32_SYM_MIN {
        I32_SYM_MIN as i32
    } else {
        val as i32
    }
}

#[inline]
pub fn clamp_i32_sym_i128(val: i128) -> i32 {
    if val > (I32_SYM_MAX as i128) {
        I32_SYM_MAX as i32
    } else if val < (I32_SYM_MIN as i128) {
        I32_SYM_MIN as i32
    } else {
        val as i32
    }
}

/// Exact integer floor square root `floor(sqrt(n))` across the entire `u128` range (`0` float ops!).
#[inline]
pub fn isqrt_u128(n: u128) -> u64 {
    if n < 2 {
        return n as u64;
    }
    let shift = (128 - n.leading_zeros() + 1) & !1;
    let mut x: u128 = 1u128 << (shift / 2);
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            return x as u64;
        }
        x = nx;
    }
}

/// Pure-integer decimal string -> `Q14.18` (`i64`) parser (`0` floating-point parser variance!).
pub fn parse_decimal_to_q18(lit: &str) -> Result<i64, ArkqlError> {
    let s = lit.trim();
    if s.is_empty() {
        return Err(ArkqlError::Syntax("Empty numeric literal".to_string()));
    }
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let mut neg = false;
    if bytes[0] == b'-' {
        neg = true;
        pos = 1;
    } else if bytes[0] == b'+' {
        pos = 1;
    }
    let body = &s[pos..];
    if body.is_empty() {
        return Err(ArkqlError::Syntax(format!("Malformed numeric literal {:?}", lit)));
    }
    let mut parts = body.split('.');
    let int_part_raw = parts.next().unwrap_or("");
    let frac_part_opt = parts.next();
    if parts.next().is_some() {
        return Err(ArkqlError::Syntax(format!("Malformed decimal literal {:?}", lit)));
    }
    let int_part = if int_part_raw.is_empty() { "0" } else { int_part_raw };
    if !int_part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ArkqlError::Syntax(format!("Non-digit in decimal literal {:?}", lit)));
    }
    if int_part.len() > 12 {
        return Err(ArkqlError::SecurityViolation(format!(
            "Numeric literal magnitude overflow {:?}",
            lit
        )));
    }
    let frac_raw = frac_part_opt.unwrap_or("");
    if !frac_raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ArkqlError::Syntax(format!("Non-digit in fractional literal {:?}", lit)));
    }
    let frac_slice = if frac_raw.len() > 18 { &frac_raw[..18] } else { frac_raw };
    let k = frac_slice.len() as u32;
    let mut denom: u128 = 1;
    for _ in 0..k {
        denom *= 10;
    }
    let int_val: u128 = int_part
        .parse::<u128>()
        .map_err(|_| ArkqlError::Syntax(format!("Bad integer part in {:?}", lit)))?;
    let frac_val: u128 = if frac_slice.is_empty() {
        0
    } else {
        frac_slice
            .parse::<u128>()
            .map_err(|_| ArkqlError::Syntax(format!("Bad fractional part in {:?}", lit)))?
    };
    let numer = int_val * denom + frac_val;
    let mag_q18 = ((numer * (Q18_ONE as u128)) + (denom / 2)) / denom;
    let signed = if neg { -(mag_q18 as i128) } else { mag_q18 as i128 };
    Ok(signed as i64)
}

// ============================================================================
// 1. Zero-Crate IEEE CRC-32 & FIPS 180-4 Cryptographic SHA-256
// ============================================================================

pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256Hasher {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            Self::compress_block(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            Self::compress_block(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.buf);
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&self.state[i].to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn sha256_i32_slice_le(data: &[i32]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    let mut chunk_buf = [0u8; 4096];
    let mut off = 0usize;
    while off < data.len() {
        let take = (data.len() - off).min(1024);
        for k in 0..take {
            let le = data[off + k].to_le_bytes();
            let p = k * 4;
            chunk_buf[p..p + 4].copy_from_slice(&le);
        }
        h.update(&chunk_buf[..take * 4]);
        off += take;
    }
    h.finalize()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// 2. Security Validators
// ============================================================================

pub fn validate_patch_id(pid: &str) -> Result<String, ArkqlError> {
    if pid.is_empty() || pid.len() > 24 {
        return Err(ArkqlError::SecurityViolation(format!(
            "Invalid patch_id {:?}: length must be 1..24",
            pid
        )));
    }
    if pid.contains("..") {
        return Err(ArkqlError::SecurityViolation(format!(
            "Path traversal '..' forbidden in patch_id {:?}",
            pid
        )));
    }
    for b in pid.bytes() {
        if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-') {
            return Err(ArkqlError::SecurityViolation(format!(
                "Illegal char in patch_id {:?}",
                pid
            )));
        }
    }
    Ok(pid.to_string())
}

pub fn validate_savepoint_name(nm: &str) -> Result<String, ArkqlError> {
    if nm.is_empty() || nm.len() > 32 {
        return Err(ArkqlError::SecurityViolation(format!(
            "Invalid savepoint name {:?}",
            nm
        )));
    }
    let bs = nm.as_bytes();
    if !(bs[0].is_ascii_alphabetic() || bs[0] == b'_') {
        return Err(ArkqlError::SecurityViolation(format!(
            "Savepoint {:?} must start with letter or '_'",
            nm
        )));
    }
    if !bs.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(ArkqlError::SecurityViolation(format!(
            "Illegal char in savepoint {:?}",
            nm
        )));
    }
    let up = nm.to_ascii_uppercase();
    if FORBIDDEN_KEYWORDS.contains(&up.as_str()) {
        return Err(ArkqlError::SecurityViolation(format!(
            "Forbidden keyword {:?} as savepoint",
            nm
        )));
    }
    Ok(nm.to_string())
}

pub fn validate_safe_patch_filename(filename: &str) -> Result<String, ArkqlError> {
    if !filename.ends_with(".arkpatch") || filename.len() <= 9 || filename.len() > 73 {
        return Err(ArkqlError::SecurityViolation(format!(
            "Unsafe .arkpatch filename {:?}",
            filename
        )));
    }
    if filename.contains("..")
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains(':')
        || filename.contains('\0')
    {
        return Err(ArkqlError::SecurityViolation(format!(
            "Path traversal blocked in filename {:?}",
            filename
        )));
    }
    for b in filename.bytes() {
        if !(b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-') {
            return Err(ArkqlError::SecurityViolation(format!(
                "Illegal byte in filename {:?}",
                filename
            )));
        }
    }
    Ok(filename.to_string())
}

pub fn validate_entity_pin_string(entity: &str) -> Result<String, ArkqlError> {
    let blen = entity.as_bytes().len();
    if blen == 0 || blen > 256 {
        return Err(ArkqlError::SecurityViolation(format!(
            "Entity pin byte length {} outside 1..256",
            blen
        )));
    }
    for ch in entity.chars() {
        let code = ch as u32;
        if code < 0x20 || code == 0x7F {
            return Err(ArkqlError::SecurityViolation(format!(
                "Control char 0x{:02X} forbidden in PIN ATTEND",
                code
            )));
        }
    }
    if entity.contains("--")
        || entity.contains("/*")
        || entity.contains("*/")
        || entity.contains(';')
        || entity.contains('\0')
    {
        return Err(ArkqlError::SecurityViolation(format!(
            "Injection sequence forbidden in PIN ATTEND {:?}",
            entity
        )));
    }
    Ok(entity.trim().to_string())
}

// ============================================================================
// 3. Pure-Integer `Q14.18` Live Tomography & MGS Orthonormalizer
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMetricField {
    Layer,
    Head,
    TorusRow,
    TorusCol,
    FrobNorm,
    DriftVsRef,
    SlowAnchorRatio48_64,
    FastEnergy0_48,
    EffRankProxy,
}

impl HeadMetricField {
    pub fn parse_alias(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "layer" => Some(Self::Layer),
            "head" => Some(Self::Head),
            "torus_row" => Some(Self::TorusRow),
            "torus_col" => Some(Self::TorusCol),
            "frob_norm" => Some(Self::FrobNorm),
            "drift" | "drift_vs_ref" => Some(Self::DriftVsRef),
            "slow_ratio" | "slow_anchor_ratio_48_64" => Some(Self::SlowAnchorRatio48_64),
            "fast_energy" | "fast_energy_0_48" => Some(Self::FastEnergy0_48),
            "eff_rank" | "eff_rank_proxy" => Some(Self::EffRankProxy),
            _ => None,
        }
    }

    pub fn is_integer_index(self) -> bool {
        matches!(self, Self::Layer | Self::Head | Self::TorusRow | Self::TorusCol)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HeadTomographyRow {
    pub layer: i64,
    pub head: i64,
    pub torus_row: i64,
    pub torus_col: i64,
    pub frob_norm_q18: i64,
    pub drift_vs_ref_q18: i64,
    pub slow_anchor_ratio_48_64_q18: i64,
    pub fast_energy_0_48_q18: i64,
    pub eff_rank_proxy_q18: i64,
}

/// Pure-integer `ROUND_HALF_EVEN` decimal formatter inside `arkql_engine.rs` (`0` floats, `0` external deps).
#[inline]
fn arkql_div_rne_u128(prod: u128, den: u128) -> u128 {
    if den == 0 {
        return 0;
    }
    let quot = prod / den;
    let rem = prod % den;
    let diff = den - rem;
    let up = if rem > diff {
        true
    } else if rem < diff {
        false
    } else {
        (quot & 1) == 1
    };
    if up { quot + 1 } else { quot }
}

#[inline]
fn arkql_fmt_scaled(num: u128, den: u128, dec: u32) -> String {
    let w = dec as usize;
    if den == 0 {
        return format!("0.{}", "0".repeat(w));
    }
    let scale = 10u128.pow(dec);
    let v = arkql_div_rne_u128(num.saturating_mul(scale), den);
    format!("{}.{:0width$}", v / scale, v % scale, width = w)
}

#[inline]
fn arkql_fmt_q18_6(q: i64) -> String {
    let neg = q < 0;
    let a = q.unsigned_abs() as u128;
    let sv = arkql_div_rne_u128(a * 1_000_000, 1u128 << 18);
    if neg && sv > 0 {
        format!("-{}.{:06}", sv / 1_000_000, sv % 1_000_000)
    } else {
        format!("{}.{:06}", sv / 1_000_000, sv % 1_000_000)
    }
}

impl HeadTomographyRow {
    #[inline]
    pub fn metric_raw(&self, f: HeadMetricField) -> i64 {
        match f {
            HeadMetricField::Layer => self.layer,
            HeadMetricField::Head => self.head,
            HeadMetricField::TorusRow => self.torus_row,
            HeadMetricField::TorusCol => self.torus_col,
            HeadMetricField::FrobNorm => self.frob_norm_q18,
            HeadMetricField::DriftVsRef => self.drift_vs_ref_q18,
            HeadMetricField::SlowAnchorRatio48_64 => self.slow_anchor_ratio_48_64_q18,
            HeadMetricField::FastEnergy0_48 => self.fast_energy_0_48_q18,
            HeadMetricField::EffRankProxy => self.eff_rank_proxy_q18,
        }
    }

    pub fn to_json(&self) -> String {
        let f = |q: i64| -> String { arkql_fmt_q18_6(q) };
        format!(
            "{{\"layer\":{},\"head\":{},\"torus_row\":{},\"torus_col\":{},\"frob_norm_q18\":{},\"frob_norm\":{},\"drift_vs_ref_q18\":{},\"drift_vs_ref\":{},\"slow_anchor_ratio_48_64_q18\":{},\"slow_anchor_ratio_48_64\":{},\"fast_energy_0_48_q18\":{},\"fast_energy_0_48\":{},\"eff_rank_proxy_q18\":{},\"eff_rank_proxy\":{}}}",
            self.layer,
            self.head,
            self.torus_row,
            self.torus_col,
            self.frob_norm_q18,
            f(self.frob_norm_q18),
            self.drift_vs_ref_q18,
            f(self.drift_vs_ref_q18),
            self.slow_anchor_ratio_48_64_q18,
            f(self.slow_anchor_ratio_48_64_q18),
            self.fast_energy_0_48_q18,
            f(self.fast_energy_0_48_q18),
            self.eff_rank_proxy_q18,
            f(self.eff_rank_proxy_q18),
        )
    }
}

#[inline]
pub fn compute_head_tomography_row_q18(
    layer: usize,
    head: usize,
    tile: &[i32],
    ref_tile: Option<&[i32]>,
) -> HeadTomographyRow {
    debug_assert_eq!(tile.len(), 4096);
    let mut row_energies = [0u128; 64];
    let mut e_tot: u128 = 0;
    let mut e_fast: u128 = 0;
    let mut e_ref: u128 = 0;
    let mut e_diff: u128 = 0;

    if let Some(rt) = ref_tile {
        debug_assert_eq!(rt.len(), 4096);
        for i in 0..64 {
            let base = i * 64;
            let s_row = &tile[base..base + 64];
            let r_row = &rt[base..base + 64];
            let mut re_fast: u128 = 0;
            let mut re_slow: u128 = 0;
            for j in 0..48 {
                let sv = s_row[j] as i64;
                let rv = r_row[j] as i64;
                let dv = sv - rv;
                re_fast += ((sv as i128) * (sv as i128)) as u128;
                e_ref += ((rv as i128) * (rv as i128)) as u128;
                e_diff += ((dv as i128) * (dv as i128)) as u128;
            }
            for j in 48..64 {
                let sv = s_row[j] as i64;
                let rv = r_row[j] as i64;
                let dv = sv - rv;
                re_slow += ((sv as i128) * (sv as i128)) as u128;
                e_ref += ((rv as i128) * (rv as i128)) as u128;
                e_diff += ((dv as i128) * (dv as i128)) as u128;
            }
            let re = re_fast + re_slow;
            row_energies[i] = re;
            e_fast += re_fast;
            e_tot += re;
        }
    } else {
        for i in 0..64 {
            let base = i * 64;
            let s_row = &tile[base..base + 64];
            let mut re_fast: u128 = 0;
            let mut re_slow: u128 = 0;
            for j in 0..48 {
                let sv = s_row[j] as i64;
                re_fast += ((sv as i128) * (sv as i128)) as u128;
            }
            for j in 48..64 {
                let sv = s_row[j] as i64;
                re_slow += ((sv as i128) * (sv as i128)) as u128;
            }
            let re = re_fast + re_slow;
            row_energies[i] = re;
            e_fast += re_fast;
            e_tot += re;
        }
        e_diff = e_tot;
    }

    let e_slow = e_tot - e_fast;
    let frob_q18 = isqrt_u128(e_tot) as i64;
    let fast_q18 = isqrt_u128(e_fast) as i64;
    let slow_ratio_q18 = if e_tot == 0 {
        0i64
    } else {
        (((e_slow << 18) + (e_tot >> 1)) / e_tot) as i64
    };

    let diff_frob = isqrt_u128(e_diff) as u128;
    let ref_frob = isqrt_u128(e_ref) as u128;
    let denom_ref = if ref_frob > DRIFT_DENOM_FLOOR_Q18 {
        ref_frob
    } else {
        DRIFT_DENOM_FLOOR_Q18
    };
    let drift_q18 = (((diff_frob << 18) + (denom_ref >> 1)) / denom_ref) as i64;

    let eff_rank_q18 = if e_tot == 0 {
        0i64
    } else {
        let sh: u32 = if e_tot < (1u128 << 54) { 0 } else { 20 };
        let mut e_s: u128 = 0;
        let mut sq_s: u128 = 0;
        for &re_i in &row_energies {
            let rs = re_i >> sh;
            e_s += rs;
            sq_s += rs * rs;
        }
        if sq_s == 0 {
            Q18_ONE
        } else {
            ((((e_s * e_s) << 18) + (sq_s >> 1)) / sq_s) as i64
        }
    };

    HeadTomographyRow {
        layer: layer as i64,
        head: head as i64,
        torus_row: (head / 8) as i64,
        torus_col: (head % 8) as i64,
        frob_norm_q18: frob_q18,
        drift_vs_ref_q18: drift_q18,
        slow_anchor_ratio_48_64_q18: slow_ratio_q18,
        fast_energy_0_48_q18: fast_q18,
        eff_rank_proxy_q18: eff_rank_q18,
    }
}

pub fn mgs_orthonormalize_q18(basis_in: &[[i32; 64]]) -> Vec<[i32; 64]> {
    let mut out: Vec<[i32; 64]> = Vec::with_capacity(basis_in.len());
    for row in basis_in {
        let mut w = [0i128; 64];
        for j in 0..64 {
            w[j] = row[j] as i128;
        }
        for prev in &out {
            let mut dot_wp: i128 = 0;
            for j in 0..64 {
                dot_wp += w[j] * (prev[j] as i128);
            }
            let proj_q18 = (dot_wp + (1i128 << 17)) >> 18;
            for j in 0..64 {
                w[j] -= (proj_q18 * (prev[j] as i128) + (1i128 << 17)) >> 18;
            }
        }
        let mut e_w: u128 = 0;
        for j in 0..64 {
            e_w += (w[j] * w[j]) as u128;
        }
        let norm_w = isqrt_u128(e_w) as i128;
        let mut b_hat = [0i32; 64];
        if norm_w > 0 {
            for j in 0..64 {
                let q = (w[j] << 18) / norm_w; // Rust `/` truncates toward zero!
                b_hat[j] = clamp_i32_sym_i128(q);
            }
        }
        out.push(b_hat);
    }
    out
}

// ============================================================================
// 4. Token Tape Frame & Pure-Integer Sherman-Morrison `A_t^{-1}` Un-Read
// ============================================================================

#[derive(Clone)]
pub struct TapeFrameQ16 {
    pub n_layers: usize,
    pub n_heads: usize,
    /// Packed `[n_layers * n_heads * 5 * 64]` little-endian `i32` (`d_q24, kk_q16, ks_q16, v_q16, a_q16`).
    pub packed: Vec<i32>,
}

impl TapeFrameQ16 {
    pub fn from_bytes(raw: &[u8], n_layers: usize, n_heads: usize) -> Result<Self, ArkqlError> {
        let count = n_layers * n_heads * 5 * 64;
        if raw.len() != count * 4 {
            return Err(ArkqlError::IntegrityMismatch(format!(
                "TapeFrameQ16 byte len {} != {}",
                raw.len(),
                count * 4
            )));
        }
        let mut packed = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            packed.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self {
            n_layers,
            n_heads,
            packed,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.packed.len() * 4);
        for &v in &self.packed {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[inline]
    fn tile_factors(&self, l: usize, h: usize) -> (&[i32], &[i32], &[i32], &[i32], &[i32]) {
        let base = (l * self.n_heads + h) * 320;
        (
            &self.packed[base..base + 64],
            &self.packed[base + 64..base + 128],
            &self.packed[base + 128..base + 192],
            &self.packed[base + 192..base + 256],
            &self.packed[base + 256..base + 320],
        )
    }
}

pub fn forward_wkv7_frame_q18(wkv_in: &[i32], frame: &TapeFrameQ16) -> Vec<i32> {
    let mut out = vec![0i32; wkv_in.len()];
    let nh = frame.n_heads;
    for l in 0..frame.n_layers {
        for h in 0..nh {
            let tile_off = (l * nh + h) * 4096;
            let s = &wkv_in[tile_off..tile_off + 4096];
            let dst = &mut out[tile_off..tile_off + 4096];
            let (d_q24, kk_q16, ks_q16, v_q16, a_q16) = frame.tile_factors(l, h);

            let mut bb = [0i128; 64];
            for j in 0..64 {
                bb[j] = (((kk_q16[j] as i64) * (a_q16[j] as i64) + (1i64 << 15)) >> 16) as i128;
            }
            for i in 0..64 {
                let r_off = i * 64;
                let mut dot_kk: i64 = 0;
                for j in 0..64 {
                    dot_kk += (s[r_off + j] as i64) * (kk_q16[j] as i64);
                }
                let sa_i = ((-dot_kk + (1i64 << 15)) >> 16) as i128;
                let v_i = v_q16[i] as i128;
                for j in 0..64 {
                    let t1 = (s[r_off + j] as i128) * (d_q24[j] as i128);
                    let t2 = (sa_i * bb[j]) << 8;
                    let t3 = (v_i * (ks_q16[j] as i128)) << 10;
                    let s_nxt = (t1 + t2 + t3 + (1i128 << 23)) >> 24;
                    dst[r_off + j] = clamp_i32_sym_i128(s_nxt);
                }
            }
        }
    }
    out
}

pub fn sherman_morrison_unread_frame_q18(wkv_in: &[i32], frame: &TapeFrameQ16) -> Vec<i32> {
    let mut out = vec![0i32; wkv_in.len()];
    let nh = frame.n_heads;
    for l in 0..frame.n_layers {
        for h in 0..nh {
            let tile_off = (l * nh + h) * 4096;
            let s = &wkv_in[tile_off..tile_off + 4096];
            let dst = &mut out[tile_off..tile_off + 4096];
            let (d_q24, kk_q16, ks_q16, v_q16, a_q16) = frame.tile_factors(l, h);

            let mut inv_d_q24 = [0i128; 64];
            let mut u_tilde_q16 = [0i128; 64];
            let mut z_tilde_q16 = [0i128; 64];
            let mut dot_bu_q24: i64 = 0;

            for j in 0..64 {
                let d_j = (d_q24[j] as i64).max(65_536);
                let bb_j = ((kk_q16[j] as i64) * (a_q16[j] as i64) + (1i64 << 15)) >> 16;
                let inv_d = ((1i64 << 48) + (d_j >> 1)) / d_j;
                let u_t = ((kk_q16[j] as i64) * inv_d + (1i64 << 23)) >> 24;
                let z_t = (bb_j * inv_d + (1i64 << 23)) >> 24;
                dot_bu_q24 += (bb_j * u_t + 128) >> 8;
                inv_d_q24[j] = inv_d as i128;
                u_tilde_q16[j] = u_t as i128;
                z_tilde_q16[j] = z_t as i128;
            }

            let mut denom_q24 = Q24_ONE - dot_bu_q24;
            if denom_q24 >= 0 && denom_q24 < SM_TIKHONOV_GUARD_Q24 {
                denom_q24 = SM_TIKHONOV_GUARD_Q24;
            } else if denom_q24 < 0 && denom_q24 > -SM_TIKHONOV_GUARD_Q24 {
                denom_q24 = -SM_TIKHONOV_GUARD_Q24;
            }
            let denom_128 = denom_q24 as i128;

            for i in 0..64 {
                let r_off = i * 64;
                let v_i = v_q16[i] as i64;
                let mut s_mid = [0i128; 64];
                let mut su_q34: i128 = 0;
                for j in 0..64 {
                    let write_q18 = ((v_i * (ks_q16[j] as i64) + (1i64 << 13)) >> 14) as i128;
                    let sm = (s[r_off + j] as i128) - write_q18;
                    s_mid[j] = sm;
                    su_q34 += sm * u_tilde_q16[j];
                }
                let su_q18 = (su_q34 + (1i128 << 15)) >> 16;
                let coeff_q18 = (su_q18 << 24) / denom_128;
                for j in 0..64 {
                    let diag_inv = (s_mid[j] * inv_d_q24[j] + (1i128 << 23)) >> 24;
                    let rank1_inv = (coeff_q18 * z_tilde_q16[j] + (1i128 << 15)) >> 16;
                    dst[r_off + j] = clamp_i32_sym_i128(diag_inv + rank1_inv);
                }
            }
        }
    }
    out
}

// ============================================================================
// 5. `64B`-Aligned `ARKQDB01` & `ARKPCH01` Binary Containers
// ============================================================================

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

pub fn deserialize_arkqdb01(
    raw: &[u8],
) -> Result<(usize, usize, Vec<i32>, Option<Vec<i32>>, Vec<TapeFrameQ16>), ArkqlError> {
    if raw.len() < 64 || (raw.len() % 64) != 0 {
        return Err(ArkqlError::IntegrityMismatch(format!(
            "ARKQDB01 invalid/unaligned size {}",
            raw.len()
        )));
    }
    if &raw[0..8] != ARKQDB_MAGIC || read_u16_le(raw, 8) != 1 {
        return Err(ArkqlError::IntegrityMismatch(
            "Invalid ARKQDB01 magic or version".to_string(),
        ));
    }
    let hcrc_stored = read_u32_le(raw, 56);
    if crc32_ieee(&raw[0..56]) != hcrc_stored {
        return Err(ArkqlError::IntegrityMismatch(
            "ARKQDB01 header CRC32 mismatch".to_string(),
        ));
    }
    let flags = read_u16_le(raw, 10);
    let n_layers = read_u32_le(raw, 12) as usize;
    let n_heads = read_u32_le(raw, 16) as usize;
    let dv = read_u32_le(raw, 20) as usize;
    let dk = read_u32_le(raw, 24) as usize;
    let tape_len = read_u32_le(raw, 28) as usize;
    let state_off = read_u64_le(raw, 32) as usize;
    let ref_off = read_u64_le(raw, 40) as usize;
    let tape_off = read_u64_le(raw, 48) as usize;

    if dv != 64 || dk != 64 || n_layers == 0 || n_heads == 0 || n_layers > 256 || n_heads > 256 {
        return Err(ArkqlError::IntegrityMismatch(
            "ARKQDB01 invalid tensor dimensions".to_string(),
        ));
    }
    let n_elems = n_layers * n_heads * 4096;
    let st_bytes = n_elems * 4;
    if (state_off % 64) != 0 || state_off + st_bytes > raw.len() {
        return Err(ArkqlError::IntegrityMismatch(
            "ARKQDB01 state_offset out of bounds".to_string(),
        ));
    }
    let mut wkv = Vec::with_capacity(n_elems);
    for chunk in raw[state_off..state_off + st_bytes].chunks_exact(4) {
        wkv.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let ref_vec = if (flags & 1) != 0 {
        if (ref_off % 64) != 0 || ref_off + st_bytes > raw.len() {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKQDB01 ref_offset out of bounds".to_string(),
            ));
        }
        let mut rv = Vec::with_capacity(n_elems);
        for chunk in raw[ref_off..ref_off + st_bytes].chunks_exact(4) {
            rv.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Some(rv)
    } else {
        None
    };

    let mut tape = Vec::new();
    if (flags & 2) != 0 && tape_len > 0 {
        let fr_bytes = n_layers * n_heads * 5 * 64 * 4;
        if (tape_off % 64) != 0 || tape_off + tape_len * fr_bytes > raw.len() {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKQDB01 tape_offset out of bounds".to_string(),
            ));
        }
        for ti in 0..tape_len {
            let off_i = tape_off + ti * fr_bytes;
            tape.push(TapeFrameQ16::from_bytes(
                &raw[off_i..off_i + fr_bytes],
                n_layers,
                n_heads,
            )?);
        }
    }
    Ok((n_layers, n_heads, wkv, ref_vec, tape))
}

pub fn serialize_arkqdb01(
    n_layers: usize,
    n_heads: usize,
    wkv: &[i32],
    ref_q18: Option<&[i32]>,
    tape: &[TapeFrameQ16],
) -> Vec<u8> {
    let st_bytes = wkv.len() * 4;
    let s_padded = align64(st_bytes);
    let state_off: usize = 64;
    let mut cur_off = state_off + s_padded;
    let mut flags: u16 = 0;

    let ref_off = if ref_q18.is_some() {
        flags |= 1;
        let ro = cur_off;
        cur_off += s_padded;
        ro
    } else {
        0
    };

    let fr_bytes = n_layers * n_heads * 5 * 64 * 4;
    let tape_off = if !tape.is_empty() {
        flags |= 2;
        let to = cur_off;
        cur_off += align64(tape.len() * fr_bytes);
        to
    } else {
        0
    };

    let mut out = vec![0u8; cur_off];
    out[0..8].copy_from_slice(ARKQDB_MAGIC);
    out[8..10].copy_from_slice(&1u16.to_le_bytes());
    out[10..12].copy_from_slice(&flags.to_le_bytes());
    out[12..16].copy_from_slice(&(n_layers as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(n_heads as u32).to_le_bytes());
    out[20..24].copy_from_slice(&64u32.to_le_bytes());
    out[24..28].copy_from_slice(&64u32.to_le_bytes());
    out[28..32].copy_from_slice(&(tape.len() as u32).to_le_bytes());
    out[32..40].copy_from_slice(&(state_off as u64).to_le_bytes());
    out[40..48].copy_from_slice(&(ref_off as u64).to_le_bytes());
    out[48..56].copy_from_slice(&(tape_off as u64).to_le_bytes());
    let hcrc = crc32_ieee(&out[0..56]);
    out[56..60].copy_from_slice(&hcrc.to_le_bytes());

    for (idx, &v) in wkv.iter().enumerate() {
        let p = state_off + idx * 4;
        out[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }
    if let Some(rv) = ref_q18 {
        for (idx, &v) in rv.iter().enumerate() {
            let p = ref_off + idx * 4;
            out[p..p + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    if !tape.is_empty() {
        for (ti, fr) in tape.iter().enumerate() {
            let fb = fr.to_bytes();
            let p = tape_off + ti * fr_bytes;
            out[p..p + fb.len()].copy_from_slice(&fb);
        }
    }
    out
}

#[derive(Clone)]
pub struct ArkPatchContainer {
    pub patch_id: String,
    pub op_kind: u16,
    pub n_layers_ctx: u16,
    pub n_heads_ctx: u16,
    pub num_records: u32,
    pub rank_or_steps: u16,
    pub pre_sha256: [u8; 32],
    pub post_sha256: [u8; 32],
    pub payload_raw: Vec<u8>,
}

impl ArkPatchContainer {
    pub fn to_aligned_bytes(&self) -> Result<Vec<u8>, ArkqlError> {
        let pid = validate_patch_id(&self.patch_id)?;
        let mut pid_24 = [0u8; 24];
        pid_24[..pid.len()].copy_from_slice(pid.as_bytes());

        let payload_off: usize = 128;
        let raw_len = self.payload_raw.len();
        let footer_off = align64(payload_off + raw_len);
        let total_len = footer_off + 64;

        let mut hdr_0_36 = [0u8; 36];
        hdr_0_36[0..8].copy_from_slice(ARKPCH_MAGIC);
        hdr_0_36[8..10].copy_from_slice(&1u16.to_le_bytes());
        hdr_0_36[10..12].copy_from_slice(&self.op_kind.to_le_bytes());
        hdr_0_36[12..14].copy_from_slice(&self.n_layers_ctx.to_le_bytes());
        hdr_0_36[14..16].copy_from_slice(&self.n_heads_ctx.to_le_bytes());
        hdr_0_36[16..20].copy_from_slice(&self.num_records.to_le_bytes());
        hdr_0_36[20..22].copy_from_slice(&self.rank_or_steps.to_le_bytes());
        hdr_0_36[22..24].copy_from_slice(&0u16.to_le_bytes());
        hdr_0_36[24..28].copy_from_slice(&(payload_off as u32).to_le_bytes());
        hdr_0_36[28..32].copy_from_slice(&(raw_len as u32).to_le_bytes());
        hdr_0_36[32..36].copy_from_slice(&(footer_off as u32).to_le_bytes());

        let mut crc_in = [0u8; 60];
        crc_in[0..36].copy_from_slice(&hdr_0_36);
        crc_in[36..60].copy_from_slice(&pid_24);
        let hcrc = crc32_ieee(&crc_in);

        let mut blob = vec![0u8; total_len];
        blob[0..36].copy_from_slice(&hdr_0_36);
        blob[36..40].copy_from_slice(&hcrc.to_le_bytes());
        blob[40..64].copy_from_slice(&pid_24);
        blob[64..96].copy_from_slice(&self.pre_sha256);
        blob[96..128].copy_from_slice(&self.post_sha256);
        blob[payload_off..payload_off + raw_len].copy_from_slice(&self.payload_raw);

        let p_crc = crc32_ieee(&blob[payload_off..footer_off]);
        let p_sha = sha256_bytes(&blob[0..footer_off]);
        blob[footer_off..footer_off + 8].copy_from_slice(ARKFTR_MAGIC);
        blob[footer_off + 8..footer_off + 40].copy_from_slice(&p_sha);
        blob[footer_off + 40..footer_off + 44].copy_from_slice(&p_crc.to_le_bytes());
        Ok(blob)
    }

    pub fn from_aligned_bytes(blob: &[u8]) -> Result<Self, ArkqlError> {
        if blob.len() < 192 || (blob.len() % 64) != 0 {
            return Err(ArkqlError::IntegrityMismatch(format!(
                "ARKPCH01 invalid/unaligned length {}",
                blob.len()
            )));
        }
        if &blob[0..8] != ARKPCH_MAGIC || read_u16_le(blob, 8) != 1 {
            return Err(ArkqlError::IntegrityMismatch(
                "Invalid ARKPCH01 magic/version".to_string(),
            ));
        }
        let op_kind = read_u16_le(blob, 10);
        let n_layers_ctx = read_u16_le(blob, 12);
        let n_heads_ctx = read_u16_le(blob, 14);
        let num_records = read_u32_le(blob, 16);
        let rank_or_steps = read_u16_le(blob, 20);
        let flags = read_u16_le(blob, 22);
        let payload_off = read_u32_le(blob, 24) as usize;
        let raw_len = read_u32_le(blob, 28) as usize;
        let footer_off = read_u32_le(blob, 32) as usize;
        let hcrc_stored = read_u32_le(blob, 36);

        let mut crc_in = [0u8; 60];
        crc_in[0..36].copy_from_slice(&blob[0..36]);
        crc_in[36..60].copy_from_slice(&blob[40..64]);
        if crc32_ieee(&crc_in) != hcrc_stored {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 header CRC32 tamper detected".to_string(),
            ));
        }
        if flags != 0
            || payload_off != 128
            || (footer_off % 64) != 0
            || footer_off + 64 != blob.len()
            || payload_off + raw_len > footer_off
            || footer_off - (payload_off + raw_len) >= 64
        {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 malformed offsets/flags".to_string(),
            ));
        }
        if blob[payload_off + raw_len..footer_off].iter().any(|&b| b != 0) {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 non-zero payload padding tamper detected".to_string(),
            ));
        }
        let footer = &blob[footer_off..footer_off + 64];
        if &footer[0..8] != ARKFTR_MAGIC || footer[44..64].iter().any(|&b| b != 0) {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 invalid ARKFTR01 footer".to_string(),
            ));
        }
        let p_crc_stored = read_u32_le(footer, 40);
        if crc32_ieee(&blob[payload_off..footer_off]) != p_crc_stored {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 payload CRC32 tamper detected".to_string(),
            ));
        }
        let calc_sha = sha256_bytes(&blob[0..footer_off]);
        if &calc_sha[..] != &footer[8..40] {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 SHA-256 footer tamper detected".to_string(),
            ));
        }

        let pid_24 = &blob[40..64];
        let nul_pos = pid_24.iter().position(|&b| b == 0).unwrap_or(24);
        if pid_24[nul_pos..].iter().any(|&b| b != 0) {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 non-zero bytes after NUL in patch_id".to_string(),
            ));
        }
        let pid_str = std::str::from_utf8(&pid_24[..nul_pos])
            .map_err(|_| ArkqlError::IntegrityMismatch("ARKPCH01 non-UTF8 patch_id".to_string()))?;
        validate_patch_id(pid_str)?;

        if op_kind != PATCH_OP_APPLY_RANK_R
            && op_kind != PATCH_OP_EXCISE_SUBSPACE
            && op_kind != PATCH_OP_UNREAD_TAPE
        {
            return Err(ArkqlError::IntegrityMismatch(format!(
                "ARKPCH01 unknown op_kind {}",
                op_kind
            )));
        }
        let mut pre_sha = [0u8; 32];
        let mut post_sha = [0u8; 32];
        pre_sha.copy_from_slice(&blob[64..96]);
        post_sha.copy_from_slice(&blob[96..128]);

        Ok(Self {
            patch_id: pid_str.to_string(),
            op_kind,
            n_layers_ctx,
            n_heads_ctx,
            num_records,
            rank_or_steps,
            pre_sha256: pre_sha,
            post_sha256: post_sha,
            payload_raw: blob[payload_off..payload_off + raw_len].to_vec(),
        })
    }
}

// ============================================================================
// 6. Declarative `ARKQL` Lexer & Recursive-Descent AST Parser
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum TokKind {
    Ident(String),
    Number(String),
    StrLit(String),
    Op(String),
    Punct(char),
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokKind,
    pos: usize,
}

fn tokenize_arkql(script: &str) -> Result<Vec<Token>, ArkqlError> {
    if script.is_empty() {
        return Err(ArkqlError::Syntax("Empty ARKQL query".to_string()));
    }
    if script.len() > MAX_QUERY_BYTES {
        return Err(ArkqlError::SecurityViolation(format!(
            "ARKQL query exceeds {} B limit",
            MAX_QUERY_BYTES
        )));
    }
    if script.as_bytes().contains(&0) {
        return Err(ArkqlError::SecurityViolation(
            "NUL byte injection forbidden in ARKQL".to_string(),
        ));
    }

    let bytes = script.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < n && bytes[i + 1] == b'-' {
            return Err(ArkqlError::SecurityViolation(format!(
                "SQL comment injection '--' rejected at byte {}",
                i
            )));
        }
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            return Err(ArkqlError::SecurityViolation(format!(
                "Block comment injection '/*' rejected at byte {}",
                i
            )));
        }
        if b == b'*' && i + 1 < n && bytes[i + 1] == b'/' {
            return Err(ArkqlError::SecurityViolation(format!(
                "Block comment injection '*/' rejected at byte {}",
                i
            )));
        }
        if b < 0x20 {
            return Err(ArkqlError::SecurityViolation(format!(
                "Control byte 0x{:02X} rejected at {}",
                b, i
            )));
        }

        if b == b'\'' {
            let start = i;
            i += 1;
            let mut s_buf = String::new();
            let mut closed = false;
            while i < n {
                if bytes[i] == b'\'' {
                    if i + 1 < n && bytes[i + 1] == b'\'' {
                        s_buf.push('\'');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                if bytes[i] < 0x20 {
                    return Err(ArkqlError::SecurityViolation(format!(
                        "Control byte inside string literal at {}",
                        i
                    )));
                }
                let ch = script[i..].chars().next().unwrap();
                s_buf.push(ch);
                i += ch.len_utf8();
            }
            if !closed {
                return Err(ArkqlError::SecurityViolation(format!(
                    "Unclosed string literal starting at {}",
                    start
                )));
            }
            out.push(Token {
                kind: TokKind::StrLit(s_buf),
                pos: start,
            });
            continue;
        }

        if b.is_ascii_digit() || ((b == b'+' || b == b'-') && i + 1 < n && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            if b == b'+' || b == b'-' {
                i += 1;
            }
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < n && bytes[i] == b'.' && bytes[i + 1] != b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.push(Token {
                kind: TokKind::Number(script[start..i].to_string()),
                pos: start,
            });
            continue;
        }

        if b == b'.' && i + 1 < n && bytes[i + 1] == b'.' {
            out.push(Token {
                kind: TokKind::Op("..".to_string()),
                pos: i,
            });
            i += 2;
            continue;
        }

        if i + 1 < n {
            let two = &script[i..i + 2];
            if two == ">=" || two == "<=" || two == "!=" || two == "<>" {
                let norm = if two == "<>" { "!=" } else { two };
                out.push(Token {
                    kind: TokKind::Op(norm.to_string()),
                    pos: i,
                });
                i += 2;
                continue;
            }
        }

        if b == b'>' || b == b'<' || b == b'=' || b == b'*' {
            out.push(Token {
                kind: TokKind::Op((b as char).to_string()),
                pos: i,
            });
            i += 1;
            continue;
        }

        if matches!(b, b'(' | b')' | b'[' | b']' | b',' | b';' | b':') {
            out.push(Token {
                kind: TokKind::Punct(b as char),
                pos: i,
            });
            i += 1;
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &script[start..i];
            let up = ident.to_ascii_uppercase();
            if FORBIDDEN_KEYWORDS.contains(&up.as_str()) {
                return Err(ArkqlError::SecurityViolation(format!(
                    "Forbidden SQL/DDL/OS keyword {:?} at byte {}",
                    ident, start
                )));
            }
            out.push(Token {
                kind: TokKind::Ident(ident.to_string()),
                pos: start,
            });
            continue;
        }

        return Err(ArkqlError::SecurityViolation(format!(
            "Illegal byte 0x{:02X} in ARKQL query at {}",
            b, i
        )));
    }

    out.push(Token {
        kind: TokKind::Eof,
        pos: n,
    });
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompOp {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
}

#[derive(Debug, Clone)]
pub enum PredicateNode {
    Compare {
        field: HeadMetricField,
        op: CompOp,
        rhs_raw: i64,
    },
    Between {
        field: HeadMetricField,
        lo_raw: i64,
        hi_raw: i64,
    },
    And(Box<PredicateNode>, Box<PredicateNode>),
    Or(Box<PredicateNode>, Box<PredicateNode>),
    Not(Box<PredicateNode>),
}

#[derive(Debug, Clone)]
pub enum ArkqlStmt {
    InspectHeads {
        where_pred: Option<PredicateNode>,
        order_by: Option<HeadMetricField>,
        order_desc: bool,
        limit: usize,
    },
    InspectSession,
    SetRef {
        clear: bool,
    },
    PinAttend {
        entities: Vec<String>,
        strength_q18: i64,
        layer_range: (usize, usize),
    },
    ClearAttend,
    ApplyPatch {
        patch_id: String,
        layers: Option<Vec<usize>>,
        heads: Option<Vec<usize>>,
        rank: usize,
        u_q18: Vec<[i32; 64]>,
        v_q18: Vec<[i32; 64]>,
    },
    ApplyPatchBlob {
        filename: String,
    },
    ExportPatch {
        patch_id: String,
        filename: String,
    },
    ExciseSubspace {
        patch_id: String,
        layers: Option<Vec<usize>>,
        heads: Option<Vec<usize>>,
        rank: usize,
        basis_q18: Vec<[i32; 64]>,
    },
    UnreadTape {
        steps: usize,
        patch_id: String,
    },
    RevertPatch {
        patch_id: String,
    },
    Savepoint {
        name: String,
    },
    RollbackTo {
        name: String,
    },
    ReleaseSavepoint {
        name: String,
    },
}

struct Parser {
    toks: Vec<Token>,
    idx: usize,
}

impl Parser {
    fn new(toks: Vec<Token>) -> Self {
        Self { toks, idx: 0 }
    }
    fn peek(&self) -> &Token {
        &self.toks[self.idx]
    }
    fn next_tok(&mut self) -> Token {
        let t = self.toks[self.idx].clone();
        if t.kind != TokKind::Eof {
            self.idx += 1;
        }
        t
    }
    fn match_kw(&mut self, kw: &str) -> bool {
        if let TokKind::Ident(s) = &self.peek().kind {
            if s.eq_ignore_ascii_case(kw) {
                self.idx += 1;
                return true;
            }
        }
        false
    }
    fn expect_kw(&mut self, kw: &str) -> Result<(), ArkqlError> {
        let t = self.next_tok();
        if let TokKind::Ident(s) = &t.kind {
            if s.eq_ignore_ascii_case(kw) {
                return Ok(());
            }
        }
        Err(ArkqlError::Syntax(format!(
            "Expected keyword {}, got {:?} at {}",
            kw, t.kind, t.pos
        )))
    }
    fn expect_punct(&mut self, p: char) -> Result<(), ArkqlError> {
        let t = self.next_tok();
        if t.kind == TokKind::Punct(p) {
            Ok(())
        } else {
            Err(ArkqlError::Syntax(format!(
                "Expected '{}', got {:?} at {}",
                p, t.kind, t.pos
            )))
        }
    }
    fn expect_string(&mut self) -> Result<String, ArkqlError> {
        let t = self.next_tok();
        if let TokKind::StrLit(s) = t.kind {
            Ok(s)
        } else {
            Err(ArkqlError::Syntax(format!(
                "Expected string literal at {}",
                t.pos
            )))
        }
    }
    fn expect_i64(&mut self) -> Result<i64, ArkqlError> {
        let t = self.next_tok();
        if let TokKind::Number(s) = t.kind {
            if s.contains('.') {
                return Err(ArkqlError::Syntax(format!(
                    "Expected integer, got decimal {:?} at {}",
                    s, t.pos
                )));
            }
            s.parse::<i64>()
                .map_err(|_| ArkqlError::Syntax(format!("Invalid integer {:?} at {}", s, t.pos)))
        } else {
            Err(ArkqlError::Syntax(format!("Expected integer at {}", t.pos)))
        }
    }
    fn expect_number_str(&mut self) -> Result<String, ArkqlError> {
        let t = self.next_tok();
        if let TokKind::Number(s) = t.kind {
            Ok(s)
        } else {
            Err(ArkqlError::Syntax(format!(
                "Expected numeric literal at {}",
                t.pos
            )))
        }
    }

    fn parse_script(&mut self) -> Result<Vec<ArkqlStmt>, ArkqlError> {
        let mut stmts = Vec::new();
        while self.peek().kind != TokKind::Eof {
            if self.peek().kind == TokKind::Punct(';') {
                self.next_tok();
                continue;
            }
            stmts.push(self.parse_stmt()?);
            if self.peek().kind == TokKind::Punct(';') {
                self.next_tok();
            } else if self.peek().kind != TokKind::Eof {
                return Err(ArkqlError::Syntax(format!(
                    "Expected ';' between statements at {}",
                    self.peek().pos
                )));
            }
        }
        if stmts.is_empty() {
            return Err(ArkqlError::Syntax("No executable ARKQL statements".to_string()));
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<ArkqlStmt, ArkqlError> {
        let kw = match &self.peek().kind {
            TokKind::Ident(s) => s.to_ascii_uppercase(),
            _ => {
                return Err(ArkqlError::Syntax(format!(
                    "Expected statement keyword at {}",
                    self.peek().pos
                )))
            }
        };
        match kw.as_str() {
            "INSPECT" => self.parse_inspect(),
            "SET" => {
                self.expect_kw("SET")?;
                self.expect_kw("REF")?;
                self.expect_kw("CURRENT")?;
                Ok(ArkqlStmt::SetRef { clear: false })
            }
            "RESET" => {
                self.expect_kw("RESET")?;
                self.expect_kw("REF")?;
                Ok(ArkqlStmt::SetRef { clear: true })
            }
            "PIN" => self.parse_pin_attend(),
            "CLEAR" => {
                self.expect_kw("CLEAR")?;
                self.expect_kw("ATTEND")?;
                Ok(ArkqlStmt::ClearAttend)
            }
            "APPLY" => self.parse_apply_patch(),
            "EXPORT" => {
                self.expect_kw("EXPORT")?;
                self.expect_kw("PATCH")?;
                let pid = validate_patch_id(&self.expect_string()?)?;
                self.expect_kw("TO")?;
                let filename = validate_safe_patch_filename(&self.expect_string()?)?;
                Ok(ArkqlStmt::ExportPatch {
                    patch_id: pid,
                    filename,
                })
            }
            "EXCISE" => self.parse_excise_subspace(),
            "UNREAD" => self.parse_unread(),
            "REVERT" => {
                self.expect_kw("REVERT")?;
                self.expect_kw("PATCH")?;
                let pid = validate_patch_id(&self.expect_string()?)?;
                Ok(ArkqlStmt::RevertPatch { patch_id: pid })
            }
            "SAVEPOINT" => {
                self.expect_kw("SAVEPOINT")?;
                let t = self.next_tok();
                if let TokKind::Ident(s) = t.kind {
                    Ok(ArkqlStmt::Savepoint {
                        name: validate_savepoint_name(&s)?,
                    })
                } else {
                    Err(ArkqlError::Syntax("Expected identifier after SAVEPOINT".to_string()))
                }
            }
            "ROLLBACK" => {
                self.expect_kw("ROLLBACK")?;
                self.expect_kw("TO")?;
                self.match_kw("SAVEPOINT");
                let t = self.next_tok();
                if let TokKind::Ident(s) = t.kind {
                    Ok(ArkqlStmt::RollbackTo {
                        name: validate_savepoint_name(&s)?,
                    })
                } else {
                    Err(ArkqlError::Syntax("Expected identifier after ROLLBACK TO".to_string()))
                }
            }
            "RELEASE" => {
                self.expect_kw("RELEASE")?;
                self.match_kw("SAVEPOINT");
                let t = self.next_tok();
                if let TokKind::Ident(s) = t.kind {
                    Ok(ArkqlStmt::ReleaseSavepoint {
                        name: validate_savepoint_name(&s)?,
                    })
                } else {
                    Err(ArkqlError::Syntax("Expected identifier after RELEASE".to_string()))
                }
            }
            other => Err(ArkqlError::SecurityViolation(format!(
                "Unsupported or forbidden ARKQL command {:?}",
                other
            ))),
        }
    }

    fn parse_inspect(&mut self) -> Result<ArkqlStmt, ArkqlError> {
        self.expect_kw("INSPECT")?;
        if self.match_kw("SESSION") {
            return Ok(ArkqlStmt::InspectSession);
        }
        self.expect_kw("HEADS")?;
        let where_pred = if self.match_kw("WHERE") {
            Some(self.parse_or_expr(0)?)
        } else {
            None
        };
        let mut order_by = None;
        let mut order_desc = true;
        if self.match_kw("ORDER") {
            self.expect_kw("BY")?;
            let ft = self.next_tok();
            let fname = match ft.kind {
                TokKind::Ident(s) => s,
                _ => return Err(ArkqlError::Syntax("Expected metric after ORDER BY".to_string())),
            };
            order_by = Some(
                HeadMetricField::parse_alias(&fname)
                    .ok_or_else(|| ArkqlError::Syntax(format!("Unknown ORDER BY metric {:?}", fname)))?,
            );
            if self.match_kw("ASC") {
                order_desc = false;
            } else if self.match_kw("DESC") {
                order_desc = true;
            }
        }
        let mut limit = MAX_INSPECT_LIMIT;
        if self.match_kw("LIMIT") {
            let lv = self.expect_i64()?;
            if lv <= 0 || (lv as usize) > MAX_INSPECT_LIMIT {
                return Err(ArkqlError::SecurityViolation(format!(
                    "LIMIT {} out of allowed bounds [1..{}]",
                    lv, MAX_INSPECT_LIMIT
                )));
            }
            limit = lv as usize;
        }
        Ok(ArkqlStmt::InspectHeads {
            where_pred,
            order_by,
            order_desc,
            limit,
        })
    }

    fn parse_or_expr(&mut self, depth: usize) -> Result<PredicateNode, ArkqlError> {
        if depth > MAX_AST_DEPTH {
            return Err(ArkqlError::SecurityViolation(format!(
                "WHERE AST exceeds MAX_AST_DEPTH={}",
                MAX_AST_DEPTH
            )));
        }
        let mut node = self.parse_and_expr(depth + 1)?;
        while self.match_kw("OR") {
            let rhs = self.parse_and_expr(depth + 1)?;
            node = PredicateNode::Or(Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_and_expr(&mut self, depth: usize) -> Result<PredicateNode, ArkqlError> {
        if depth > MAX_AST_DEPTH {
            return Err(ArkqlError::SecurityViolation(format!(
                "WHERE AST exceeds MAX_AST_DEPTH={}",
                MAX_AST_DEPTH
            )));
        }
        let mut node = self.parse_not_expr(depth + 1)?;
        while self.match_kw("AND") {
            let rhs = self.parse_not_expr(depth + 1)?;
            node = PredicateNode::And(Box::new(node), Box::new(rhs));
        }
        Ok(node)
    }

    fn parse_not_expr(&mut self, depth: usize) -> Result<PredicateNode, ArkqlError> {
        if depth > MAX_AST_DEPTH {
            return Err(ArkqlError::SecurityViolation(format!(
                "WHERE AST exceeds MAX_AST_DEPTH={}",
                MAX_AST_DEPTH
            )));
        }
        if self.match_kw("NOT") {
            return Ok(PredicateNode::Not(Box::new(self.parse_not_expr(depth + 1)?)));
        }
        if self.peek().kind == TokKind::Punct('(') {
            self.next_tok();
            let inner = self.parse_or_expr(depth + 1)?;
            self.expect_punct(')')?;
            return Ok(inner);
        }
        self.parse_atom_pred()
    }

    fn parse_field_rhs(&mut self, f: HeadMetricField) -> Result<i64, ArkqlError> {
        if f.is_integer_index() {
            self.expect_i64()
        } else {
            let ns = self.expect_number_str()?;
            parse_decimal_to_q18(&ns)
        }
    }

    fn parse_atom_pred(&mut self) -> Result<PredicateNode, ArkqlError> {
        let ft = self.next_tok();
        let fname = match ft.kind {
            TokKind::Ident(s) => s,
            _ => return Err(ArkqlError::Syntax(format!("Expected field name at {}", ft.pos))),
        };
        let field = HeadMetricField::parse_alias(&fname)
            .ok_or_else(|| ArkqlError::Syntax(format!("Unknown head field {:?}", fname)))?;
        if self.match_kw("BETWEEN") {
            let lo = self.parse_field_rhs(field)?;
            self.expect_kw("AND")?;
            let hi = self.parse_field_rhs(field)?;
            return Ok(PredicateNode::Between {
                field,
                lo_raw: lo,
                hi_raw: hi,
            });
        }
        let ot = self.next_tok();
        let op = match &ot.kind {
            TokKind::Op(s) => match s.as_str() {
                ">" => CompOp::Gt,
                ">=" => CompOp::Ge,
                "<" => CompOp::Lt,
                "<=" => CompOp::Le,
                "=" => CompOp::Eq,
                "!=" => CompOp::Ne,
                _ => return Err(ArkqlError::Syntax(format!("Invalid comparator {:?} at {}", s, ot.pos))),
            },
            _ => return Err(ArkqlError::Syntax(format!("Expected comparator at {}", ot.pos))),
        };
        let rhs_raw = self.parse_field_rhs(field)?;
        Ok(PredicateNode::Compare { field, op, rhs_raw })
    }

    fn parse_index_selector(&mut self) -> Result<Option<Vec<usize>>, ArkqlError> {
        if self.peek().kind == TokKind::Op("*".to_string()) {
            self.next_tok();
            return Ok(None);
        }
        if self.peek().kind == TokKind::Punct('(') {
            self.next_tok();
            let mut vals = Vec::new();
            loop {
                let v = self.expect_i64()?;
                if !(0..=255).contains(&v) {
                    return Err(ArkqlError::SecurityViolation(format!("Index {} out of range", v)));
                }
                let vu = v as usize;
                if !vals.contains(&vu) {
                    vals.push(vu);
                }
                if self.peek().kind == TokKind::Punct(',') {
                    self.next_tok();
                    continue;
                }
                break;
            }
            self.expect_punct(')')?;
            return Ok(Some(vals));
        }
        let a = self.expect_i64()?;
        if !(0..=255).contains(&a) {
            return Err(ArkqlError::SecurityViolation(format!("Index {} out of range", a)));
        }
        if self.peek().kind == TokKind::Op("..".to_string()) {
            self.next_tok();
            let b = self.expect_i64()?;
            if b < a || b > 255 {
                return Err(ArkqlError::SecurityViolation(format!("Invalid range {}..{}", a, b)));
            }
            let mut v = Vec::with_capacity((b - a + 1) as usize);
            for x in a..=b {
                v.push(x as usize);
            }
            return Ok(Some(v));
        }
        Ok(Some(vec![a as usize]))
    }

    fn parse_pin_attend(&mut self) -> Result<ArkqlStmt, ArkqlError> {
        self.expect_kw("PIN")?;
        self.expect_kw("ATTEND")?;
        let mut ents = Vec::new();
        if self.peek().kind == TokKind::Punct('(') {
            self.next_tok();
            loop {
                let e = validate_entity_pin_string(&self.expect_string()?)?;
                if !ents.contains(&e) {
                    ents.push(e);
                }
                if self.peek().kind == TokKind::Punct(',') {
                    self.next_tok();
                    continue;
                }
                break;
            }
            self.expect_punct(')')?;
        } else {
            ents.push(validate_entity_pin_string(&self.expect_string()?)?);
        }
        if ents.len() > 8 {
            return Err(ArkqlError::SecurityViolation(
                "PIN ATTEND max 8 simultaneous entities".to_string(),
            ));
        }
        let mut strength_q18 = parse_decimal_to_q18("0.65")?;
        if self.match_kw("STRENGTH") {
            let ns = self.expect_number_str()?;
            strength_q18 = parse_decimal_to_q18(&ns)?;
            if !(0..=Q18_ONE).contains(&strength_q18) {
                return Err(ArkqlError::SecurityViolation(
                    "PIN ATTEND STRENGTH must be in [0.0..1.0]".to_string(),
                ));
            }
        }
        let mut layer_range = (11usize, 25usize);
        if self.match_kw("LAYER") {
            let a = self.expect_i64()?;
            let b = if self.peek().kind == TokKind::Op("..".to_string()) {
                self.next_tok();
                self.expect_i64()?
            } else {
                a
            };
            if a < 0 || b < a || b > 255 {
                return Err(ArkqlError::SecurityViolation(format!(
                    "Invalid PIN ATTEND LAYER {}..{}",
                    a, b
                )));
            }
            layer_range = (a as usize, b as usize);
        }
        Ok(ArkqlStmt::PinAttend {
            entities: ents,
            strength_q18,
            layer_range,
        })
    }

    fn parse_i32_array(&mut self, rank: usize) -> Result<Vec<[i32; 64]>, ArkqlError> {
        let expected_len = rank * 64;
        self.expect_punct('[')?;
        let mut vals = Vec::with_capacity(expected_len);
        if self.peek().kind != TokKind::Punct(']') {
            loop {
                let v = self.expect_i64()?;
                if !(I32_SYM_MIN..=I32_SYM_MAX).contains(&v) {
                    return Err(ArkqlError::SecurityViolation(format!(
                        "Q14.18 integer {} exceeds symmetric i32 range",
                        v
                    )));
                }
                vals.push(v as i32);
                if self.peek().kind == TokKind::Punct(',') {
                    self.next_tok();
                    continue;
                }
                break;
            }
        }
        self.expect_punct(']')?;
        if vals.len() != expected_len {
            return Err(ArkqlError::Syntax(format!(
                "Expected {} Q14.18 ints in [...], got {}",
                expected_len,
                vals.len()
            )));
        }
        let mut out = Vec::with_capacity(rank);
        for m in 0..rank {
            let mut row = [0i32; 64];
            row.copy_from_slice(&vals[m * 64..(m + 1) * 64]);
            out.push(row);
        }
        Ok(out)
    }

    fn parse_sparse_vectors(&mut self, rank: usize) -> Result<Vec<[i32; 64]>, ArkqlError> {
        self.expect_punct('(')?;
        let mut mat = vec![[0i32; 64]; rank];
        let max_idx = rank.max(1) * 64;
        if self.peek().kind != TokKind::Punct(')') {
            loop {
                let flat_idx = self.expect_i64()?;
                if flat_idx < 0 || (flat_idx as usize) >= max_idx {
                    return Err(ArkqlError::SecurityViolation(format!(
                        "Sparse index {} out of range",
                        flat_idx
                    )));
                }
                self.expect_punct(':')?;
                let ns = self.expect_number_str()?;
                let val_q18 = clamp_i32_sym(parse_decimal_to_q18(&ns)?);
                if rank > 0 {
                    let fu = flat_idx as usize;
                    mat[fu / 64][fu % 64] = val_q18;
                }
                if self.peek().kind == TokKind::Punct(',') {
                    self.next_tok();
                    continue;
                }
                break;
            }
        }
        self.expect_punct(')')?;
        Ok(mat)
    }

    fn parse_apply_patch(&mut self) -> Result<ArkqlStmt, ArkqlError> {
        self.expect_kw("APPLY")?;
        self.expect_kw("PATCH")?;
        if self.match_kw("BLOB") || self.match_kw("FILE") {
            let filename = validate_safe_patch_filename(&self.expect_string()?)?;
            return Ok(ArkqlStmt::ApplyPatchBlob { filename });
        }
        let patch_id = validate_patch_id(&self.expect_string()?)?;
        self.expect_kw("LAYER")?;
        let layers = self.parse_index_selector()?;
        self.expect_kw("HEAD")?;
        let heads = self.parse_index_selector()?;
        self.expect_kw("RANK")?;
        let rk = self.expect_i64()?;
        if rk < 0 || (rk as usize) > MAX_PATCH_RANK {
            return Err(ArkqlError::SecurityViolation(format!(
                "PATCH RANK {} out of bounds [0..{}]",
                rk, MAX_PATCH_RANK
            )));
        }
        let rank = rk as usize;
        self.expect_kw("DELTA")?;
        let (u_q18, v_q18) = if self.match_kw("ZERO") {
            (vec![[0i32; 64]; rank], vec![[0i32; 64]; rank])
        } else if self.match_kw("SPARSE") {
            self.expect_kw("U")?;
            let u = self.parse_sparse_vectors(rank)?;
            self.expect_kw("V")?;
            let v = self.parse_sparse_vectors(rank)?;
            (u, v)
        } else {
            self.expect_kw("U_Q18")?;
            let u = self.parse_i32_array(rank)?;
            self.expect_kw("V_Q18")?;
            let v = self.parse_i32_array(rank)?;
            (u, v)
        };
        Ok(ArkqlStmt::ApplyPatch {
            patch_id,
            layers,
            heads,
            rank,
            u_q18,
            v_q18,
        })
    }

    fn parse_excise_subspace(&mut self) -> Result<ArkqlStmt, ArkqlError> {
        self.expect_kw("EXCISE")?;
        self.expect_kw("SUBSPACE")?;
        let patch_id = validate_patch_id(&self.expect_string()?)?;
        self.expect_kw("LAYER")?;
        let layers = self.parse_index_selector()?;
        let heads = if self.match_kw("HEAD") {
            self.parse_index_selector()?
        } else {
            None
        };
        let rank = if self.match_kw("RANK") {
            let rk = self.expect_i64()?;
            if rk < 1 || (rk as usize) > MAX_PATCH_RANK {
                return Err(ArkqlError::SecurityViolation(format!(
                    "EXCISE RANK {} out of bounds [1..{}]",
                    rk, MAX_PATCH_RANK
                )));
            }
            rk as usize
        } else {
            1usize
        };
        self.expect_kw("BASIS")?;
        let basis_q18 = if self.match_kw("SPARSE") {
            self.expect_kw("B")?;
            self.parse_sparse_vectors(rank)?
        } else {
            self.expect_kw("B_Q18")?;
            self.parse_i32_array(rank)?
        };
        Ok(ArkqlStmt::ExciseSubspace {
            patch_id,
            layers,
            heads,
            rank,
            basis_q18,
        })
    }

    fn parse_unread(&mut self) -> Result<ArkqlStmt, ArkqlError> {
        self.expect_kw("UNREAD")?;
        let st = self.expect_i64()?;
        if st <= 0 || (st as usize) > MAX_UNREAD_STEPS {
            return Err(ArkqlError::SecurityViolation(format!(
                "UNREAD steps {} out of bounds [1..{}]",
                st, MAX_UNREAD_STEPS
            )));
        }
        self.expect_kw("FROM")?;
        self.expect_kw("TAPE")?;
        let patch_id = if self.match_kw("AS") {
            validate_patch_id(&self.expect_string()?)?
        } else {
            String::new()
        };
        Ok(ArkqlStmt::UnreadTape {
            steps: st as usize,
            patch_id,
        })
    }
}

pub fn parse_arkql_script(script: &str) -> Result<Vec<ArkqlStmt>, ArkqlError> {
    let toks = tokenize_arkql(script)?;
    Parser::new(toks).parse_script()
}

pub fn eval_head_predicate(pred: &Option<PredicateNode>, row: &HeadTomographyRow) -> bool {
    match pred {
        None => true,
        Some(PredicateNode::Compare { field, op, rhs_raw }) => {
            let lhs = row.metric_raw(*field);
            let rhs = *rhs_raw;
            match op {
                CompOp::Gt => lhs > rhs,
                CompOp::Ge => lhs >= rhs,
                CompOp::Lt => lhs < rhs,
                CompOp::Le => lhs <= rhs,
                CompOp::Eq => lhs == rhs,
                CompOp::Ne => lhs != rhs,
            }
        }
        Some(PredicateNode::Between {
            field,
            lo_raw,
            hi_raw,
        }) => {
            let lhs = row.metric_raw(*field);
            lhs >= *lo_raw && lhs <= *hi_raw
        }
        Some(PredicateNode::And(a, b)) => {
            eval_head_predicate(&Some((**a).clone()), row)
                && eval_head_predicate(&Some((**b).clone()), row)
        }
        Some(PredicateNode::Or(a, b)) => {
            eval_head_predicate(&Some((**a).clone()), row)
                || eval_head_predicate(&Some((**b).clone()), row)
        }
        Some(PredicateNode::Not(inner)) => !eval_head_predicate(&Some((**inner).clone()), row),
    }
}

#[inline]
fn eval_pred_ref(pred: &PredicateNode, row: &HeadTomographyRow) -> bool {
    match pred {
        PredicateNode::Compare { field, op, rhs_raw } => {
            let lhs = row.metric_raw(*field);
            match op {
                CompOp::Gt => lhs > *rhs_raw,
                CompOp::Ge => lhs >= *rhs_raw,
                CompOp::Lt => lhs < *rhs_raw,
                CompOp::Le => lhs <= *rhs_raw,
                CompOp::Eq => lhs == *rhs_raw,
                CompOp::Ne => lhs != *rhs_raw,
            }
        }
        PredicateNode::Between {
            field,
            lo_raw,
            hi_raw,
        } => {
            let lhs = row.metric_raw(*field);
            lhs >= *lo_raw && lhs <= *hi_raw
        }
        PredicateNode::And(a, b) => eval_pred_ref(a, row) && eval_pred_ref(b, row),
        PredicateNode::Or(a, b) => eval_pred_ref(a, row) || eval_pred_ref(b, row),
        PredicateNode::Not(inner) => !eval_pred_ref(inner, row),
    }
}

fn extract_pushed_down_candidates(
    where_pred: &Option<PredicateNode>,
    n_layers: usize,
    n_heads: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut l_mask = vec![true; n_layers];
    let mut h_mask = vec![true; n_heads];

    fn visit_conj(nd: &PredicateNode, lm: &mut [bool], hm: &mut [bool]) {
        match nd {
            PredicateNode::And(a, b) => {
                visit_conj(a, lm, hm);
                visit_conj(b, lm, hm);
            }
            PredicateNode::Between {
                field,
                lo_raw,
                hi_raw,
            } => {
                if *field == HeadMetricField::Layer {
                    for (x, keep) in lm.iter_mut().enumerate() {
                        let xi = x as i64;
                        if xi < *lo_raw || xi > *hi_raw {
                            *keep = false;
                        }
                    }
                } else if *field == HeadMetricField::Head {
                    for (x, keep) in hm.iter_mut().enumerate() {
                        let xi = x as i64;
                        if xi < *lo_raw || xi > *hi_raw {
                            *keep = false;
                        }
                    }
                }
            }
            PredicateNode::Compare { field, op, rhs_raw } => {
                let target = if *field == HeadMetricField::Layer {
                    Some(lm)
                } else if *field == HeadMetricField::Head {
                    Some(hm)
                } else {
                    None
                };
                if let Some(arr) = target {
                    for (x, keep) in arr.iter_mut().enumerate() {
                        let xi = x as i64;
                        let ok = match op {
                            CompOp::Eq => xi == *rhs_raw,
                            CompOp::Ne => xi != *rhs_raw,
                            CompOp::Gt => xi > *rhs_raw,
                            CompOp::Ge => xi >= *rhs_raw,
                            CompOp::Lt => xi < *rhs_raw,
                            CompOp::Le => xi <= *rhs_raw,
                        };
                        if !ok {
                            *keep = false;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(p) = where_pred {
        visit_conj(p, &mut l_mask, &mut h_mask);
    }
    let cand_l: Vec<usize> = l_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if k { Some(i) } else { None })
        .collect();
    let cand_h: Vec<usize> = h_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if k { Some(i) } else { None })
        .collect();
    (cand_l, cand_h)
}

// ============================================================================
// 7. `ArkqlLiveEngine` (`100.000000%` Bit-Exact Parity with Python Engine)
// ============================================================================

pub struct ArkqlLiveEngine {
    pub n_layers: usize,
    pub n_heads: usize,
    pub wkv_q18: Vec<i32>,
    pub ref_q18: Option<Vec<i32>>,
    pub tape: Vec<TapeFrameQ16>,
    pub sandbox_dir: Option<PathBuf>,
    pub active_patches: Vec<ArkPatchContainer>,
    pub patch_registry: HashMap<String, Vec<u8>>,
    pub savepoints: Vec<(String, usize)>,
    pub unread_auto_seq: usize,
    pub pinned_entities: Vec<String>,
    pub pin_strength_q18: i64,
    pub pin_layer_range: (usize, usize),
}

impl ArkqlLiveEngine {
    pub fn new(
        n_layers: usize,
        n_heads: usize,
        wkv_q18: Vec<i32>,
        ref_q18: Option<Vec<i32>>,
        tape: Vec<TapeFrameQ16>,
        sandbox_dir: Option<PathBuf>,
    ) -> Result<Self, ArkqlError> {
        if wkv_q18.len() != n_layers * n_heads * 4096 {
            return Err(ArkqlError::Execution(
                "wkv_q18 buffer size mismatch".to_string(),
            ));
        }
        if let Some(ref r) = ref_q18 {
            if r.len() != wkv_q18.len() {
                return Err(ArkqlError::Execution(
                    "ref_q18 buffer size mismatch".to_string(),
                ));
            }
        }
        let max_l = if n_layers > 0 { (n_layers - 1).min(25) } else { 0 };
        Ok(Self {
            n_layers,
            n_heads,
            wkv_q18,
            ref_q18,
            tape,
            sandbox_dir,
            active_patches: Vec::new(),
            patch_registry: HashMap::new(),
            savepoints: Vec::new(),
            unread_auto_seq: 0,
            pinned_entities: Vec::new(),
            pin_strength_q18: 0,
            pin_layer_range: (11.min(max_l), max_l),
        })
    }

    pub fn state_sha256_bytes(&self) -> [u8; 32] {
        sha256_i32_slice_le(&self.wkv_q18)
    }

    pub fn state_sha256_hex(&self) -> String {
        bytes_to_hex(&self.state_sha256_bytes())
    }

    fn resolve_indices(
        &self,
        sel: &Option<Vec<usize>>,
        bound: usize,
        kind: &str,
    ) -> Result<Vec<usize>, ArkqlError> {
        match sel {
            None => Ok((0..bound).collect()),
            Some(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &idx in v {
                    if idx >= bound {
                        return Err(ArkqlError::SecurityViolation(format!(
                            "{} index {} out of bounds [0..{}]",
                            kind,
                            idx,
                            bound.saturating_sub(1)
                        )));
                    }
                    if !out.contains(&idx) {
                        out.push(idx);
                    }
                }
                Ok(out)
            }
        }
    }

    fn resolve_sandbox_path(&self, safe_fn: &str) -> Result<PathBuf, ArkqlError> {
        let clean = validate_safe_patch_filename(safe_fn)?;
        let sb = self.sandbox_dir.as_ref().ok_or_else(|| {
            ArkqlError::SecurityViolation("No sandbox_dir configured for patch file I/O".to_string())
        })?;
        fs::create_dir_all(sb).map_err(|e| ArkqlError::Io(e.to_string()))?;
        Ok(sb.join(clean))
    }

    pub fn inspect_heads_rows(&self, stmt: &ArkqlStmt) -> Result<(usize, Vec<HeadTomographyRow>), ArkqlError> {
        let (where_pred, order_by, order_desc, limit) = match stmt {
            ArkqlStmt::InspectHeads {
                where_pred,
                order_by,
                order_desc,
                limit,
            } => (where_pred, *order_by, *order_desc, *limit),
            _ => return Err(ArkqlError::Execution("Not an INSPECT HEADS statement".to_string())),
        };

        let (cand_layers, cand_heads) =
            extract_pushed_down_candidates(where_pred, self.n_layers, self.n_heads);
        let n_threads = thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(2)
            .min(8);

        let mut matched: Vec<HeadTomographyRow> = if cand_layers.len() >= 8 && n_threads >= 2 {
            let chunk_sz = (cand_layers.len() + n_threads - 1) / n_threads;
            let wkv_ref = &self.wkv_q18;
            let opt_ref = self.ref_q18.as_deref();
            let nh = self.n_heads;
            let ch_ref = &cand_heads;
            let wp_ref = where_pred;

            thread::scope(|s| {
                let mut handles = Vec::new();
                for l_chunk in cand_layers.chunks(chunk_sz) {
                    handles.push(s.spawn(move || {
                        let mut local = Vec::new();
                        for &l_i in l_chunk {
                            for &h_i in ch_ref {
                                let off = (l_i * nh + h_i) * 4096;
                                let rt = opt_ref.map(|r| &r[off..off + 4096]);
                                let row = compute_head_tomography_row_q18(
                                    l_i,
                                    h_i,
                                    &wkv_ref[off..off + 4096],
                                    rt,
                                );
                                let pass = match wp_ref {
                                    None => true,
                                    Some(p) => eval_pred_ref(p, &row),
                                };
                                if pass {
                                    local.push(row);
                                }
                            }
                        }
                        local
                    }));
                }
                let mut merged = Vec::new();
                for h in handles {
                    if let Ok(mut part) = h.join() {
                        merged.append(&mut part);
                    }
                }
                merged
            })
        } else {
            let mut local = Vec::new();
            let nh = self.n_heads;
            let opt_ref = self.ref_q18.as_deref();
            for &l_i in &cand_layers {
                for &h_i in &cand_heads {
                    let off = (l_i * nh + h_i) * 4096;
                    let rt = opt_ref.map(|r| &r[off..off + 4096]);
                    let row = compute_head_tomography_row_q18(
                        l_i,
                        h_i,
                        &self.wkv_q18[off..off + 4096],
                        rt,
                    );
                    let pass = match where_pred {
                        None => true,
                        Some(p) => eval_pred_ref(p, &row),
                    };
                    if pass {
                        local.push(row);
                    }
                }
            }
            local
        };

        if let Some(ob) = order_by {
            if order_desc {
                matched.sort_by(|a, b| {
                    b.metric_raw(ob)
                        .cmp(&a.metric_raw(ob))
                        .then_with(|| a.layer.cmp(&b.layer))
                        .then_with(|| a.head.cmp(&b.head))
                });
            } else {
                matched.sort_by(|a, b| {
                    a.metric_raw(ob)
                        .cmp(&b.metric_raw(ob))
                        .then_with(|| a.layer.cmp(&b.layer))
                        .then_with(|| a.head.cmp(&b.head))
                });
            }
        } else {
            matched.sort_by(|a, b| a.layer.cmp(&b.layer).then_with(|| a.head.cmp(&b.head)));
        }

        let total_matched = matched.len();
        matched.truncate(limit);
        Ok((total_matched, matched))
    }

    pub fn execute_script_json(&mut self, script: &str) -> Result<String, ArkqlError> {
        let t0 = Instant::now();
        let init_sha = self.state_sha256_hex();
        let stmts = parse_arkql_script(script)?;
        let mut stmt_jsons = Vec::with_capacity(stmts.len());

        for st in &stmts {
            let ts0 = Instant::now();
            let body_json = self.exec_one_json(st)?;
            let el_us = arkql_fmt_scaled(ts0.elapsed().as_nanos(), 1_000, 2);
            let post_sha = self.state_sha256_hex();
            stmt_jsons.push(format!(
                "{{{body},\"elapsed_us\":{el},\"post_sha256\":\"{sha}\"}}",
                body = body_json,
                el = el_us,
                sha = post_sha
            ));
        }

        let pins_json: Vec<String> = self
            .pinned_entities
            .iter()
            .map(|e| format!("\"{}\"", json_escape(e)))
            .collect();
        let tot_us = arkql_fmt_scaled(t0.elapsed().as_nanos(), 1_000, 2);

        Ok(format!(
            "{{\"status\":\"OK\",\"initial_sha256\":\"{}\",\"final_sha256\":\"{}\",\"statements_executed\":{},\"active_patch_depth\":{},\"tape_depth\":{},\"pinned_entities\":[{}],\"total_elapsed_us\":{},\"statement_results\":[{}]}}",
            init_sha,
            self.state_sha256_hex(),
            stmt_jsons.len(),
            self.active_patches.len(),
            self.tape.len(),
            pins_json.join(","),
            tot_us,
            stmt_jsons.join(","),
        ))
    }

    fn exec_one_json(&mut self, st: &ArkqlStmt) -> Result<String, ArkqlError> {
        match st {
            ArkqlStmt::InspectHeads { .. } => {
                let (matched_total, rows) = self.inspect_heads_rows(st)?;
                let rows_j: Vec<String> = rows.iter().map(|r| r.to_json()).collect();
                Ok(format!(
                    "\"op\":\"INSPECT_HEADS\",\"matched_total\":{},\"returned_count\":{},\"rows\":[{}]",
                    matched_total,
                    rows.len(),
                    rows_j.join(",")
                ))
            }
            ArkqlStmt::InspectSession => {
                let ap: Vec<String> = self
                    .active_patches
                    .iter()
                    .map(|p| format!("\"{}\"", json_escape(&p.patch_id)))
                    .collect();
                let sp: Vec<String> = self
                    .savepoints
                    .iter()
                    .map(|(nm, _)| format!("\"{}\"", json_escape(nm)))
                    .collect();
                let pe: Vec<String> = self
                    .pinned_entities
                    .iter()
                    .map(|e| format!("\"{}\"", json_escape(e)))
                    .collect();
                Ok(format!(
                    "\"op\":\"INSPECT_SESSION\",\"n_layers\":{},\"n_heads\":{},\"has_ref\":{},\"tape_depth\":{},\"active_patches\":[{}],\"savepoints\":[{}],\"pinned_entities\":[{}],\"pin_strength_q18\":{},\"pin_layer_range\":[{},{}]",
                    self.n_layers,
                    self.n_heads,
                    self.ref_q18.is_some(),
                    self.tape.len(),
                    ap.join(","),
                    sp.join(","),
                    pe.join(","),
                    self.pin_strength_q18,
                    self.pin_layer_range.0,
                    self.pin_layer_range.1,
                ))
            }
            ArkqlStmt::SetRef { clear } => {
                if *clear {
                    self.ref_q18 = None;
                    Ok("\"op\":\"RESET_REF\",\"has_ref\":false".to_string())
                } else {
                    let rc = self.wkv_q18.clone();
                    let rsha = bytes_to_hex(&sha256_i32_slice_le(&rc));
                    self.ref_q18 = Some(rc);
                    Ok(format!(
                        "\"op\":\"SET_REF_CURRENT\",\"has_ref\":true,\"ref_sha256\":\"{}\"",
                        rsha
                    ))
                }
            }
            ArkqlStmt::PinAttend {
                entities,
                strength_q18,
                layer_range,
            } => {
                if layer_range.1 >= self.n_layers {
                    return Err(ArkqlError::SecurityViolation(format!(
                        "PIN ATTEND layer {} >= n_layers {}",
                        layer_range.1, self.n_layers
                    )));
                }
                self.pinned_entities = entities.clone();
                self.pin_strength_q18 = *strength_q18;
                self.pin_layer_range = *layer_range;
                let pe: Vec<String> = self
                    .pinned_entities
                    .iter()
                    .map(|e| format!("\"{}\"", json_escape(e)))
                    .collect();
                Ok(format!(
                    "\"op\":\"PIN_ATTEND\",\"pinned_entities\":[{}],\"strength_q18\":{},\"layer_range\":[{},{}]",
                    pe.join(","),
                    self.pin_strength_q18,
                    layer_range.0,
                    layer_range.1
                ))
            }
            ArkqlStmt::ClearAttend => {
                self.pinned_entities.clear();
                self.pin_strength_q18 = 0;
                Ok("\"op\":\"CLEAR_ATTEND\",\"pinned_entities\":[]".to_string())
            }
            ArkqlStmt::ApplyPatch {
                patch_id,
                layers,
                heads,
                rank,
                u_q18,
                v_q18,
            } => self.exec_apply_patch(patch_id, layers, heads, *rank, u_q18, v_q18),
            ArkqlStmt::ApplyPatchBlob { filename } => {
                let p = self.resolve_sandbox_path(filename)?;
                let raw = fs::read(&p).map_err(|e| ArkqlError::Io(e.to_string()))?;
                let cont = ArkPatchContainer::from_aligned_bytes(&raw)?;
                self.apply_container(cont)
            }
            ArkqlStmt::ExportPatch { patch_id, filename } => {
                let blob = self
                    .patch_registry
                    .get(patch_id)
                    .ok_or_else(|| ArkqlError::Execution(format!("Unknown patch_id {:?}", patch_id)))?
                    .clone();
                let out_p = self.resolve_sandbox_path(filename)?;
                fs::write(&out_p, &blob).map_err(|e| ArkqlError::Io(e.to_string()))?;
                Ok(format!(
                    "\"op\":\"EXPORT_PATCH\",\"patch_id\":\"{}\",\"filename\":\"{}\",\"bytes\":{}",
                    json_escape(patch_id),
                    json_escape(filename),
                    blob.len()
                ))
            }
            ArkqlStmt::ExciseSubspace {
                patch_id,
                layers,
                heads,
                rank,
                basis_q18,
            } => self.exec_excise_subspace(patch_id, layers, heads, *rank, basis_q18),
            ArkqlStmt::UnreadTape { steps, patch_id } => self.exec_unread_tape(*steps, patch_id),
            ArkqlStmt::RevertPatch { patch_id } => self.exec_revert_patch(patch_id),
            ArkqlStmt::Savepoint { name } => {
                self.savepoints.retain(|(nm, _)| nm != name);
                let depth = self.active_patches.len();
                self.savepoints.push((name.clone(), depth));
                Ok(format!(
                    "\"op\":\"SAVEPOINT\",\"name\":\"{}\",\"patch_depth\":{}",
                    json_escape(name),
                    depth
                ))
            }
            ArkqlStmt::RollbackTo { name } => {
                let pos = self
                    .savepoints
                    .iter()
                    .rposition(|(nm, _)| nm == name)
                    .ok_or_else(|| {
                        ArkqlError::Execution(format!("Unknown SAVEPOINT {:?}", name))
                    })?;
                let target_depth = self.savepoints[pos].1;
                self.savepoints.truncate(pos + 1);
                let mut reverted_ids = Vec::new();
                while self.active_patches.len() > target_depth {
                    let top_pid = self.active_patches.last().unwrap().patch_id.clone();
                    self.exec_revert_patch(&top_pid)?;
                    reverted_ids.push(format!("\"{}\"", json_escape(&top_pid)));
                }
                Ok(format!(
                    "\"op\":\"ROLLBACK_TO\",\"name\":\"{}\",\"reverted_patches\":[{}]",
                    json_escape(name),
                    reverted_ids.join(",")
                ))
            }
            ArkqlStmt::ReleaseSavepoint { name } => {
                let pos = self
                    .savepoints
                    .iter()
                    .rposition(|(nm, _)| nm == name)
                    .ok_or_else(|| {
                        ArkqlError::Execution(format!("Unknown SAVEPOINT {:?}", name))
                    })?;
                self.savepoints.truncate(pos);
                Ok(format!(
                    "\"op\":\"RELEASE_SAVEPOINT\",\"name\":\"{}\"",
                    json_escape(name)
                ))
            }
        }
    }

    fn exec_apply_patch(
        &mut self,
        patch_id: &str,
        layers_sel: &Option<Vec<usize>>,
        heads_sel: &Option<Vec<usize>>,
        rank: usize,
        u_q18: &[[i32; 64]],
        v_q18: &[[i32; 64]],
    ) -> Result<String, ArkqlError> {
        if self.active_patches.iter().any(|p| p.patch_id == patch_id) {
            return Err(ArkqlError::Execution(format!(
                "Patch {:?} already active",
                patch_id
            )));
        }
        let layers = self.resolve_indices(layers_sel, self.n_layers, "LAYER")?;
        let heads = self.resolve_indices(heads_sel, self.n_heads, "HEAD")?;
        let pre_sha = self.state_sha256_bytes();

        let mut delta_mat = [0i64; 4096];
        for m in 0..rank {
            for i in 0..64 {
                let ui = u_q18[m][i] as i64;
                for j in 0..64 {
                    let vj = v_q18[m][j] as i64;
                    delta_mat[i * 64 + j] += ((ui * vj) + (1i64 << 17)) >> 18;
                }
            }
        }

        let mut u_bytes = Vec::with_capacity(rank * 256);
        let mut v_bytes = Vec::with_capacity(rank * 256);
        for m in 0..rank {
            for i in 0..64 {
                u_bytes.extend_from_slice(&u_q18[m][i].to_le_bytes());
                v_bytes.extend_from_slice(&v_q18[m][i].to_le_bytes());
            }
        }

        let mut payload = Vec::new();
        let mut num_tiles: u32 = 0;
        let nh = self.n_heads;

        for &l_i in &layers {
            for &h_i in &heads {
                num_tiles += 1;
                let off = (l_i * nh + h_i) * 4096;
                let tile = &mut self.wkv_q18[off..off + 4096];
                let mut sat_entries: Vec<[u8; 8]> = Vec::new();
                for k in 0..4096 {
                    let old_v = tile[k];
                    let raw_new = (old_v as i64) + delta_mat[k];
                    if raw_new > I32_SYM_MAX || raw_new < I32_SYM_MIN {
                        let mut rec = [0u8; 8];
                        rec[0..2].copy_from_slice(&(k as u16).to_le_bytes());
                        rec[4..8].copy_from_slice(&old_v.to_le_bytes());
                        sat_entries.push(rec);
                    }
                    tile[k] = clamp_i32_sym(raw_new);
                }

                payload.extend_from_slice(&(l_i as u16).to_le_bytes());
                payload.extend_from_slice(&(h_i as u16).to_le_bytes());
                payload.extend_from_slice(&(rank as u16).to_le_bytes());
                payload.extend_from_slice(&(sat_entries.len() as u16).to_le_bytes());
                if rank > 0 {
                    payload.extend_from_slice(&u_bytes);
                    payload.extend_from_slice(&v_bytes);
                }
                for rec in &sat_entries {
                    payload.extend_from_slice(rec);
                }
            }
        }

        let post_sha = self.state_sha256_bytes();
        let cont = ArkPatchContainer {
            patch_id: patch_id.to_string(),
            op_kind: PATCH_OP_APPLY_RANK_R,
            n_layers_ctx: self.n_layers as u16,
            n_heads_ctx: self.n_heads as u16,
            num_records: num_tiles,
            rank_or_steps: rank as u16,
            pre_sha256: pre_sha,
            post_sha256: post_sha,
            payload_raw: payload,
        };
        let aligned_blob = cont.to_aligned_bytes()?;
        let blen = aligned_blob.len();
        self.patch_registry
            .insert(patch_id.to_string(), aligned_blob);
        self.active_patches.push(cont);

        Ok(format!(
            "\"op\":\"APPLY_PATCH\",\"patch_id\":\"{}\",\"tiles_patched\":{},\"rank\":{},\"arkpatch_aligned_bytes\":{},\"pre_sha256\":\"{}\",\"post_sha256\":\"{}\"",
            json_escape(patch_id),
            num_tiles,
            rank,
            blen,
            bytes_to_hex(&pre_sha),
            bytes_to_hex(&post_sha)
        ))
    }

    fn apply_container(&mut self, cont: ArkPatchContainer) -> Result<String, ArkqlError> {
        if (cont.n_layers_ctx as usize) != self.n_layers
            || (cont.n_heads_ctx as usize) != self.n_heads
        {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 context shape mismatch".to_string(),
            ));
        }
        if self.state_sha256_bytes() != cont.pre_sha256 {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 pre_sha256 does not match current .arkdb state".to_string(),
            ));
        }
        if self
            .active_patches
            .iter()
            .any(|p| p.patch_id == cont.patch_id)
        {
            return Err(ArkqlError::Execution(format!(
                "Patch {:?} already active",
                cont.patch_id
            )));
        }

        let pr = &cont.payload_raw;
        let mut off = 0usize;
        let nh = self.n_heads;

        if cont.op_kind == PATCH_OP_APPLY_RANK_R {
            for _ in 0..cont.num_records {
                if off + 8 > pr.len() {
                    return Err(ArkqlError::IntegrityMismatch(
                        "ARKPCH01 truncated tile header".to_string(),
                    ));
                }
                let l_i = read_u16_le(pr, off) as usize;
                let h_i = read_u16_le(pr, off + 2) as usize;
                let rk = read_u16_le(pr, off + 4) as usize;
                let n_sat = read_u16_le(pr, off + 6) as usize;
                off += 8;
                if l_i >= self.n_layers || h_i >= self.n_heads || rk > MAX_PATCH_RANK {
                    return Err(ArkqlError::IntegrityMismatch(
                        "ARKPCH01 tile index or rank out of bounds".to_string(),
                    ));
                }
                if off + rk * 512 + n_sat * 8 > pr.len() {
                    return Err(ArkqlError::IntegrityMismatch(
                        "ARKPCH01 truncated tile payload".to_string(),
                    ));
                }
                let mut delta_mat = [0i64; 4096];
                if rk > 0 {
                    let u_off = off;
                    let v_off = off + rk * 256;
                    off += rk * 512;
                    for m in 0..rk {
                        for i in 0..64 {
                            let ui = read_i32_le(pr, u_off + (m * 64 + i) * 4) as i64;
                            for j in 0..64 {
                                let vj = read_i32_le(pr, v_off + (m * 64 + j) * 4) as i64;
                                delta_mat[i * 64 + j] += ((ui * vj) + (1i64 << 17)) >> 18;
                            }
                        }
                    }
                }
                off += n_sat * 8;
                let t_off = (l_i * nh + h_i) * 4096;
                for k in 0..4096 {
                    self.wkv_q18[t_off + k] =
                        clamp_i32_sym((self.wkv_q18[t_off + k] as i64) + delta_mat[k]);
                }
            }
        } else if cont.op_kind == PATCH_OP_EXCISE_SUBSPACE {
            if off + 4 > pr.len() {
                return Err(ArkqlError::IntegrityMismatch(
                    "ARKPCH01 truncated excise header".to_string(),
                ));
            }
            let rk = read_u16_le(pr, off) as usize;
            off += 4;
            if rk == 0 || rk > MAX_PATCH_RANK || off + rk * 256 > pr.len() {
                return Err(ArkqlError::IntegrityMismatch(
                    "ARKPCH01 invalid excise basis rank or length".to_string(),
                ));
            }
            let b_off = off;
            off += rk * 256;
            for _ in 0..cont.num_records {
                if off + 8 > pr.len() {
                    return Err(ArkqlError::IntegrityMismatch(
                        "ARKPCH01 truncated excise tile header".to_string(),
                    ));
                }
                let l_i = read_u16_le(pr, off) as usize;
                let h_i = read_u16_le(pr, off + 2) as usize;
                let n_sat = read_u16_le(pr, off + 4) as usize;
                off += 8;
                if l_i >= self.n_layers || h_i >= self.n_heads || off + rk * 256 + n_sat * 8 > pr.len() {
                    return Err(ArkqlError::IntegrityMismatch(
                        "ARKPCH01 excise tile out of bounds".to_string(),
                    ));
                }
                let c_off = off;
                off += rk * 256 + n_sat * 8;
                let t_off = (l_i * nh + h_i) * 4096;
                for m in 0..rk {
                    for i in 0..64 {
                        let cmi = read_i32_le(pr, c_off + (m * 64 + i) * 4) as i64;
                        for j in 0..64 {
                            let bmj = read_i32_le(pr, b_off + (m * 64 + j) * 4) as i64;
                            let pm = ((cmi * bmj) + (1i64 << 17)) >> 18;
                            let idx = t_off + i * 64 + j;
                            self.wkv_q18[idx] = clamp_i32_sym((self.wkv_q18[idx] as i64) - pm);
                        }
                    }
                }
            }
        } else {
            return Err(ArkqlError::Execution(
                "APPLY PATCH BLOB supports APPLY_RANK_R and EXCISE_SUBSPACE".to_string(),
            ));
        }

        if self.state_sha256_bytes() != cont.post_sha256 {
            return Err(ArkqlError::IntegrityMismatch(
                "ARKPCH01 post_sha256 mismatch after blob apply".to_string(),
            ));
        }
        let blob = cont.to_aligned_bytes()?;
        let blen = blob.len();
        let pid = cont.patch_id.clone();
        let pre_hex = bytes_to_hex(&cont.pre_sha256);
        let post_hex = bytes_to_hex(&cont.post_sha256);
        self.patch_registry.insert(pid.clone(), blob);
        self.active_patches.push(cont);

        Ok(format!(
            "\"op\":\"APPLY_PATCH_BLOB\",\"patch_id\":\"{}\",\"arkpatch_aligned_bytes\":{},\"pre_sha256\":\"{}\",\"post_sha256\":\"{}\"",
            json_escape(&pid),
            blen,
            pre_hex,
            post_hex
        ))
    }

    fn exec_excise_subspace(
        &mut self,
        patch_id: &str,
        layers_sel: &Option<Vec<usize>>,
        heads_sel: &Option<Vec<usize>>,
        rank: usize,
        basis_in: &[[i32; 64]],
    ) -> Result<String, ArkqlError> {
        if self.active_patches.iter().any(|p| p.patch_id == patch_id) {
            return Err(ArkqlError::Execution(format!(
                "Patch {:?} already active",
                patch_id
            )));
        }
        let layers = self.resolve_indices(layers_sel, self.n_layers, "LAYER")?;
        let heads = self.resolve_indices(heads_sel, self.n_heads, "HEAD")?;
        let pre_sha = self.state_sha256_bytes();

        let b_ortho = mgs_orthonormalize_q18(basis_in);
        let mut payload = Vec::new();
        payload.extend_from_slice(&(rank as u16).to_le_bytes());
        payload.extend_from_slice(&0u16.to_le_bytes());
        for m in 0..rank {
            for j in 0..64 {
                payload.extend_from_slice(&b_ortho[m][j].to_le_bytes());
            }
        }

        let mut num_tiles: u32 = 0;
        let nh = self.n_heads;

        for &l_i in &layers {
            for &h_i in &heads {
                num_tiles += 1;
                let t_off = (l_i * nh + h_i) * 4096;
                let tile = &mut self.wkv_q18[t_off..t_off + 4096];
                let mut c_bytes = Vec::with_capacity(rank * 256);
                let mut sat_entries: Vec<[u8; 8]> = Vec::new();

                for m in 0..rank {
                    let bm = &b_ortho[m];
                    for i in 0..64 {
                        let r_off = i * 64;
                        let mut dot_i: i128 = 0;
                        for j in 0..64 {
                            dot_i += (tile[r_off + j] as i128) * (bm[j] as i128);
                        }
                        let cmi = clamp_i32_sym_i128((dot_i + (1i128 << 17)) >> 18);
                        c_bytes.extend_from_slice(&cmi.to_le_bytes());
                        for j in 0..64 {
                            let pm = (((cmi as i64) * (bm[j] as i64)) + (1i64 << 17)) >> 18;
                            let old_v = tile[r_off + j];
                            let raw_nxt = (old_v as i64) - pm;
                            if raw_nxt > I32_SYM_MAX || raw_nxt < I32_SYM_MIN {
                                let mut rec = [0u8; 8];
                                rec[0..2].copy_from_slice(&((r_off + j) as u16).to_le_bytes());
                                rec[2..4].copy_from_slice(&(m as u16).to_le_bytes());
                                rec[4..8].copy_from_slice(&old_v.to_le_bytes());
                                sat_entries.push(rec);
                            }
                            tile[r_off + j] = clamp_i32_sym(raw_nxt);
                        }
                    }
                }

                payload.extend_from_slice(&(l_i as u16).to_le_bytes());
                payload.extend_from_slice(&(h_i as u16).to_le_bytes());
                payload.extend_from_slice(&(sat_entries.len() as u16).to_le_bytes());
                payload.extend_from_slice(&0u16.to_le_bytes());
                payload.extend_from_slice(&c_bytes);
                for rec in &sat_entries {
                    payload.extend_from_slice(rec);
                }
            }
        }

        let post_sha = self.state_sha256_bytes();
        let cont = ArkPatchContainer {
            patch_id: patch_id.to_string(),
            op_kind: PATCH_OP_EXCISE_SUBSPACE,
            n_layers_ctx: self.n_layers as u16,
            n_heads_ctx: self.n_heads as u16,
            num_records: num_tiles,
            rank_or_steps: rank as u16,
            pre_sha256: pre_sha,
            post_sha256: post_sha,
            payload_raw: payload,
        };
        let aligned_blob = cont.to_aligned_bytes()?;
        let blen = aligned_blob.len();
        self.patch_registry
            .insert(patch_id.to_string(), aligned_blob);
        self.active_patches.push(cont);

        Ok(format!(
            "\"op\":\"EXCISE_SUBSPACE\",\"patch_id\":\"{}\",\"tiles_excised\":{},\"rank\":{},\"arkpatch_aligned_bytes\":{},\"pre_sha256\":\"{}\",\"post_sha256\":\"{}\"",
            json_escape(patch_id),
            num_tiles,
            rank,
            blen,
            bytes_to_hex(&pre_sha),
            bytes_to_hex(&post_sha)
        ))
    }

    fn exec_unread_tape(&mut self, steps: usize, patch_id_opt: &str) -> Result<String, ArkqlError> {
        if self.tape.len() < steps {
            return Err(ArkqlError::Execution(format!(
                "UNREAD {} FROM TAPE underflow: tape has {} frames",
                steps,
                self.tape.len()
            )));
        }
        let pid = if patch_id_opt.is_empty() {
            self.unread_auto_seq += 1;
            format!("unread_auto_{:04}", self.unread_auto_seq)
        } else {
            patch_id_opt.to_string()
        };
        if self.active_patches.iter().any(|p| p.patch_id == pid) {
            return Err(ArkqlError::Execution(format!("Patch {:?} already active", pid)));
        }

        let pre_sha = self.state_sha256_bytes();
        let mut payload = Vec::new();

        for _ in 0..steps {
            let frame = self.tape.pop().unwrap();
            let s_before = self.wkv_q18.clone();
            let s_after = sherman_morrison_unread_frame_q18(&s_before, &frame);
            self.wkv_q18 = s_after.clone();

            let s_replayed = forward_wkv7_frame_q18(&s_after, &frame);
            let mut small_u8 = vec![0u8; s_before.len()];
            let mut big_recs: Vec<[u8; 8]> = Vec::new();
            for k in 0..s_before.len() {
                let d = (s_before[k] as i64) - (s_replayed[k] as i64);
                if (-127..=127).contains(&d) {
                    small_u8[k] = (d as i8) as u8;
                } else {
                    let mut r = [0u8; 8];
                    r[0..4].copy_from_slice(&(k as u32).to_le_bytes());
                    r[4..8].copy_from_slice(&s_before[k].to_le_bytes());
                    big_recs.push(r);
                }
            }

            let fr_bytes = frame.to_bytes();
            payload.extend_from_slice(&(fr_bytes.len() as u32).to_le_bytes());
            payload.extend_from_slice(&(big_recs.len() as u32).to_le_bytes());
            payload.extend_from_slice(&fr_bytes);
            payload.extend_from_slice(&small_u8);
            for r in &big_recs {
                payload.extend_from_slice(r);
            }
        }

        let post_sha = self.state_sha256_bytes();
        let cont = ArkPatchContainer {
            patch_id: pid.clone(),
            op_kind: PATCH_OP_UNREAD_TAPE,
            n_layers_ctx: self.n_layers as u16,
            n_heads_ctx: self.n_heads as u16,
            num_records: steps as u32,
            rank_or_steps: steps as u16,
            pre_sha256: pre_sha,
            post_sha256: post_sha,
            payload_raw: payload,
        };
        let aligned_blob = cont.to_aligned_bytes()?;
        let blen = aligned_blob.len();
        self.patch_registry.insert(pid.clone(), aligned_blob);
        self.active_patches.push(cont);

        Ok(format!(
            "\"op\":\"UNREAD_TAPE\",\"patch_id\":\"{}\",\"unread_steps\":{},\"remaining_tape_depth\":{},\"arkpatch_aligned_bytes\":{},\"pre_sha256\":\"{}\",\"post_sha256\":\"{}\"",
            json_escape(&pid),
            steps,
            self.tape.len(),
            blen,
            bytes_to_hex(&pre_sha),
            bytes_to_hex(&post_sha)
        ))
    }

    fn exec_revert_patch(&mut self, patch_id: &str) -> Result<String, ArkqlError> {
        validate_patch_id(patch_id)?;
        let top = self
            .active_patches
            .last()
            .ok_or_else(|| ArkqlError::Execution("Active patch stack is empty".to_string()))?
            .clone();
        if top.patch_id != patch_id {
            return Err(ArkqlError::IntegrityMismatch(format!(
                "Causal LIFO violation: requested REVERT PATCH {:?}, top active is {:?}",
                patch_id, top.patch_id
            )));
        }
        let cur_sha = self.state_sha256_bytes();
        if cur_sha != top.post_sha256 {
            return Err(ArkqlError::IntegrityMismatch(format!(
                "State tamper before REVERT PATCH {:?}: current {} != post_sha256 {}",
                patch_id,
                bytes_to_hex(&cur_sha),
                bytes_to_hex(&top.post_sha256)
            )));
        }

        let pr = &top.payload_raw;
        let mut off = 0usize;
        let nh = self.n_heads;

        if top.op_kind == PATCH_OP_APPLY_RANK_R {
            for _ in 0..top.num_records {
                let l_i = read_u16_le(pr, off) as usize;
                let h_i = read_u16_le(pr, off + 2) as usize;
                let rk = read_u16_le(pr, off + 4) as usize;
                let n_sat = read_u16_le(pr, off + 6) as usize;
                off += 8;
                let mut delta_mat = [0i64; 4096];
                if rk > 0 {
                    let u_off = off;
                    let v_off = off + rk * 256;
                    off += rk * 512;
                    for m in 0..rk {
                        for i in 0..64 {
                            let ui = read_i32_le(pr, u_off + (m * 64 + i) * 4) as i64;
                            for j in 0..64 {
                                let vj = read_i32_le(pr, v_off + (m * 64 + j) * 4) as i64;
                                delta_mat[i * 64 + j] += ((ui * vj) + (1i64 << 17)) >> 18;
                            }
                        }
                    }
                }
                let t_off = (l_i * nh + h_i) * 4096;
                for k in 0..4096 {
                    self.wkv_q18[t_off + k] =
                        ((self.wkv_q18[t_off + k] as i64) - delta_mat[k]) as i32;
                }
                for _ in 0..n_sat {
                    let c_idx = read_u16_le(pr, off) as usize;
                    let pre_v = read_i32_le(pr, off + 4);
                    off += 8;
                    self.wkv_q18[t_off + c_idx] = pre_v;
                }
            }
        } else if top.op_kind == PATCH_OP_EXCISE_SUBSPACE {
            let rk = read_u16_le(pr, off) as usize;
            off += 4;
            let b_off = off;
            off += rk * 256;
            for _ in 0..top.num_records {
                let l_i = read_u16_le(pr, off) as usize;
                let h_i = read_u16_le(pr, off + 2) as usize;
                let n_sat = read_u16_le(pr, off + 4) as usize;
                off += 8;
                let c_off = off;
                off += rk * 256;
                let mut sat_by_step: Vec<Vec<(usize, i32)>> = vec![Vec::new(); rk];
                for _ in 0..n_sat {
                    let c_idx = read_u16_le(pr, off) as usize;
                    let step_m = read_u16_le(pr, off + 2) as usize;
                    let pre_v = read_i32_le(pr, off + 4);
                    off += 8;
                    if step_m < rk {
                        sat_by_step[step_m].push((c_idx, pre_v));
                    }
                }

                let t_off = (l_i * nh + h_i) * 4096;
                for m in (0..rk).rev() {
                    for i in 0..64 {
                        let cmi = read_i32_le(pr, c_off + (m * 64 + i) * 4) as i64;
                        for j in 0..64 {
                            let bmj = read_i32_le(pr, b_off + (m * 64 + j) * 4) as i64;
                            let pm = ((cmi * bmj) + (1i64 << 17)) >> 18;
                            let idx = t_off + i * 64 + j;
                            self.wkv_q18[idx] = ((self.wkv_q18[idx] as i64) + pm) as i32;
                        }
                    }
                    for &(c_idx, pre_v) in sat_by_step[m].iter().rev() {
                        self.wkv_q18[t_off + c_idx] = pre_v;
                    }
                }
            }
        } else if top.op_kind == PATCH_OP_UNREAD_TAPE {
            let n_total = self.n_layers * self.n_heads * 4096;
            let mut step_records: Vec<(TapeFrameQ16, Vec<u8>, Vec<(usize, i32)>)> =
                Vec::with_capacity(top.num_records as usize);
            for _ in 0..top.num_records {
                let fr_len = read_u32_le(pr, off) as usize;
                let n_big = read_u32_le(pr, off + 4) as usize;
                off += 8;
                let fr = TapeFrameQ16::from_bytes(
                    &pr[off..off + fr_len],
                    self.n_layers,
                    self.n_heads,
                )?;
                off += fr_len;
                let small_u8 = pr[off..off + n_total].to_vec();
                off += n_total;
                let mut big_list = Vec::with_capacity(n_big);
                for _ in 0..n_big {
                    let b_idx = read_u32_le(pr, off) as usize;
                    let pre_v = read_i32_le(pr, off + 4);
                    off += 8;
                    big_list.push((b_idx, pre_v));
                }
                step_records.push((fr, small_u8, big_list));
            }

            for (fr, small_u8, big_list) in step_records.into_iter().rev() {
                let mut replayed = forward_wkv7_frame_q18(&self.wkv_q18, &fr);
                for k in 0..n_total {
                    let delta = (small_u8[k] as i8) as i64;
                    replayed[k] = ((replayed[k] as i64) + delta) as i32;
                }
                for (b_idx, pre_v) in big_list {
                    replayed[b_idx] = pre_v;
                }
                self.wkv_q18 = replayed;
                self.tape.push(fr);
            }
        }

        let restored_sha = self.state_sha256_bytes();
        if restored_sha != top.pre_sha256 {
            return Err(ArkqlError::IntegrityMismatch(format!(
                "CRITICAL post-revert SHA-256 {} != pre_sha256 {}",
                bytes_to_hex(&restored_sha),
                bytes_to_hex(&top.pre_sha256)
            )));
        }
        self.active_patches.pop();
        let cur_len = self.active_patches.len();
        for (_, d) in &mut self.savepoints {
            if *d > cur_len {
                *d = cur_len;
            }
        }

        Ok(format!(
            "\"op\":\"REVERT_PATCH\",\"patch_id\":\"{}\",\"restored_sha256\":\"{}\",\"exact_pre_sha256_verified\":true",
            json_escape(patch_id),
            bytes_to_hex(&restored_sha)
        ))
    }
}

// ============================================================================
// 8. Standalone CLI & Submodule Entry Point (`arkql_native`)
// ============================================================================

pub fn run_internal_selftest() -> Result<String, ArkqlError> {
    // 1. Verify FIPS 180-4 SHA-256 & IEEE CRC-32 test vectors
    let abc_sha = bytes_to_hex(&sha256_bytes(b"abc"));
    if abc_sha != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
        return Err(ArkqlError::IntegrityMismatch(format!("SHA-256 selftest failed: {}", abc_sha)));
    }
    let crc_vec = crc32_ieee(b"123456789");
    if crc_vec != 0xCBF4_3926 {
        return Err(ArkqlError::IntegrityMismatch(format!("CRC-32 selftest failed: {:#x}", crc_vec)));
    }
    if isqrt_u128(0) != 0 || isqrt_u128(1) != 1 || isqrt_u128(262144 * 262144 + 524288) != 262144 {
        return Err(ArkqlError::IntegrityMismatch("isqrt_u128 selftest failed".to_string()));
    }

    // 2. Verify AST Security Validator rejects SQL comment & keyword injection
    if parse_arkql_script("INSPECT HEADS; DROP TABLE arkdb;").is_ok() {
        return Err(ArkqlError::SecurityViolation("Failed to block DROP keyword".to_string()));
    }
    if parse_arkql_script("INSPECT HEADS WHERE drift > 0.1 -- comment").is_ok() {
        return Err(ArkqlError::SecurityViolation("Failed to block -- comment".to_string()));
    }

    // 3. Verify APPLY + EXCISE + REVERT exact 0-bit SHA-256 roundtrip on [2, 4, 64, 64]
    let mut init_wkv = vec![0i32; 2 * 4 * 4096];
    for (idx, v) in init_wkv.iter_mut().enumerate() {
        *v = (((idx as i64 * 7919 + 104729) % 524288) - 262144) as i32;
    }
    let mut eng = ArkqlLiveEngine::new(2, 4, init_wkv, None, Vec::new(), None)?;
    let sha0 = eng.state_sha256_hex();
    let _ = eng.execute_script_json(
        "SET REF CURRENT;
         SAVEPOINT sp0;
         APPLY PATCH 'p1' LAYER 1 HEAD 2 RANK 1 DELTA SPARSE U (0: 0.75, 15: -0.5) V (48: 1.25, 63: -0.25);
         EXCISE SUBSPACE 'e1' LAYER 1 HEAD 2 RANK 1 BASIS SPARSE B (48: 1.0);
         INSPECT HEADS WHERE drift > 0.01 ORDER BY drift DESC LIMIT 4;
         ROLLBACK TO sp0;",
    )?;
    let sha1 = eng.state_sha256_hex();
    if sha0 != sha1 {
        return Err(ArkqlError::IntegrityMismatch(format!(
            "Selftest rollback SHA-256 mismatch: {} != {}",
            sha0, sha1
        )));
    }
    Ok(format!(
        "{{\"status\":\"SELFTEST_OK\",\"sha256_abc\":\"{}\",\"crc32_check\":\"0x{:08x}\",\"roundtrip_sha256\":\"{}\"}}",
        abc_sha, crc_vec, sha1
    ))
}

pub fn cli_entry(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("Usage: arkql_native <selftest | exec | exec-file | bench-inspect> [options]");
        return 2;
    }
    let subcmd = args[1].as_str();
    if subcmd == "selftest" {
        match run_internal_selftest() {
            Ok(js) => {
                println!("{}", js);
                return 0;
            }
            Err(e) => {
                println!("{{\"status\":\"ERROR\",\"error\":\"{}\"}}", json_escape(&e.to_string()));
                return 1;
            }
        }
    }

    let mut arkdb_in = String::new();
    let mut arkdb_out = String::new();
    let mut sandbox = String::new();
    let mut query = String::new();
    let mut script_file = String::new();
    let mut iters: usize = 200;

    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--arkdb" if i + 1 < args.len() => {
                arkdb_in = args[i + 1].clone();
                i += 2;
            }
            "--out-arkdb" if i + 1 < args.len() => {
                arkdb_out = args[i + 1].clone();
                i += 2;
            }
            "--sandbox" if i + 1 < args.len() => {
                sandbox = args[i + 1].clone();
                i += 2;
            }
            "--query" if i + 1 < args.len() => {
                query = args[i + 1].clone();
                i += 2;
            }
            "--script" if i + 1 < args.len() => {
                script_file = args[i + 1].clone();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse::<usize>().unwrap_or(200).max(1);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let run = || -> Result<String, ArkqlError> {
        if arkdb_in.is_empty() {
            return Err(ArkqlError::Syntax("Missing --arkdb <path>".to_string()));
        }
        let raw = fs::read(Path::new(&arkdb_in)).map_err(|e| ArkqlError::Io(e.to_string()))?;
        let (nl, nh, wkv, ref_opt, tape) = deserialize_arkqdb01(&raw)?;
        let sb_opt = if sandbox.is_empty() {
            None
        } else {
            Some(PathBuf::from(&sandbox))
        };
        let mut eng = ArkqlLiveEngine::new(nl, nh, wkv, ref_opt, tape, sb_opt)?;

        if subcmd == "bench-inspect" {
            let stmts = parse_arkql_script(&query)?;
            let st0 = stmts
                .first()
                .ok_or_else(|| ArkqlError::Syntax("Empty benchmark query".to_string()))?;
            for _ in 0..10 {
                let _ = eng.inspect_heads_rows(st0)?;
            }
            let mut times_ms = Vec::with_capacity(iters);
            let mut last_rows = Vec::new();
            let mut matched_tot = 0usize;
            for _ in 0..iters {
                let t0 = Instant::now();
                let (mt, rows) = eng.inspect_heads_rows(st0)?;
                times_ms.push(t0.elapsed().as_nanos() as u64);
                matched_tot = mt;
                last_rows = rows;
            }
            times_ms.sort_unstable();
            let min_ms = arkql_fmt_scaled(times_ms[0] as u128, 1_000_000, 4);
            let med_ms = arkql_fmt_scaled(times_ms[times_ms.len() / 2] as u128, 1_000_000, 4);
            let p95_ms = arkql_fmt_scaled(times_ms[((times_ms.len() - 1) * 95) / 100] as u128, 1_000_000, 4);
            let mean_ns_sum: u128 = times_ms.iter().map(|&v| v as u128).sum();
            let mean_ms = arkql_fmt_scaled(mean_ns_sum, (times_ms.len() as u128).max(1) * 1_000_000, 4);
            let rows_j: Vec<String> = last_rows.iter().map(|r| r.to_json()).collect();
            return Ok(format!(
                "{{\"status\":\"OK\",\"iters\":{},\"n_layers\":{},\"n_heads\":{},\"min_ms\":{},\"median_ms\":{},\"p95_ms\":{},\"mean_ms\":{},\"matched_total\":{},\"state_sha256\":\"{}\",\"rows\":[{}]}}",
                iters,
                nl,
                nh,
                min_ms,
                med_ms,
                p95_ms,
                mean_ms,
                matched_tot,
                eng.state_sha256_hex(),
                rows_j.join(",")
            ));
        }

        let sql_text = if subcmd == "exec-file" {
            fs::read_to_string(Path::new(&script_file)).map_err(|e| ArkqlError::Io(e.to_string()))?
        } else {
            query.clone()
        };
        let res_json = eng.execute_script_json(&sql_text)?;
        if !arkdb_out.is_empty() {
            let out_bytes = serialize_arkqdb01(
                eng.n_layers,
                eng.n_heads,
                &eng.wkv_q18,
                eng.ref_q18.as_deref(),
                &eng.tape,
            );
            fs::write(Path::new(&arkdb_out), out_bytes).map_err(|e| ArkqlError::Io(e.to_string()))?;
        }
        Ok(res_json)
    };

    match run() {
        Ok(js) => {
            println!("{}", js);
            0
        }
        Err(e) => {
            println!(
                "{{\"status\":\"ERROR\",\"error\":\"{}\"}}",
                json_escape(&e.to_string())
            );
            1
        }
    }
}

#[allow(dead_code)]
fn main() {
    let args: Vec<String> = env::args().collect();
    std::process::exit(cli_entry(&args));
}
