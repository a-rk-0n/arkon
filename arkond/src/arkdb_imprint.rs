//! Wave 11 — Stand 11.5: Zero-Dep `ARKHAL01` `64B`-Aligned `mmap` Arena (`80.0 MiB` Fixed Ceiling),
//! `.arkdb v3` 4D Causal Spacetime Light-Cone Gate, `.arkimprint` (`ARKIMP01`) Zero-Pickle Loader,
//! FIPS 180-4 `SHA-256`, and RFC-1950/1951 `zlib` Inflate.

use crate::rosa256::crc32_ieee;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const ARKHAL_MAGIC: &[u8; 8] = b"ARKHAL01";
pub const ARKHAL_VERSION: u16 = 1;
pub const ARKHAL_ALIGNMENT: usize = 64;
pub const ARKHAL_HEADER_BYTES: usize = 64;

pub const ARKHAL_KIND_ARKPLUG: u16 = 1;
pub const ARKHAL_KIND_ARKDB: u16 = 2;
pub const ARKHAL_KIND_ARKDB_V3: u16 = 3;

pub const ARKHAL_DTYPE_FLOAT16: u32 = 1;
pub const ARKHAL_DTYPE_BFLOAT16_U16: u32 = 2;
pub const ARKHAL_DTYPE_FLOAT32: u32 = 3;
pub const ARKHAL_DTYPE_INT32_Q18: u32 = 4;

pub const DEFAULT_ARENA_BUDGET_BYTES: usize = 80 * 1024 * 1024; // 80.0 MiB fixed ceiling

pub const ARKIMPRINT_MAGIC: &[u8; 8] = b"ARKIMP01";

#[inline]
pub const fn align64(offset: usize) -> usize {
    (offset + (ARKHAL_ALIGNMENT - 1)) & !(ARKHAL_ALIGNMENT - 1)
}

#[inline]
pub fn is_ptr_aligned64(addr: usize) -> bool {
    (addr % ARKHAL_ALIGNMENT) == 0
}

// ============================================================================
// 1. Pure Safe Rust FIPS 180-4 Streaming Cryptographic SHA-256
// ============================================================================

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
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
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

    pub fn finalize_hex(self) -> String {
        bytes_to_hex(&self.finalize())
    }
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize]);
        s.push(HEX[(b & 0x0F) as usize]);
    }
    String::from_utf8(s).unwrap_or_default()
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize_hex()
}

// ============================================================================
// 2. Pure Safe Rust RFC-1950 / RFC-1951 `zlib` Decompressor (for `.arkimprint`)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err("Unexpected EOF in DEFLATE stream".to_string());
            }
            self.bit_buf |= (self.data[self.pos] as u32) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        let val = if n == 0 { 0 } else { self.bit_buf & ((1u32 << n) - 1) };
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        self.bit_buf = 0;
        self.bit_cnt = 0;
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        self.align_byte();
        if self.pos + 2 > self.data.len() {
            return Err("Unexpected EOF reading stored block length".to_string());
        }
        let v = u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]]);
        self.pos += 2;
        Ok(v)
    }
}

struct HuffTable {
    count: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l as usize > 15 {
                return Err("Huffman code length > 15".to_string());
            }
            if l > 0 {
                count[l as usize] += 1;
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=15 {
            offsets[bits] = total;
            total += count[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let slot = offsets[l as usize];
                symbols[slot] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { count, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let cnt = self.count[len] as i32;
            if code - cnt < first {
                return Ok(self.symbols[index + ((code - first) as usize)]);
            }
            index += cnt as usize;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err("Invalid Huffman code in DEFLATE stream".to_string())
    }
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD_ADLER;
        b %= MOD_ADLER;
    }
    (b << 16) | a
}

pub fn zlib_decompress(raw: &[u8]) -> Result<Vec<u8>, String> {
    if raw.len() < 6 {
        return Err("zlib buffer too short (< 6 bytes)".to_string());
    }
    let cmf = raw[0];
    let flg = raw[1];
    if (cmf & 0x0F) != 8 || ((((cmf as u16) << 8) | (flg as u16)) % 31) != 0 {
        return Err("Invalid RFC-1950 zlib header".to_string());
    }
    if (flg & 0x20) != 0 {
        return Err("zlib preset dictionary not supported".to_string());
    }

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let deflate_slice = &raw[2..raw.len() - 4];
    let expected_adler = u32::from_be_bytes([
        raw[raw.len() - 4],
        raw[raw.len() - 3],
        raw[raw.len() - 2],
        raw[raw.len() - 1],
    ]);

    let mut br = BitReader::new(deflate_slice);
    let mut out = Vec::with_capacity(deflate_slice.len().saturating_mul(2));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_le()? as usize;
                let nlen = br.read_u16_le()? as usize;
                if (len ^ nlen) != 0xFFFF {
                    return Err("Stored DEFLATE block LEN/NLEN mismatch".to_string());
                }
                if br.pos + len > br.data.len() {
                    return Err("Truncated stored DEFLATE block".to_string());
                }
                out.extend_from_slice(&br.data[br.pos..br.pos + len]);
                br.pos += len;
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    for x in &mut ll[0..=143] { *x = 8; }
                    for x in &mut ll[144..=255] { *x = 9; }
                    for x in &mut ll[256..=279] { *x = 7; }
                    for x in &mut ll[280..=287] { *x = 8; }
                    let dl = [5u8; 32];
                    (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
                } else {
                    let hlit = (br.read_bits(5)? as usize) + 257;
                    let hdist = (br.read_bits(5)? as usize) + 1;
                    let hclen = (br.read_bits(4)? as usize) + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::build(&cl_lens)?;
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut idx = 0usize;
                    while idx < hlit + hdist {
                        let sym = cl_tbl.decode(&mut br)?;
                        if sym <= 15 {
                            lens[idx] = sym as u8;
                            idx += 1;
                        } else if sym == 16 {
                            if idx == 0 {
                                return Err("Repeat previous length at start of table".to_string());
                            }
                            let prev = lens[idx - 1];
                            let rep = (br.read_bits(2)? as usize) + 3;
                            for _ in 0..rep {
                                if idx >= lens.len() {
                                    return Err("Code length repeat overflow".to_string());
                                }
                                lens[idx] = prev;
                                idx += 1;
                            }
                        } else if sym == 17 {
                            let rep = (br.read_bits(3)? as usize) + 3;
                            idx = (idx + rep).min(lens.len());
                        } else if sym == 18 {
                            let rep = (br.read_bits(7)? as usize) + 11;
                            idx = (idx + rep).min(lens.len());
                        } else {
                            return Err("Invalid code-length symbol".to_string());
                        }
                    }
                    (
                        HuffTable::build(&lens[..hlit])?,
                        HuffTable::build(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_tbl.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let l_idx = sym - 257;
                        let length = LEN_BASE[l_idx] + (br.read_bits(LEN_EXTRA[l_idx])? as usize);
                        let d_sym = dist_tbl.decode(&mut br)? as usize;
                        if d_sym >= 30 {
                            return Err("Invalid DEFLATE distance symbol".to_string());
                        }
                        let dist = DIST_BASE[d_sym] + (br.read_bits(DIST_EXTRA[d_sym])? as usize);
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE back-reference distance out of bounds".to_string());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err("Invalid DEFLATE literal/length symbol".to_string());
                    }
                }
            }
            _ => return Err("Invalid DEFLATE block type 3".to_string()),
        }
        if bfinal == 1 {
            break;
        }
    }

    if adler32(&out) != expected_adler {
        return Err("zlib Adler-32 checksum mismatch".to_string());
    }
    Ok(out)
}

// ============================================================================
// 3. `ARKHAL01` `64B`-Aligned POSIX / Win32 Zero-Copy `mmap` & `80 MiB` Arena
// ============================================================================

#[derive(Clone, Debug)]
pub struct ArkHeaderInfo {
    pub version: u16,
    pub kind: u16,
    pub dtype_code: u32,
    pub n_layers: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub dim2: u32,
    pub payload_offset: usize,
    pub payload_nbytes: usize,
    pub checksum64: u64,
    pub slot_tag: String,
    pub total_file_bytes: usize,
}

impl ArkHeaderInfo {
    pub fn parse(raw: &[u8], total_file_bytes: usize) -> Result<Self, String> {
        if raw.len() < ARKHAL_HEADER_BYTES {
            return Err(format!("File too small for 64B ARKHAL01 header: {} B", raw.len()));
        }
        if &raw[0..8] != ARKHAL_MAGIC {
            return Err("Invalid ARKHAL01 magic bytes".to_string());
        }
        let version = u16::from_le_bytes([raw[8], raw[9]]);
        let kind = u16::from_le_bytes([raw[10], raw[11]]);
        let dtype_code = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let n_layers = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let dim0 = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let dim1 = u32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);
        let dim2 = u32::from_le_bytes([raw[28], raw[29], raw[30], raw[31]]);
        let payload_offset = u64::from_le_bytes([
            raw[32], raw[33], raw[34], raw[35], raw[36], raw[37], raw[38], raw[39],
        ]) as usize;
        let payload_nbytes = u64::from_le_bytes([
            raw[40], raw[41], raw[42], raw[43], raw[44], raw[45], raw[46], raw[47],
        ]) as usize;
        let checksum64 = u64::from_le_bytes([
            raw[48], raw[49], raw[50], raw[51], raw[52], raw[53], raw[54], raw[55],
        ]);
        if version != ARKHAL_VERSION {
            return Err(format!("Unsupported ARKHAL01 version={}", version));
        }
        if (payload_offset % ARKHAL_ALIGNMENT) != 0 || payload_offset + payload_nbytes > total_file_bytes {
            return Err(format!(
                "Unaligned or truncated ARKHAL01 payload: off={} len={} fsize={}",
                payload_offset, payload_nbytes, total_file_bytes
            ));
        }
        let tag_end = raw[56..64].iter().position(|&b| b == 0).unwrap_or(8);
        let slot_tag = String::from_utf8_lossy(&raw[56..56 + tag_end]).to_string();
        Ok(Self {
            version,
            kind,
            dtype_code,
            n_layers,
            dim0,
            dim1,
            dim2,
            payload_offset,
            payload_nbytes,
            checksum64,
            slot_tag,
            total_file_bytes,
        })
    }

    pub fn itemsize(&self) -> usize {
        match self.dtype_code {
            ARKHAL_DTYPE_FLOAT16 | ARKHAL_DTYPE_BFLOAT16_U16 => 2,
            ARKHAL_DTYPE_FLOAT32 | ARKHAL_DTYPE_INT32_Q18 => 4,
            _ => 2,
        }
    }
}

pub fn compute_arkhal_checksum64(payload: &[u8]) -> u64 {
    let crc = crc32_ieee(payload, 0) as u64;
    let len32 = (payload.len() as u64) & 0xFFFF_FFFF;
    (len32 << 32) | crc
}

pub fn arkplug_offsets(
    n_layers: usize,
    rank: usize,
    d_model: usize,
    d_ffn: usize,
    itemsize: usize,
) -> (usize, usize, usize, usize, usize, usize, usize) {
    let off_po = ARKHAL_HEADER_BYTES;
    let nb_po = n_layers * rank * d_model * itemsize;
    let off_pfk = align64(off_po + nb_po);
    let nb_pfk = n_layers * rank * d_ffn * itemsize;
    let off_pfv = align64(off_pfk + nb_pfk);
    let nb_pfv = n_layers * rank * d_model * itemsize;
    let end_off = align64(off_pfv + nb_pfv);
    (
        off_po,
        nb_po,
        off_pfk,
        nb_pfk,
        off_pfv,
        nb_pfv,
        end_off - ARKHAL_HEADER_BYTES,
    )
}

pub fn write_arkhal_header_bytes(
    kind: u16,
    dtype_code: u32,
    n_layers: u32,
    dim0: u32,
    dim1: u32,
    dim2: u32,
    payload_nbytes: usize,
    checksum64: u64,
    slot_tag: &str,
) -> [u8; 64] {
    let mut hdr = [0u8; 64];
    hdr[0..8].copy_from_slice(ARKHAL_MAGIC);
    hdr[8..10].copy_from_slice(&ARKHAL_VERSION.to_le_bytes());
    hdr[10..12].copy_from_slice(&kind.to_le_bytes());
    hdr[12..16].copy_from_slice(&dtype_code.to_le_bytes());
    hdr[16..20].copy_from_slice(&n_layers.to_le_bytes());
    hdr[20..24].copy_from_slice(&dim0.to_le_bytes());
    hdr[24..28].copy_from_slice(&dim1.to_le_bytes());
    hdr[28..32].copy_from_slice(&dim2.to_le_bytes());
    hdr[32..40].copy_from_slice(&(ARKHAL_HEADER_BYTES as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&(payload_nbytes as u64).to_le_bytes());
    hdr[48..56].copy_from_slice(&checksum64.to_le_bytes());
    let tb = slot_tag.as_bytes();
    let cp = tb.len().min(8);
    hdr[56..56 + cp].copy_from_slice(&tb[..cp]);
    hdr
}

// --- Zero-Crate Native OS Read-Only File Mapping (POSIX `mmap` + Win32 `MapViewOfFile`) ---

#[cfg(unix)]
mod os_mmap {
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    #[cfg(target_os = "linux")]
    const MADV_WILLNEED: i32 = 3;
    #[cfg(target_os = "linux")]
    const MADV_DONTNEED: i32 = 4;

    extern "C" {
        fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, length: usize) -> i32;
        #[cfg(target_os = "linux")]
        fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
    }

    pub struct RawFileMmap {
        ptr: *mut u8,
        len: usize,
        _file: File,
    }

    unsafe impl Send for RawFileMmap {}
    unsafe impl Sync for RawFileMmap {}

    impl RawFileMmap {
        pub fn map_readonly(file: File, len: usize, advise_willneed: bool) -> Result<Self, String> {
            if len == 0 {
                return Err("Cannot mmap empty file".to_string());
            }
            let fd = file.as_raw_fd();
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
            if (ptr as isize) == -1 || ptr.is_null() {
                return Err("POSIX mmap(PROT_READ, MAP_PRIVATE) failed".to_string());
            }
            #[cfg(target_os = "linux")]
            if advise_willneed {
                unsafe {
                    let _ = madvise(ptr, len, MADV_WILLNEED);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = advise_willneed;
            Ok(Self { ptr, len, _file: file })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }

        #[inline]
        pub fn base_addr(&self) -> usize {
            self.ptr as usize
        }
    }

    impl Drop for RawFileMmap {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                unsafe {
                    #[cfg(target_os = "linux")]
                    {
                        let _ = madvise(self.ptr, self.len, MADV_DONTNEED);
                    }
                    let _ = munmap(self.ptr, self.len);
                }
                self.ptr = std::ptr::null_mut();
                self.len = 0;
            }
        }
    }
}

#[cfg(windows)]
mod os_mmap {
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            hFile: *mut core::ffi::c_void,
            lpAttributes: *mut core::ffi::c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut core::ffi::c_void;
        fn MapViewOfFile(
            hFileMappingObject: *mut core::ffi::c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut u8;
        fn UnmapViewOfFile(lpBaseAddress: *const u8) -> i32;
        fn CloseHandle(hObject: *mut core::ffi::c_void) -> i32;
    }

    pub struct RawFileMmap {
        ptr: *mut u8,
        len: usize,
        mapping_handle: *mut core::ffi::c_void,
        _file: File,
    }

    unsafe impl Send for RawFileMmap {}
    unsafe impl Sync for RawFileMmap {}

    impl RawFileMmap {
        pub fn map_readonly(file: File, len: usize, _advise_willneed: bool) -> Result<Self, String> {
            if len == 0 {
                return Err("Cannot mmap empty file".to_string());
            }
            let h_file = file.as_raw_handle() as *mut core::ffi::c_void;
            let mh = unsafe {
                CreateFileMappingW(
                    h_file,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mh.is_null() {
                return Err("Win32 CreateFileMappingW failed".to_string());
            }
            let ptr = unsafe { MapViewOfFile(mh, FILE_MAP_READ, 0, 0, len) };
            if ptr.is_null() {
                unsafe {
                    let _ = CloseHandle(mh);
                }
                return Err("Win32 MapViewOfFile failed".to_string());
            }
            Ok(Self {
                ptr,
                len,
                mapping_handle: mh,
                _file: file,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }

        #[inline]
        pub fn base_addr(&self) -> usize {
            self.ptr as usize
        }
    }

    impl Drop for RawFileMmap {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = UnmapViewOfFile(self.ptr as *const u8);
                }
                self.ptr = std::ptr::null_mut();
            }
            if !self.mapping_handle.is_null() {
                unsafe {
                    let _ = CloseHandle(self.mapping_handle);
                }
                self.mapping_handle = std::ptr::null_mut();
            }
        }
    }
}

pub use os_mmap::RawFileMmap;

pub struct MappedArkSlot {
    pub slot_id: String,
    pub path: PathBuf,
    pub header: ArkHeaderInfo,
    pub raw_mmap: RawFileMmap,
    pub touch_xor: u8,
}

impl MappedArkSlot {
    pub fn open(
        slot_id: &str,
        path: &Path,
        verify_checksum: bool,
        touch_pages: bool,
    ) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed opening {}: {}", path.display(), e))?;
        let fsize = file
            .metadata()
            .map_err(|e| format!("Metadata error {}: {}", path.display(), e))?
            .len() as usize;
        let raw_mmap = RawFileMmap::map_readonly(file, fsize, touch_pages)?;
        let bytes = raw_mmap.as_slice();
        let header = ArkHeaderInfo::parse(&bytes[..ARKHAL_HEADER_BYTES.min(bytes.len())], fsize)?;

        let pay_start = header.payload_offset;
        let pay_end = pay_start + header.payload_nbytes;
        let payload = &bytes[pay_start..pay_end];
        let payload_addr = raw_mmap.base_addr() + pay_start;
        if !is_ptr_aligned64(payload_addr) {
            return Err(format!("Mapped payload ptr {:#x} is not 64B aligned", payload_addr));
        }

        if verify_checksum {
            let got = compute_arkhal_checksum64(payload);
            if got != header.checksum64 {
                return Err(format!(
                    "ARKHAL01 checksum mismatch in {}: expected {:#x}, got {:#x}",
                    path.display(),
                    header.checksum64,
                    got
                ));
            }
        }

        let mut touch_xor = 0u8;
        if touch_pages && !payload.is_empty() {
            let mut off = 0usize;
            while off < payload.len() {
                touch_xor ^= payload[off];
                off += 65536;
            }
        }

        Ok(Self {
            slot_id: slot_id.to_string(),
            path: path.to_path_buf(),
            header,
            raw_mmap,
            touch_xor,
        })
    }

    #[inline]
    pub fn mapped_payload_bytes(&self) -> usize {
        self.header.payload_nbytes
    }

    #[inline]
    pub fn payload_ptr(&self) -> *const u8 {
        unsafe { self.raw_mmap.as_slice().as_ptr().add(self.header.payload_offset) }
    }

    /// Returns `(po_ptr, pfk_ptr, pfv_ptr)` for `.arkplug`, verifying 64-byte alignment on all 3 tensors.
    pub fn arkplug_tensor_ptrs(&self) -> Result<(*const u16, *const u16, *const u16), String> {
        if self.header.kind != ARKHAL_KIND_ARKPLUG {
            return Err("Slot is not an ARKPLUG container".to_string());
        }
        let (off_po, _, off_pfk, _, off_pfv, _, _) = arkplug_offsets(
            self.header.n_layers as usize,
            self.header.dim0 as usize,
            self.header.dim1 as usize,
            self.header.dim2 as usize,
            self.header.itemsize(),
        );
        let base = self.raw_mmap.as_slice().as_ptr();
        let p_po = unsafe { base.add(off_po) as *const u16 };
        let p_pfk = unsafe { base.add(off_pfk) as *const u16 };
        let p_pfv = unsafe { base.add(off_pfv) as *const u16 };
        if !is_ptr_aligned64(p_po as usize)
            || !is_ptr_aligned64(p_pfk as usize)
            || !is_ptr_aligned64(p_pfv as usize)
        {
            return Err("ARKPLUG sub-tensor pointer violated 64-byte alignment".to_string());
        }
        Ok((p_po, p_pfk, p_pfv))
    }

    /// Returns `pfv` pointer for a specific `layer_idx` (`[rank, d_model]` FP16 slice, 64B-aligned when `rank*d_model*2 % 64 == 0`).
    pub fn arkplug_layer_pfv_ptr(&self, layer_idx: usize) -> Result<*const u16, String> {
        let (_, _, p_pfv) = self.arkplug_tensor_ptrs()?;
        if layer_idx >= (self.header.n_layers as usize) {
            return Err("layer_idx out of range for .arkplug".to_string());
        }
        let stride_u16 = (self.header.dim0 as usize) * (self.header.dim1 as usize);
        let ptr = unsafe { p_pfv.add(layer_idx * stride_u16) };
        if !is_ptr_aligned64(ptr as usize) {
            return Err("Layer pfv slice is not 64-byte aligned".to_string());
        }
        Ok(ptr)
    }
}

#[derive(Clone, Debug)]
struct CatalogEntry {
    slot_id: String,
    path: PathBuf,
    kind: u16,
    payload_bytes: usize,
}

pub struct ArkonMmapArena {
    pub arena_budget_bytes: usize,
    pub max_active_plugs: usize,
    pub max_active_dbs: usize,
    catalog: Vec<CatalogEntry>,
    active_plugs: VecDeque<MappedArkSlot>,
    active_dbs: VecDeque<MappedArkSlot>,
    pub peak_mapped_bytes: usize,
    pub total_swaps: u64,
    pub evictions: u64,
}

impl ArkonMmapArena {
    pub fn new(arena_budget_bytes: usize, max_active_plugs: usize, max_active_dbs: usize) -> Self {
        Self {
            arena_budget_bytes,
            max_active_plugs: max_active_plugs.max(1),
            max_active_dbs: max_active_dbs.max(1),
            catalog: Vec::new(),
            active_plugs: VecDeque::new(),
            active_dbs: VecDeque::new(),
            peak_mapped_bytes: 0,
            total_swaps: 0,
            evictions: 0,
        }
    }

    pub fn register_file(&mut self, slot_id: &str, path: &Path) -> Result<ArkHeaderInfo, String> {
        let mut f = File::open(path).map_err(|e| format!("Open error {}: {}", path.display(), e))?;
        let fsize = f
            .metadata()
            .map_err(|e| format!("Stat error {}: {}", path.display(), e))?
            .len() as usize;
        let mut hdr_buf = [0u8; ARKHAL_HEADER_BYTES];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("Header read error {}: {}", path.display(), e))?;
        let info = ArkHeaderInfo::parse(&hdr_buf, fsize)?;

        if let Some(ex) = self.catalog.iter_mut().find(|c| c.slot_id == slot_id) {
            ex.path = path.to_path_buf();
            ex.kind = info.kind;
            ex.payload_bytes = info.payload_nbytes;
        } else {
            self.catalog.push(CatalogEntry {
                slot_id: slot_id.to_string(),
                path: path.to_path_buf(),
                kind: info.kind,
                payload_bytes: info.payload_nbytes,
            });
        }
        Ok(info)
    }

    pub fn catalog_ids_by_kind(&self, kind: u16) -> Vec<String> {
        self.catalog
            .iter()
            .filter(|c| c.kind == kind)
            .map(|c| c.slot_id.clone())
            .collect()
    }

    pub fn current_mapped_bytes(&self) -> usize {
        let p: usize = self.active_plugs.iter().map(|s| s.mapped_payload_bytes()).sum();
        let d: usize = self.active_dbs.iter().map(|s| s.mapped_payload_bytes()).sum();
        p + d
    }

    fn evict_for_incoming(&mut self, incoming_bytes: usize, kind: u16) {
        if kind == ARKHAL_KIND_ARKPLUG {
            while self.active_plugs.len() >= self.max_active_plugs {
                if self.active_plugs.pop_front().is_some() {
                    self.evictions += 1;
                }
            }
        } else {
            while self.active_dbs.len() >= self.max_active_dbs {
                if self.active_dbs.pop_front().is_some() {
                    self.evictions += 1;
                }
            }
        }
        while self.current_mapped_bytes() + incoming_bytes > self.arena_budget_bytes {
            if !self.active_plugs.is_empty() {
                self.active_plugs.pop_front();
                self.evictions += 1;
            } else if !self.active_dbs.is_empty() {
                self.active_dbs.pop_front();
                self.evictions += 1;
            } else {
                break;
            }
        }
    }

    /// Activates `slot_id` inside the fixed `80 MiB` arena, evicting LRU slots via `MADV_DONTNEED` + `munmap` first.
    /// Returns `(kind, aligned64_addr, swap_latency_us)`.
    pub fn activate_slot(
        &mut self,
        slot_id: &str,
        verify_checksum: bool,
        touch_pages: bool,
    ) -> Result<(u16, usize, u64), String> {
        let t0 = Instant::now();
        if let Some(pos) = self.active_plugs.iter().position(|s| s.slot_id == slot_id) {
            let slot = self.active_plugs.remove(pos).unwrap();
            let addr = slot.payload_ptr() as usize;
            let kind = slot.header.kind;
            self.active_plugs.push_back(slot);
            self.total_swaps += 1;
            return Ok((kind, addr, t0.elapsed().as_micros() as u64));
        }
        if let Some(pos) = self.active_dbs.iter().position(|s| s.slot_id == slot_id) {
            let slot = self.active_dbs.remove(pos).unwrap();
            let addr = slot.payload_ptr() as usize;
            let kind = slot.header.kind;
            self.active_dbs.push_back(slot);
            self.total_swaps += 1;
            return Ok((kind, addr, t0.elapsed().as_micros() as u64));
        }

        let cat = self
            .catalog
            .iter()
            .find(|c| c.slot_id == slot_id)
            .cloned()
            .ok_or_else(|| format!("Slot '{}' is not registered in ArkonMmapArena", slot_id))?;

        if cat.payload_bytes > self.arena_budget_bytes {
            return Err(format!(
                "Slot '{}' ({} B) exceeds arena_budget_bytes ({} B)",
                slot_id, cat.payload_bytes, self.arena_budget_bytes
            ));
        }

        self.evict_for_incoming(cat.payload_bytes, cat.kind);
        let mapped = MappedArkSlot::open(&cat.slot_id, &cat.path, verify_checksum, touch_pages)?;
        let addr = mapped.payload_ptr() as usize;
        let kind = mapped.header.kind;
        if kind == ARKHAL_KIND_ARKPLUG {
            self.active_plugs.push_back(mapped);
        } else {
            self.active_dbs.push_back(mapped);
        }
        let cur = self.current_mapped_bytes();
        if cur > self.peak_mapped_bytes {
            self.peak_mapped_bytes = cur;
        }
        self.total_swaps += 1;
        Ok((kind, addr, t0.elapsed().as_micros() as u64))
    }

    pub fn active_plug(&self, slot_id: &str) -> Option<&MappedArkSlot> {
        self.active_plugs.iter().find(|s| s.slot_id == slot_id)
    }

    pub fn active_db(&self, slot_id: &str) -> Option<&MappedArkSlot> {
        self.active_dbs.iter().find(|s| s.slot_id == slot_id)
    }

    pub fn clear_all(&mut self) {
        self.active_plugs.clear();
        self.active_dbs.clear();
    }
}

/// Reads current Linux process `VmRSS` in KiB (`kB`) from `/proc/self/status` (`0` on non-Linux).
pub fn read_linux_vm_rss_kib() -> u64 {
    if let Ok(txt) = fs::read_to_string("/proc/self/status") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb_str = rest.trim().split_whitespace().next().unwrap_or("0");
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}

/// Reads current Linux process `VmRSS` rounded down to whole MiB (`0` on non-Linux).
pub fn read_linux_vm_rss_mib() -> u64 {
    read_linux_vm_rss_kib() / 1024
}

// ============================================================================
// 4. `.arkdb v3` 4D Causal Spacetime Light-Cone Gate (`Stand 8.1` Parity)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ArkdbV3Episode {
    pub episode_id: String,
    pub arkdb_slot_id: String,
    pub tau_wall_ms: i64,
    pub branch_lineage: Vec<String>,
    pub s_rev: u32,
    pub lineage_key: String,
}

pub fn normalize_branch_lineage(branch: &str) -> Vec<String> {
    let trimmed = branch.trim().trim_matches('/');
    if trimmed.is_empty() {
        return vec!["root".to_string()];
    }
    let mut parts: Vec<String> = trimmed
        .split('/')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    if parts.is_empty() {
        return vec!["root".to_string()];
    }
    if parts[0] != "root" {
        parts.insert(0, "root".to_string());
    }
    parts
}

pub fn is_branch_ancestor(ancestor: &[String], query: &[String]) -> bool {
    if ancestor.len() > query.len() {
        return false;
    }
    &query[..ancestor.len()] == ancestor
}

/// Evaluates strict causal past light-cone `C^-(t_q, b_q)` + CRDT `s_rev` revision superseding.
pub fn filter_arkdb_v3_causal_cone<'a>(
    episodes: &'a [ArkdbV3Episode],
    query_tau_ms: i64,
    query_branch: &str,
) -> Vec<&'a ArkdbV3Episode> {
    let q_lin = normalize_branch_lineage(query_branch);
    let mut eligible: Vec<&'a ArkdbV3Episode> = episodes
        .iter()
        .filter(|ep| ep.tau_wall_ms <= query_tau_ms && is_branch_ancestor(&ep.branch_lineage, &q_lin))
        .collect();

    // CRDT revision superseding strictly inside the causal light-cone!
    let mut winners: Vec<&'a ArkdbV3Episode> = Vec::with_capacity(eligible.len());
    for ep in eligible.drain(..) {
        if ep.lineage_key.is_empty() {
            winners.push(ep);
            continue;
        }
        if let Some(existing) = winners.iter_mut().find(|w| w.lineage_key == ep.lineage_key) {
            if (ep.s_rev, ep.tau_wall_ms) >= (existing.s_rev, existing.tau_wall_ms) {
                *existing = ep;
            }
        } else {
            winners.push(ep);
        }
    }
    winners
}

// ============================================================================
// 5. `.arkimprint` (`ARKIMP01`) Zero-Pickle Cognitive Imprint Lens Loader
// ============================================================================

#[derive(Clone, Debug)]
pub struct ArkImprintSummary {
    pub imprint_id: String,
    pub uri: String,
    pub display_name: String,
    pub subject_kind: String,
    pub second_opinion_voice_tag: String,
    pub core_principles: Vec<String>,
    pub refuses_to_tolerate: Vec<String>,
    pub trigger_keywords: Vec<String>,
    pub zlib_compressed: bool,
    pub uncompressed_payload_bytes: usize,
    pub payload_sha256: String,
    pub payload_sha256_verified: bool,
    pub file_bytes: usize,
}

impl ArkImprintSummary {
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("Failed reading {}: {}", path.display(), e))?;
        Self::parse_bytes(&raw)
    }

    pub fn parse_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 12 || &raw[0..8] != ARKIMPRINT_MAGIC {
            return Err("Invalid .arkimprint magic (expected ARKIMP01)".to_string());
        }
        let m_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        if 12 + m_len > raw.len() {
            return Err("Truncated .arkimprint manifest".to_string());
        }
        let manifest_str = std::str::from_utf8(&raw[12..12 + m_len])
            .map_err(|_| "Invalid UTF-8 in .arkimprint JSON manifest".to_string())?;
        let stored_payload = &raw[12 + m_len..];

        let zlib_compressed = json_extract_bool(manifest_str, "zlib_compressed").unwrap_or(false);
        let raw_payload = if zlib_compressed {
            zlib_decompress(stored_payload)?
        } else {
            stored_payload.to_vec()
        };

        let expected_sha = json_extract_string(manifest_str, "payload_sha256").unwrap_or_default();
        let actual_sha = sha256_hex(&raw_payload);
        if !expected_sha.is_empty() && actual_sha != expected_sha {
            return Err(format!(
                "Corrupted .arkimprint payload: SHA-256 mismatch (expected {}, got {})",
                expected_sha, actual_sha
            ));
        }

        Ok(Self {
            imprint_id: json_extract_string(manifest_str, "imprint_id")
                .unwrap_or_else(|| "unknown".to_string()),
            uri: json_extract_string(manifest_str, "uri")
                .unwrap_or_else(|| "space://imprint/unknown".to_string()),
            display_name: json_extract_string(manifest_str, "display_name")
                .unwrap_or_else(|| "Unknown Imprint".to_string()),
            subject_kind: json_extract_string(manifest_str, "subject_kind")
                .unwrap_or_else(|| "expert".to_string()),
            second_opinion_voice_tag: json_extract_string(manifest_str, "second_opinion_voice_tag")
                .unwrap_or_default(),
            core_principles: json_extract_string_array(manifest_str, "core_principles"),
            refuses_to_tolerate: json_extract_string_array(manifest_str, "refuses_to_tolerate"),
            trigger_keywords: json_extract_string_array(manifest_str, "trigger_keywords"),
            zlib_compressed,
            uncompressed_payload_bytes: raw_payload.len(),
            payload_sha256: actual_sha,
            payload_sha256_verified: true,
            file_bytes: raw.len(),
        })
    }

    pub fn build_second_opinion_cue(&self, mode: &str, prompt: &str, auto_gate: bool) -> String {
        if mode == "off" {
            return String::new();
        }
        if auto_gate && !prompt.is_empty() && !self.trigger_keywords.is_empty() {
            let p_low = prompt.to_lowercase();
            let hits = self
                .trigger_keywords
                .iter()
                .filter(|kw| p_low.contains(&kw.to_lowercase()))
                .count();
            if hits == 0 && prompt.len() < 96 {
                return String::new();
            }
        }
        let p_short = self
            .core_principles
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        let a_short = self
            .refuses_to_tolerate
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "[Second-Opinion Lens ({}) {} | {}] Principles: {}. Anti-Subspace: {}.",
            mode, self.uri, self.second_opinion_voice_tag, p_short, a_short
        )
    }
}

// ============================================================================
// 6. Lightweight Zero-Crate JSON Field Extractors & Escaper
// ============================================================================

pub fn json_escape(s: &str) -> String {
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

fn find_json_key_value_start<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{}\"", key);
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search_from = after_key;
    }
    None
}

fn parse_json_string_literal(s: &str) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = s[1..].char_indices();
    while let Some((idx, ch)) = chars.next() {
        if ch == '"' {
            return Some((out, 1 + idx + 1));
        }
        if ch == '\\' {
            if let Some((_, esc)) = chars.next() {
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let mut hex = String::with_capacity(4);
                        for _ in 0..4 {
                            if let Some((_, hc)) = chars.next() {
                                hex.push(hc);
                            }
                        }
                        if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                            if let Some(uc) = char::from_u32(cp) {
                                out.push(uc);
                            }
                        }
                    }
                    other => out.push(other),
                }
            }
        } else {
            out.push(ch);
        }
    }
    None
}

pub fn json_extract_string(json: &str, key: &str) -> Option<String> {
    let val_s = find_json_key_value_start(json, key)?;
    parse_json_string_literal(val_s).map(|(s, _)| s)
}

pub fn json_extract_bool(json: &str, key: &str) -> Option<bool> {
    let val_s = find_json_key_value_start(json, key)?;
    if val_s.starts_with("true") {
        Some(true)
    } else if val_s.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub fn json_extract_i64(json: &str, key: &str) -> Option<i64> {
    let val_s = find_json_key_value_start(json, key)?;
    let end = val_s
        .find(|c: char| !(c.is_ascii_digit() || c == '-'))
        .unwrap_or(val_s.len());
    if end == 0 {
        return None;
    }
    val_s[..end].parse::<i64>().ok()
}

pub fn json_extract_i64_array(json: &str, key: &str) -> Option<Vec<i64>> {
    let val_s = find_json_key_value_start(json, key)?;
    if !val_s.starts_with('[') {
        return None;
    }
    let close = val_s.find(']')?;
    let inner = &val_s[1..close];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            if let Ok(v) = t.parse::<i64>() {
                out.push(v);
            }
        }
    }
    Some(out)
}

pub fn json_extract_string_array(json: &str, key: &str) -> Vec<String> {
    let Some(val_s) = find_json_key_value_start(json, key) else {
        return Vec::new();
    };
    if !val_s.starts_with('[') {
        return Vec::new();
    }
    let mut cur = &val_s[1..];
    let mut out = Vec::new();
    loop {
        cur = cur.trim_start();
        if cur.is_empty() || cur.starts_with(']') {
            break;
        }
        if let Some((item, consumed)) = parse_json_string_literal(cur) {
            out.push(item);
            cur = cur[consumed..].trim_start();
            if let Some(after_comma) = cur.strip_prefix(',') {
                cur = after_comma;
            }
        } else {
            break;
        }
    }
    out
}

/// Exact zero-FP decimal JSON number -> `Q14.18` (`1.0 == 262_144`).
/// Parses raw ASCII digits into `i64`: `sign * (w * 262_144 + (f * 262_144 + 500_000) / 1_000_000)`.
pub fn json_extract_q18_decimal(json: &str, key: &str) -> Option<i32> {
    let val_s = find_json_key_value_start(json, key)?;
    let bytes = val_s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let sign: i64 = if bytes[i] == b'-' {
        i += 1;
        -1
    } else if bytes[i] == b'+' {
        i += 1;
        1
    } else {
        1
    };
    let mut whole: i64 = 0;
    let mut saw_digit = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        saw_digit = true;
        whole = whole.saturating_mul(10).saturating_add((bytes[i] - b'0') as i64);
        i += 1;
    }
    let mut frac6: i64 = 0;
    let mut scale: i64 = 100_000;
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            saw_digit = true;
            if scale > 0 {
                frac6 += ((bytes[i] - b'0') as i64) * scale;
                scale /= 10;
            }
            i += 1;
        }
    }
    if !saw_digit {
        return None;
    }
    let mag = whole.saturating_mul(262_144).saturating_add((frac6.saturating_mul(262_144) + 500_000) / 1_000_000);
    let q18 = sign.saturating_mul(mag).clamp(i32::MIN as i64, i32::MAX as i64);
    Some(q18 as i32)
}

/// Returns the balanced `{...}` substring slice for a nested JSON object key (e.g. `"arkond"`).
pub fn json_extract_object_slice<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let val_s = find_json_key_value_start(json, key)?;
    if !val_s.starts_with('{') {
        return None;
    }
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut esc = false;
    for (idx, ch) in val_s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&val_s[..=idx]);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Extracts the prompt for OpenAI-compatible `/v1/chat/completions`:
/// 1. If `"messages":[...]` is present, walks each top-level `{...}` message object (respecting JSON string escapes)
///    and returns the LAST `"role":"user"` message's `"content"` (or the last message with `"content"` if no user role).
/// 2. Otherwise falls back to top-level `"prompt"` or `"content"`.
pub fn extract_openai_chat_prompt(json: &str) -> Option<String> {
    if let Some(val_s) = find_json_key_value_start(json, "messages") {
        if val_s.starts_with('[') {
            let bytes = val_s.as_bytes();
            let mut i = 1usize;
            let mut in_str = false;
            let mut esc = false;
            let mut brace_depth = 0usize;
            let mut bracket_depth = 1usize;
            let mut obj_start: Option<usize> = None;
            let mut last_user: Option<String> = None;
            let mut last_any: Option<String> = None;
            while i < bytes.len() {
                let b = bytes[i];
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' => {
                            if brace_depth == 0 && bracket_depth == 1 {
                                obj_start = Some(i);
                            }
                            brace_depth += 1;
                        }
                        b'}' => {
                            if brace_depth > 0 {
                                brace_depth -= 1;
                                if brace_depth == 0 && bracket_depth == 1 {
                                    if let Some(st) = obj_start.take() {
                                        let obj_s = &val_s[st..=i];
                                        if let Some(cnt) = json_extract_string(obj_s, "content") {
                                            let role = json_extract_string(obj_s, "role").unwrap_or_default();
                                            if role.eq_ignore_ascii_case("user") {
                                                last_user = Some(cnt.clone());
                                            }
                                            last_any = Some(cnt);
                                        }
                                    }
                                }
                            }
                        }
                        b'[' => bracket_depth += 1,
                        b']' => {
                            if brace_depth == 0 {
                                bracket_depth = bracket_depth.saturating_sub(1);
                                if bracket_depth == 0 {
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            if let Some(u) = last_user.or(last_any) {
                return Some(u);
            }
        }
    }
    json_extract_string(json, "prompt").or_else(|| json_extract_string(json, "content"))
}
