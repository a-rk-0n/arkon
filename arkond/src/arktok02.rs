//! `arkond_native/src/arktok02.rs` — Zero-Alloc Flat-Trie 65K Tokenizer (`ARKTOK02`) & UTF-8 Stream Decoder
//! ========================================================================================================
//! Strictly `#![forbid(unsafe_code)]`, `0` external crates, `0` floating-point ops, `0` heap allocs per node.
//!
//! Binary Container Layout (little-endian, 64B header + payload + optional 24B trailing footer in `.arkpwr2`):
//!   Header (`64 B`):
//!     [0..8]   magic            = b"ARKTOK02"
//!     [8..12]  version          = 2u32
//!     [12..16] vocab_size       = u32
//!     [16..20] n_nodes          = u32
//!     [20..24] n_edges          = u32
//!     [24..28] total_tok_bytes  = u32
//!     [28..32] flags            = u32 (0)
//!     [32..64] payload_sha256   = [u8; 32] (FIPS 180-4 SHA-256 of bytes [64..end])
//!   Payload:
//!     offsets[vocab_size + 1]   (u32 LE)
//!     token_bytes[total_tok_bytes] + 0..3 zero pad bytes to 4B alignment
//!     nodes[n_nodes]            (12 B each: edge_start:u32, edge_count:u16, flags:u16, token_id:i32)
//!     edges[n_edges]            (8 B each:  byte_val:u8, pad[3], next_node:u32) — sorted by byte_val!
//!   Optional Trailing Footer inside `.arkpwr2`:
//!     [eof-24..eof-16] offset_u64 LE
//!     [eof-16..eof-8]  len_u64 LE
//!     [eof-8..eof]     b"ARKTOK02"

#![forbid(unsafe_code)]

use crate::arkdb_imprint::{bytes_to_hex, json_escape, RawFileMmap, Sha256Hasher};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

pub const ARKTOK02_MAGIC: &[u8; 8] = b"ARKTOK02";
pub const ARKTOK02_VERSION: u32 = 2;
pub const ARKTOK02_HEADER_BYTES: usize = 64;
pub const ARKTOK02_FOOTER_BYTES: usize = 24;
const NODE_BYTES: usize = 12;
const EDGE_BYTES: usize = 8;

enum TokBacking {
    Owned(Vec<u8>),
    Mmap(RawFileMmap),
}

impl TokBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            TokBacking::Owned(v) => v.as_slice(),
            TokBacking::Mmap(m) => m.as_slice(),
        }
    }
}

pub struct ArkTok02 {
    backing: TokBacking,
    base_off: usize,
    total_len: usize,
    pub vocab_size: usize,
    pub n_nodes: usize,
    pub n_edges: usize,
    total_tok_bytes: usize,
    offsets_off: usize,
    tok_bytes_off: usize,
    nodes_off: usize,
    edges_off: usize,
    pub payload_sha256: [u8; 32],
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off], b[off + 1], b[off + 2], b[off + 3],
        b[off + 4], b[off + 5], b[off + 6], b[off + 7],
    ])
}

impl ArkTok02 {
    /// Parses & SHA-256 validates an `ARKTOK02` slice inside `backing[base_off..base_off+total_len]`.
    fn from_backing_slice(backing: TokBacking, base_off: usize, total_len: usize) -> Result<Self, String> {
        let all = backing.as_bytes();
        let end_off = base_off
            .checked_add(total_len)
            .ok_or_else(|| "ARKTOK02 slice overflow".to_string())?;
        if end_off > all.len() || total_len < ARKTOK02_HEADER_BYTES {
            return Err("ARKTOK02 buffer truncated".to_string());
        }
        let s = &all[base_off..end_off];
        if &s[0..8] != ARKTOK02_MAGIC {
            return Err("Invalid ARKTOK02 magic".to_string());
        }
        let version = read_u32_le(s, 8);
        if version != ARKTOK02_VERSION {
            return Err(format!("Unsupported ARKTOK02 version={}", version));
        }
        let vocab_size = read_u32_le(s, 12) as usize;
        let n_nodes = read_u32_le(s, 16) as usize;
        let n_edges = read_u32_le(s, 20) as usize;
        let total_tok_bytes = read_u32_le(s, 24) as usize;
        if vocab_size == 0 || n_nodes == 0 {
            return Err("ARKTOK02 empty vocab or trie".to_string());
        }
        let mut expected_sha = [0u8; 32];
        expected_sha.copy_from_slice(&s[32..64]);

        let offsets_off = ARKTOK02_HEADER_BYTES;
        let offsets_bytes = (vocab_size + 1)
            .checked_mul(4)
            .ok_or_else(|| "ARKTOK02 offsets overflow".to_string())?;
        let tok_bytes_off = offsets_off
            .checked_add(offsets_bytes)
            .ok_or_else(|| "ARKTOK02 tok_bytes_off overflow".to_string())?;
        let tok_padded = (total_tok_bytes + 3) & !3usize;
        let nodes_off = tok_bytes_off
            .checked_add(tok_padded)
            .ok_or_else(|| "ARKTOK02 nodes_off overflow".to_string())?;
        let nodes_bytes = n_nodes
            .checked_mul(NODE_BYTES)
            .ok_or_else(|| "ARKTOK02 nodes_bytes overflow".to_string())?;
        let edges_off = nodes_off
            .checked_add(nodes_bytes)
            .ok_or_else(|| "ARKTOK02 edges_off overflow".to_string())?;
        let edges_bytes = n_edges
            .checked_mul(EDGE_BYTES)
            .ok_or_else(|| "ARKTOK02 edges_bytes overflow".to_string())?;
        let need_len = edges_off
            .checked_add(edges_bytes)
            .ok_or_else(|| "ARKTOK02 total size overflow".to_string())?;
        if need_len != total_len {
            return Err(format!("ARKTOK02 size mismatch: need={} got={}", need_len, total_len));
        }

        let mut h = Sha256Hasher::new();
        h.update(&s[ARKTOK02_HEADER_BYTES..]);
        let actual_sha = h.finalize();
        if actual_sha != expected_sha {
            return Err("ARKTOK02 payload SHA-256 verification failed".to_string());
        }

        // Validate monotonic token offsets & trie bounds upfront so encode/decode need zero panics.
        let mut prev_o = read_u32_le(s, offsets_off) as usize;
        if prev_o != 0 {
            return Err("ARKTOK02 offsets[0] != 0".to_string());
        }
        for i in 1..=vocab_size {
            let cur_o = read_u32_le(s, offsets_off + i * 4) as usize;
            if cur_o < prev_o || cur_o > total_tok_bytes {
                return Err(format!("ARKTOK02 invalid offset at token {}", i));
            }
            prev_o = cur_o;
        }
        for ni in 0..n_nodes {
            let no = nodes_off + ni * NODE_BYTES;
            let es = read_u32_le(s, no) as usize;
            let ec = read_u16_le(s, no + 4) as usize;
            let tid = read_i32_le(s, no + 8);
            if es.saturating_add(ec) > n_edges {
                return Err(format!("ARKTOK02 node {} edge range out of bounds", ni));
            }
            if tid >= vocab_size as i32 || tid < -1 {
                return Err(format!("ARKTOK02 node {} invalid token_id {}", ni, tid));
            }
            let mut prev_b: i32 = -1;
            for ei in 0..ec {
                let eo = edges_off + (es + ei) * EDGE_BYTES;
                let bv = s[eo] as i32;
                let nxt = read_u32_le(s, eo + 4) as usize;
                if bv <= prev_b || nxt >= n_nodes {
                    return Err(format!("ARKTOK02 node {} unsorted or invalid edge", ni));
                }
                prev_b = bv;
            }
        }

        Ok(Self {
            backing,
            base_off,
            total_len,
            vocab_size,
            n_nodes,
            n_edges,
            total_tok_bytes,
            offsets_off,
            tok_bytes_off,
            nodes_off,
            edges_off,
            payload_sha256: actual_sha,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let len = bytes.len();
        Self::from_backing_slice(TokBacking::Owned(bytes), 0, len)
    }

    pub fn open_mmap(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Open ARKTOK02 {} failed: {}", path.display(), e))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let mm = RawFileMmap::map_readonly(f, len, false)?;
        Self::from_backing_slice(TokBacking::Mmap(mm), 0, len)
    }

    /// Auto-discovers an optional trailing `ARKTOK02` footer appended to an `.arkpwr2` container.
    /// Returns `Ok(None)` if no trailing footer is present (100% backwards-compatible with v3.0/v3.1 files).
    pub fn open_from_arkpwr02_footer(path: &Path) -> Result<Option<Self>, String> {
        let f = File::open(path).map_err(|e| format!("Open {} failed: {}", path.display(), e))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        if len < ARKTOK02_HEADER_BYTES + ARKTOK02_FOOTER_BYTES {
            return Ok(None);
        }
        let mm = RawFileMmap::map_readonly(f, len, false)?;
        let s = mm.as_slice();
        if &s[len - 8..len] != ARKTOK02_MAGIC {
            return Ok(None);
        }
        let tok_off = read_u64_le(s, len - 24) as usize;
        let tok_len = read_u64_le(s, len - 16) as usize;
        if tok_off.checked_add(tok_len).and_then(|v| v.checked_add(ARKTOK02_FOOTER_BYTES)) != Some(len) {
            return Err("ARKTOK02 trailing footer offset/length mismatch".to_string());
        }
        Ok(Some(Self::from_backing_slice(TokBacking::Mmap(mm), tok_off, tok_len)?))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let all = self.backing.as_bytes();
        all[self.base_off..self.base_off + self.total_len].to_vec()
    }

    /// Serializes an exact vocabulary list (`Vec<Vec<u8>>`) into deterministic flat-Trie `ARKTOK02` binary bytes.
    pub fn build_bytes_from_vocab(tokens: &[Vec<u8>]) -> Result<Vec<u8>, String> {
        if tokens.is_empty() {
            return Err("Cannot build ARKTOK02 from empty vocabulary".to_string());
        }
        struct BuildNode {
            children: Vec<(u8, usize)>,
            token_id: i32,
        }
        let mut nodes: Vec<BuildNode> = vec![BuildNode {
            children: Vec::new(),
            token_id: -1,
        }];
        let mut offsets: Vec<u32> = Vec::with_capacity(tokens.len() + 1);
        let mut tok_bytes: Vec<u8> = Vec::new();
        offsets.push(0);

        for (tid, tok) in tokens.iter().enumerate() {
            tok_bytes.extend_from_slice(tok);
            let cur_off = u32::try_from(tok_bytes.len()).map_err(|_| "ARKTOK02 tok_bytes > 4 GiB")?;
            offsets.push(cur_off);
            if tok.is_empty() {
                continue;
            }
            let mut u = 0usize;
            for &b in tok {
                let found = nodes[u].children.binary_search_by_key(&b, |&(k, _)| k);
                u = match found {
                    Ok(pos) => nodes[u].children[pos].1,
                    Err(ins) => {
                        let nxt = nodes.len();
                        nodes.push(BuildNode {
                            children: Vec::new(),
                            token_id: -1,
                        });
                        nodes[u].children.insert(ins, (b, nxt));
                        nxt
                    }
                };
            }
            // Keep first token ID on duplicate byte strings for deterministic encode().
            if nodes[u].token_id < 0 {
                nodes[u].token_id = tid as i32;
            }
        }

        let total_tok_bytes = tok_bytes.len();
        let tok_padded = (total_tok_bytes + 3) & !3usize;
        let mut edges: Vec<(u8, u32)> = Vec::new();
        let mut flat_nodes: Vec<(u32, u16, i32)> = Vec::with_capacity(nodes.len());
        for nd in &nodes {
            let es = u32::try_from(edges.len()).map_err(|_| "ARKTOK02 too many edges")?;
            let ec = u16::try_from(nd.children.len()).map_err(|_| "ARKTOK02 node degree > 65535")?;
            for &(bv, nxt) in &nd.children {
                edges.push((bv, nxt as u32));
            }
            flat_nodes.push((es, ec, nd.token_id));
        }

        let mut payload = Vec::with_capacity(
            offsets.len() * 4 + tok_padded + flat_nodes.len() * NODE_BYTES + edges.len() * EDGE_BYTES,
        );
        for o in &offsets {
            payload.extend_from_slice(&o.to_le_bytes());
        }
        payload.extend_from_slice(&tok_bytes);
        payload.resize(payload.len() + (tok_padded - total_tok_bytes), 0u8);
        for &(es, ec, tid) in &flat_nodes {
            payload.extend_from_slice(&es.to_le_bytes());
            payload.extend_from_slice(&ec.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&tid.to_le_bytes());
        }
        for &(bv, nxt) in &edges {
            payload.push(bv);
            payload.extend_from_slice(&[0u8; 3]);
            payload.extend_from_slice(&nxt.to_le_bytes());
        }

        let mut h = Sha256Hasher::new();
        h.update(&payload);
        let sha = h.finalize();

        let mut out = Vec::with_capacity(ARKTOK02_HEADER_BYTES + payload.len());
        out.extend_from_slice(ARKTOK02_MAGIC);
        out.extend_from_slice(&ARKTOK02_VERSION.to_le_bytes());
        out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&(flat_nodes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(edges.len() as u32).to_le_bytes());
        out.extend_from_slice(&(total_tok_bytes as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&sha);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Builds a compact byte-complete `vocab_size`-entry `ARKTOK02` tokenizer (`0..255` = raw bytes,
    /// `256..` = common multilingual UTF-8 / code subwords) for native zero-alloc tests & demos.
    pub fn build_default_byte_plus_subwords(vocab_size: usize) -> Result<Self, String> {
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(vocab_size.max(256));
        for b in 0..256usize {
            vocab.push(vec![b as u8]);
        }
        let extra_phrases: &[&str] = &[
            "fn ", "let ", "mut ", "pub ", "struct ", "impl ", "return ", "if ", "else ",
            "for ", "while ", "match ", "const ", "arkon", "ARKON", "arkond", "Q14.18",
            "Привет", "мир", "Проверка", "детерминизм", "память", "мозаика", "шаг", "слой",
            "你好", "世界", "确定性", "模型",
            "🚀", "🔥", "🧠", "✅",
            "\n    ", "    ", "->", "=>", "::", "==", "!=", "<=", ">=",
            "step_q18", "verify_arkon", "zero_float", "0-MUL",
        ];
        for ph in extra_phrases {
            if vocab.len() >= vocab_size.max(256) {
                break;
            }
            vocab.push(ph.as_bytes().to_vec());
        }
        let raw = Self::build_bytes_from_vocab(&vocab)?;
        Self::from_bytes(raw)
    }

    #[inline]
    fn find_child(&self, s: &[u8], node_idx: usize, byte_val: u8) -> Option<usize> {
        let no = self.nodes_off + node_idx * NODE_BYTES;
        let es = read_u32_le(s, no) as usize;
        let ec = read_u16_le(s, no + 4) as usize;
        let mut lo = 0usize;
        let mut hi = ec;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let eo = self.edges_off + (es + mid) * EDGE_BYTES;
            let mb = s[eo];
            if mb == byte_val {
                return Some(read_u32_le(s, eo + 4) as usize);
            } else if mb < byte_val {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    /// Zero-alloc greedy longest-match flat-Trie encoding (`0` heap allocs per node!).
    pub fn encode(&self, bytes: &[u8]) -> Vec<i32> {
        let s = &self.backing.as_bytes()[self.base_off..self.base_off + self.total_len];
        let mut out = Vec::with_capacity(bytes.len());
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut node = 0usize;
            let mut best_tok: i32 = -1;
            let mut best_len: usize = 0;
            let mut cur = pos;
            while cur < bytes.len() {
                let Some(nxt) = self.find_child(s, node, bytes[cur]) else {
                    break;
                };
                node = nxt;
                cur += 1;
                let tid = read_i32_le(s, self.nodes_off + node * NODE_BYTES + 8);
                if tid >= 0 {
                    best_tok = tid;
                    best_len = cur - pos;
                }
            }
            if best_tok >= 0 && best_len > 0 {
                out.push(best_tok);
                pos += best_len;
            } else {
                out.push((bytes[pos] as i32) % (self.vocab_size as i32));
                pos += 1;
            }
        }
        out
    }

    /// Exact byte-faithful decoding of token IDs back into raw bytes (`0` allocations beyond `out`).
    pub fn decode_to_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let s = &self.backing.as_bytes()[self.base_off..self.base_off + self.total_len];
        let mut out = Vec::with_capacity(ids.len() * 2);
        for &tid in ids {
            self.append_token_bytes(s, tid, &mut out);
        }
        out
    }

    #[inline]
    pub fn token_bytes(&self, tid: i32) -> &[u8] {
        if tid < 0 || (tid as usize) >= self.vocab_size {
            return &[];
        }
        let s = &self.backing.as_bytes()[self.base_off..self.base_off + self.total_len];
        let i = tid as usize;
        let o0 = read_u32_le(s, self.offsets_off + i * 4) as usize;
        let o1 = read_u32_le(s, self.offsets_off + (i + 1) * 4) as usize;
        if o1 > self.total_tok_bytes || o0 > o1 {
            return &[];
        }
        &s[self.tok_bytes_off + o0..self.tok_bytes_off + o1]
    }

    #[inline]
    fn append_token_bytes(&self, s: &[u8], tid: i32, out: &mut Vec<u8>) {
        if tid < 0 || (tid as usize) >= self.vocab_size {
            return;
        }
        let i = tid as usize;
        let o0 = read_u32_le(s, self.offsets_off + i * 4) as usize;
        let o1 = read_u32_le(s, self.offsets_off + (i + 1) * 4) as usize;
        if o1 <= self.total_tok_bytes && o0 <= o1 {
            out.extend_from_slice(&s[self.tok_bytes_off + o0..self.tok_bytes_off + o1]);
        }
    }

    pub fn sha256_hex(&self) -> String {
        bytes_to_hex(&self.payload_sha256)
    }

    /// Parses a Python-repr `rwkv_vocab_v20230424.txt` line (`<id_1based> <literal> <byte_len>`).
    fn parse_rwkv_vocab_literal(lit: &str) -> Result<Vec<u8>, String> {
        let (is_bytes, inner) = if let Some(r) = lit.strip_prefix("b'").and_then(|s| s.strip_suffix('\'')) {
            (true, r)
        } else if let Some(r) = lit.strip_prefix("b\"").and_then(|s| s.strip_suffix('"')) {
            (true, r)
        } else if let Some(r) = lit.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
            (false, r)
        } else if let Some(r) = lit.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            (false, r)
        } else {
            return Err(format!("Unsupported vocab literal: {}", lit));
        };

        let raw = inner.as_bytes();
        let mut out = Vec::with_capacity(raw.len());
        let mut i = 0usize;
        while i < raw.len() {
            if raw[i] != b'\\' {
                out.push(raw[i]);
                i += 1;
                continue;
            }
            if i + 1 >= raw.len() {
                return Err(format!("Trailing backslash in literal: {}", lit));
            }
            let esc = raw[i + 1];
            i += 2;
            match esc {
                b'\\' => out.push(b'\\'),
                b'\'' => out.push(b'\''),
                b'"' => out.push(b'"'),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'a' => out.push(0x07),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'v' => out.push(0x0B),
                b'0' => out.push(0x00),
                b'x' => {
                    if i + 2 > raw.len() {
                        return Err(format!("Truncated \\x escape in literal: {}", lit));
                    }
                    let hx = std::str::from_utf8(&raw[i..i + 2]).map_err(|e| e.to_string())?;
                    let val = u8::from_str_radix(hx, 16).map_err(|e| e.to_string())?;
                    if is_bytes {
                        out.push(val);
                    } else {
                        let ch = char::from_u32(val as u32).ok_or_else(|| "Invalid \\x char".to_string())?;
                        let mut enc = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                    }
                    i += 2;
                }
                b'u' | b'U' => {
                    let nhex = if esc == b'u' { 4 } else { 8 };
                    if i + nhex > raw.len() {
                        return Err(format!("Truncated unicode escape in literal: {}", lit));
                    }
                    let hx = std::str::from_utf8(&raw[i..i + nhex]).map_err(|e| e.to_string())?;
                    let cp = u32::from_str_radix(hx, 16).map_err(|e| e.to_string())?;
                    let ch = char::from_u32(cp).ok_or_else(|| format!("Invalid codepoint U+{:X}", cp))?;
                    let mut enc = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                    i += nhex;
                }
                other => {
                    out.push(b'\\');
                    out.push(other);
                }
            }
        }
        Ok(out)
    }

    /// Loads `rwkv_vocab_v20230424.txt` (1-based IDs `1..=65529`) into exact `pad_to_vocab` (`65536`)
    /// `ARKTOK02` bytes (`id 0` and unused tail slots are empty so IDs match `emb.i8[65536, D]` 1-to-1!).
    pub fn build_bytes_from_rwkv_vocab_txt(path: &Path, pad_to_vocab: usize) -> Result<(Vec<u8>, usize), String> {
        let txt = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading RWKV vocab {}: {}", path.display(), e))?;
        let mut max_id = 0usize;
        let mut entries: Vec<(usize, Vec<u8>)> = Vec::with_capacity(65_536);

        for (lineno, raw_line) in txt.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let Some(sp1) = line.find(' ') else {
                return Err(format!("Vocab line {} missing first space", lineno + 1));
            };
            let Some(sp2) = line.rfind(' ') else {
                return Err(format!("Vocab line {} missing trailing space", lineno + 1));
            };
            if sp2 <= sp1 {
                return Err(format!("Vocab line {} malformed", lineno + 1));
            }
            let idx = line[..sp1]
                .parse::<usize>()
                .map_err(|e| format!("Vocab line {} bad id: {}", lineno + 1, e))?;
            let lit = &line[sp1 + 1..sp2];
            let exp_len = line[sp2 + 1..]
                .parse::<usize>()
                .map_err(|e| format!("Vocab line {} bad byte_len: {}", lineno + 1, e))?;
            let tok_bytes = Self::parse_rwkv_vocab_literal(lit)
                .map_err(|e| format!("Vocab line {}: {}", lineno + 1, e))?;
            if tok_bytes.len() != exp_len {
                return Err(format!(
                    "Vocab line {} (id={}) byte_len mismatch: decoded={} expected={} lit={}",
                    lineno + 1, idx, tok_bytes.len(), exp_len, lit
                ));
            }
            if idx > max_id {
                max_id = idx;
            }
            entries.push((idx, tok_bytes));
        }

        let vocab_size = (max_id + 1).max(pad_to_vocab);
        let mut vocab: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let parsed_count = entries.len();
        for (idx, tb) in entries {
            vocab[idx] = tb;
        }
        let raw_bin = Self::build_bytes_from_vocab(&vocab)?;
        Ok((raw_bin, parsed_count))
    }

    /// Appends an `ARKTOK02` payload + 24-byte trailing footer (`[off_u64][len_u64][b"ARKTOK02"]`) onto an `.arkpwr2` file.
    pub fn append_footer_to_arkpwr02(arkpwr_path: &Path, arktok_bytes: &[u8]) -> Result<u64, String> {
        let mut f = OpenOptions::new()
            .write(true)
            .append(true)
            .open(arkpwr_path)
            .map_err(|e| format!("Open {} for footer append failed: {}", arkpwr_path.display(), e))?;
        let off = f.metadata().map_err(|e| e.to_string())?.len();
        f.write_all(arktok_bytes).map_err(|e| e.to_string())?;
        f.write_all(&off.to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&(arktok_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(ARKTOK02_MAGIC).map_err(|e| e.to_string())?;
        f.sync_all().map_err(|e| e.to_string())?;
        Ok(off)
    }
}

pub fn cmd_pack_arktok(
    vocab_txt: &Path,
    out_arktok: &Path,
    append_to: Option<&Path>,
    pad_vocab: usize,
    want_json: bool,
) -> Result<(), String> {
    let (raw_bin, parsed_count) = ArkTok02::build_bytes_from_rwkv_vocab_txt(vocab_txt, pad_vocab)?;
    if let Some(parent) = out_arktok.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_arktok, &raw_bin)
        .map_err(|e| format!("Write {} failed: {}", out_arktok.display(), e))?;

    // Verify mmap reload + multilingual roundtrip right after packing.
    let tok = ArkTok02::open_mmap(out_arktok)?;
    let samples: &[&[u8]] = &[
        "Привет, мир! Проверка 65K ARKTOK02 (Q14.18, 0-MUL) 🚀🔥🧠✅".as_bytes(),
        b"fn pack_arktok(x: i32) -> i32 { if x == 0 { return 42; } x }\n    let s = 1;\n",
        "你好，世界！确定性分词器\t\r\n".as_bytes(),
        "Процедура РассчитатьИтог(Таб) Возврат 1; КонецПроцедуры".as_bytes(),
        b"raw\x00nul\x7F\xFE\xFFend",
    ];
    let mut tok_cnt = 0usize;
    for (si, &sp) in samples.iter().enumerate() {
        let ids = tok.encode(sp);
        if tok.decode_to_bytes(&ids) != sp {
            return Err(format!("Packed 65K ARKTOK02 roundtrip mismatch on sample {}", si));
        }
        tok_cnt += ids.len();
    }

    let appended_off = match append_to {
        Some(mp) => {
            let off = ArkTok02::append_footer_to_arkpwr02(mp, &raw_bin)?;
            let check = ArkTok02::open_from_arkpwr02_footer(mp)?
                .ok_or_else(|| "Footer verification failed after append".to_string())?;
            if check.payload_sha256 != tok.payload_sha256 {
                return Err("Appended footer SHA-256 mismatch".to_string());
            }
            Some(off)
        }
        None => None,
    };

    let js = format!(
        "{{\"status\":\"ok\",\"subcommand\":\"pack-arktok\",\"out\":\"{}\",\"bytes\":{},\"parsed_entries\":{},\"vocab_size\":{},\"n_nodes\":{},\"n_edges\":{},\"sample_tokens\":{},\"appended_offset\":{},\"sha256\":\"{}\"}}",
        json_escape(&out_arktok.display().to_string()),
        raw_bin.len(),
        parsed_count,
        tok.vocab_size,
        tok.n_nodes,
        tok.n_edges,
        tok_cnt,
        match appended_off { Some(v) => v.to_string(), None => "null".to_string() },
        tok.sha256_hex()
    );
    if want_json {
        println!("{}", js);
    } else {
        println!("{}", js);
    }
    Ok(())
}

/// Incremental RFC-3629 UTF-8 stream decoder holding incomplete 2..4 byte tails across token/SSE boundaries.
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::with_capacity(8) }
    }

    pub fn push_bytes(&mut self, chunk: &[u8]) -> String {
        if chunk.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(chunk);
        let mut out = String::with_capacity(self.pending.len());
        let mut pos = 0usize;
        while pos < self.pending.len() {
            match std::str::from_utf8(&self.pending[pos..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    pos = self.pending.len();
                    break;
                }
                Err(err) => {
                    let vup = err.valid_up_to();
                    if vup > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[pos..pos + vup]) {
                            out.push_str(prefix);
                        }
                        pos += vup;
                    }
                    if let Some(bad_len) = err.error_len() {
                        // Confirmed invalid sequence -> emit U+FFFD and advance.
                        out.push('\u{FFFD}');
                        pos += bad_len;
                    } else {
                        // Incomplete valid multi-byte UTF-8 tail -> hold until next chunk!
                        break;
                    }
                }
            }
        }
        if pos > 0 {
            self.pending.drain(..pos);
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// Self-test covering Russian UTF-8, English, Chinese, Emoji, Rust/C code, whitespace,
/// NUL bytes, invalid UTF-8 sequences, split multi-byte SSE chunks, and trailing footer discovery.
pub fn run_arktok02_selftest() -> Result<String, String> {
    let tok = ArkTok02::build_default_byte_plus_subwords(512)?;
    let samples: &[&[u8]] = &[
        "Привет, мир! Проверка детерминизма Q14.18 🚀🔥🧠✅".as_bytes(),
        b"fn verify_arkon(x: i32) -> i32 { if x == 0 { return 0; } x }\n    let y = 1;\n",
        "你好，世界！确定性模型\t  \r\n".as_bytes(),
        b"raw\x00nul\x01bytes\x7F\xFE\xFFend",
        b"",
    ];
    let mut total_tokens = 0usize;
    for (idx, &sample) in samples.iter().enumerate() {
        let ids = tok.encode(sample);
        let dec = tok.decode_to_bytes(&ids);
        if dec != sample {
            return Err(format!("ARKTOK02 roundtrip mismatch on sample {}", idx));
        }
        total_tokens += ids.len();
    }

    // Verify incremental `Utf8StreamDecoder` never emits spurious U+FFFD on split 2B/3B/4B UTF-8!
    let multi = "Детеминизм 🚀 你好 ✅";
    let mb = multi.as_bytes();
    let mut dec = Utf8StreamDecoder::new();
    let mut joined = String::new();
    for b in mb {
        joined.push_str(&dec.push_bytes(std::slice::from_ref(b)));
    }
    joined.push_str(&dec.flush());
    if joined != multi || joined.contains('\u{FFFD}') {
        return Err(format!("Utf8StreamDecoder split-byte failure: got {:?}", joined));
    }

    // Verify invalid byte emits U+FFFD without corrupting following valid UTF-8.
    let mut dec_bad = Utf8StreamDecoder::new();
    let bad_out = format!("{}{}", dec_bad.push_bytes(&[0xC3, 0x28, b'O', b'K']), dec_bad.flush());
    if bad_out != "\u{FFFD}(OK" {
        return Err(format!("Utf8StreamDecoder invalid-byte handling mismatch: {:?}", bad_out));
    }

    // Verify footer-appended `.arkpwr2` auto-discovery roundtrip in temp file
    let raw_tok = tok.to_bytes();
    let tmp = std::env::temp_dir().join(format!("arkond_arktok02_test_{}.arkpwr2", std::process::id()));
    let mut container = b"ARKPWR02_DUMMY_PAYLOAD_0123456789ABCDEF0123456789ABCDEF0123456789".to_vec();
    let off = container.len() as u64;
    container.extend_from_slice(&raw_tok);
    container.extend_from_slice(&off.to_le_bytes());
    container.extend_from_slice(&(raw_tok.len() as u64).to_le_bytes());
    container.extend_from_slice(ARKTOK02_MAGIC);
    std::fs::write(&tmp, &container).map_err(|e| e.to_string())?;
    let loaded = ArkTok02::open_from_arkpwr02_footer(&tmp);
    let _ = std::fs::remove_file(&tmp);
    let tok2 = loaded?.ok_or_else(|| "ARKTOK02 footer auto-discovery returned None".to_string())?;
    if tok2.payload_sha256 != tok.payload_sha256 {
        return Err("ARKTOK02 footer SHA-256 mismatch".to_string());
    }

    // Verify `encode` matches after mmap reload
    let ids_r = tok2.encode(samples[0]);
    if tok2.decode_to_bytes(&ids_r) != samples[0] {
        return Err("ARKTOK02 mmap reload roundtrip failed".to_string());
    }

    let js = format!(
        "{{\"status\":\"ok\",\"vocab_size\":{},\"n_nodes\":{},\"n_edges\":{},\"sample_tokens\":{},\"sha256\":\"{}\"}}",
        tok.vocab_size, tok.n_nodes, tok.n_edges, total_tokens, tok.sha256_hex()
    );
    Ok(js)
}
