// SPDX-License-Identifier: Apache-2.0
/**
 * ARKBSH01 Zero-Dependency Browser / Web-Standard Decoder
 * (`tpu_pallas_wkv7/arkbsh01_browser_decoder.mjs`).
 *
 * Uses ONLY Web-standard APIs (`DataView`, `DecompressionStream('gzip')`,
 * `crypto.subtle`, `fetch` with HTTP `Range:` headers) — works identically in
 * modern browsers (`a-rk-on.github.io`) and Node.js 22+/26 without any PNG/zlib
 * JS decoder library.
 */

export const ARKBSH_MAGIC = "ARKBSH01";
export const ARKBSH_HEADER_BYTES = 64;
export const ARKBSH_INDEX_ENTRY_BYTES = 24;

export const CODEC_RAW = 0;
export const CODEC_GZIP = 1;
export const CODEC_ZSTD = 2;

export const FLAG_NONE = 0;
export const FLAG_BYTE_SHUFFLE = 1;
export const FLAG_BF16_EXP_SPLIT = 2;

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32(bytes) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  }
  return (c ^ 0xFFFFFFFF) >>> 0;
}

export function bytesToHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

export function parseHeader(buffer) {
  if (buffer.byteLength < ARKBSH_HEADER_BYTES) {
    throw new Error(`ARKBSH01 header too short: ${buffer.byteLength}`);
  }
  const u8 = new Uint8Array(buffer, 0, ARKBSH_HEADER_BYTES);
  const magic = String.fromCharCode(...u8.slice(0, 8));
  if (magic !== ARKBSH_MAGIC) {
    throw new Error(`Invalid ARKBSH01 magic: ${JSON.stringify(magic)}`);
  }
  const dv = new DataView(u8.buffer, u8.byteOffset, ARKBSH_HEADER_BYTES);
  const version = dv.getUint16(8, true);
  if (version !== 1) {
    throw new Error(`Unsupported ARKBSH01 version: ${version}`);
  }
  const codec = dv.getUint8(10);
  const flags = dv.getUint8(11);
  const elemSize = dv.getUint8(12);
  const chunkBytes = dv.getUint32(16, true);
  const totalRawBytes = Number(dv.getBigUint64(20, true));
  const numChunks = dv.getUint32(28, true);
  const rawSha256 = bytesToHex(u8.slice(32, 64));
  return {
    version,
    codec,
    flags,
    elemSize,
    chunkBytes,
    totalRawBytes,
    numChunks,
    rawSha256,
    indexBytes: numChunks * ARKBSH_INDEX_ENTRY_BYTES,
    dataOffset: ARKBSH_HEADER_BYTES + numChunks * ARKBSH_INDEX_ENTRY_BYTES,
  };
}

export function parseIndexEntry(indexBytes, chunkIndex) {
  const off = chunkIndex * ARKBSH_INDEX_ENTRY_BYTES;
  const dv = new DataView(indexBytes.buffer, indexBytes.byteOffset + off, ARKBSH_INDEX_ENTRY_BYTES);
  return {
    compOffset: Number(dv.getBigUint64(0, true)),
    compLen: dv.getUint32(8, true),
    rawLen: dv.getUint32(12, true),
    crc32Raw: dv.getUint32(16, true),
    chunkCodec: dv.getUint8(20),
    chunkFlags: dv.getUint8(21),
  };
}

export function byteUnshuffle(src, elemSize) {
  const n = src.length;
  if (elemSize <= 1 || n < elemSize) return src.slice();
  const nElems = Math.floor(n / elemSize);
  const nFull = nElems * elemSize;
  const dst = new Uint8Array(n);
  for (let p = 0; p < elemSize; p++) {
    const planeOff = p * nElems;
    for (let i = 0; i < nElems; i++) {
      dst[i * elemSize + p] = src[planeOff + i];
    }
  }
  for (let i = nFull; i < n; i++) dst[i] = src[i];
  return dst;
}

export function bf16ExpUnsplit(src) {
  const n = src.length;
  if (n < 2) return src.slice();
  const nElems = Math.floor(n / 2);
  const nFull = nElems * 2;
  const dst = new Uint8Array(n);
  for (let i = 0; i < nElems; i++) {
    const exp = src[i];
    const sm = src[nElems + i];
    const sign = (sm >>> 7) & 1;
    const mant = sm & 0x7F;
    const u = ((sign << 15) | (exp << 7) | mant) & 0xFFFF;
    dst[i * 2] = u & 0xFF;
    dst[i * 2 + 1] = (u >>> 8) & 0xFF;
  }
  for (let i = nFull; i < n; i++) dst[i] = src[i];
  return dst;
}

async function gunzipNative(bytes) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream('gzip') is unavailable in this runtime");
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const ab = await new Response(stream).arrayBuffer();
  return new Uint8Array(ab);
}

export async function decodeChunk(compBytes, entry, elemSize, verifyCrc = true) {
  if (compBytes.length !== entry.compLen) {
    throw new Error(`Chunk length mismatch: ${compBytes.length} != ${entry.compLen}`);
  }
  let transformed;
  if (entry.chunkCodec === CODEC_RAW) {
    transformed = compBytes;
  } else if (entry.chunkCodec === CODEC_GZIP) {
    transformed = await gunzipNative(compBytes);
  } else {
    throw new Error(`Codec ${entry.chunkCodec} is not supported by the browser gzip decoder`);
  }
  if (transformed.length !== entry.rawLen) {
    throw new Error(`Decompressed length mismatch: ${transformed.length} != ${entry.rawLen}`);
  }
  let raw;
  if (entry.chunkFlags === FLAG_BF16_EXP_SPLIT) {
    raw = bf16ExpUnsplit(transformed);
  } else if (entry.chunkFlags === FLAG_BYTE_SHUFFLE) {
    raw = byteUnshuffle(transformed, elemSize);
  } else if (entry.chunkFlags === FLAG_NONE) {
    raw = transformed.slice();
  } else {
    throw new Error(`Unsupported chunk flags: ${entry.chunkFlags}`);
  }
  if (verifyCrc) {
    const got = crc32(raw);
    if (got !== entry.crc32Raw) {
      throw new Error(`Chunk CRC32 mismatch: ${got.toString(16)} != ${entry.crc32Raw.toString(16)}`);
    }
  }
  return raw;
}

export async function decodeArkbsh01Buffer(arrayBuffer, verifySha256 = true) {
  const header = parseHeader(arrayBuffer);
  const indexBytes = new Uint8Array(arrayBuffer, ARKBSH_HEADER_BYTES, header.indexBytes);
  const full = new Uint8Array(arrayBuffer);
  const out = new Uint8Array(header.totalRawBytes);
  let writePos = 0;
  for (let i = 0; i < header.numChunks; i++) {
    const entry = parseIndexEntry(indexBytes, i);
    const comp = full.subarray(entry.compOffset, entry.compOffset + entry.compLen);
    const raw = await decodeChunk(comp, entry, header.elemSize, true);
    out.set(raw, writePos);
    writePos += raw.length;
  }
  if (verifySha256 && globalThis.crypto?.subtle) {
    const digest = new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", out));
    const hex = bytesToHex(digest);
    if (hex !== header.rawSha256) {
      throw new Error(`SHA-256 mismatch: ${hex} != ${header.rawSha256}`);
    }
  }
  return { header, bytes: out };
}

export async function fetchArkbsh01Chunk(url, chunkIndex) {
  const hdrResp = await fetch(url, { headers: { Range: `bytes=0-${ARKBSH_HEADER_BYTES - 1}` } });
  if (!hdrResp.ok && hdrResp.status !== 206) {
    throw new Error(`Header Range fetch failed: HTTP ${hdrResp.status}`);
  }
  const header = parseHeader(await hdrResp.arrayBuffer());
  if (chunkIndex < 0 || chunkIndex >= header.numChunks) {
    throw new RangeError(`chunkIndex ${chunkIndex} out of [0, ${header.numChunks})`);
  }
  const entryStart = ARKBSH_HEADER_BYTES + chunkIndex * ARKBSH_INDEX_ENTRY_BYTES;
  const idxResp = await fetch(url, {
    headers: { Range: `bytes=${entryStart}-${entryStart + ARKBSH_INDEX_ENTRY_BYTES - 1}` },
  });
  if (!idxResp.ok && idxResp.status !== 206) {
    throw new Error(`Index Range fetch failed: HTTP ${idxResp.status}`);
  }
  const entry = parseIndexEntry(new Uint8Array(await idxResp.arrayBuffer()), 0);
  const chunkResp = await fetch(url, {
    headers: { Range: `bytes=${entry.compOffset}-${entry.compOffset + entry.compLen - 1}` },
  });
  if (!chunkResp.ok && chunkResp.status !== 206) {
    throw new Error(`Chunk Range fetch failed: HTTP ${chunkResp.status}`);
  }
  const compBytes = new Uint8Array(await chunkResp.arrayBuffer());
  const raw = await decodeChunk(compBytes, entry, header.elemSize, true);
  return { header, entry, bytes: raw };
}
