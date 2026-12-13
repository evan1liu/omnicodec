/**
 * omni_container.js — Pure-JS `.omni` Binary Container Parser, IEEE CRC-32 Validator,
 * Image V3 Header Parser, and Audio/Video GOP Streaming Seeker.
 * Matches `omnicodec/container.py` and `runtime/rust_decoder/src/container.rs` byte-for-byte.
 */

import { decodeMsgPack, decompressZstd } from "./zstd_msgpack.js";

export { decodeMsgPack, decompressZstd };
export const OMNI_MAGIC = "OMNI";
export const OMNI_FORMAT_VERSION = 1;
export const DEFAULT_AUDIO_HOP_LENGTH = 512;

export const OmniRoute = Object.freeze({
  IMAGE_VECTOR: 10, IMAGE_DOCUMENT_UI: 11, IMAGE_PHOTO: 12, IMAGE_ILLUSTRATION: 13,
  AUDIO_SPEECH: 20, AUDIO_MUSIC: 21, AUDIO_AMBIENT_SFX: 22,
  VIDEO_TALKING_HEAD: 30, VIDEO_SCREEN: 31, VIDEO_GENERAL: 32, VIDEO_STATIC_CAM: 33,
});
export const ROUTE_NAMES = Object.freeze(Object.fromEntries(Object.entries(OmniRoute).map(([k, v]) => [v, k])));

export const ChunkType = Object.freeze({
  BASE_SCAFFOLD: 1, SEMANTIC_HINT: 2, ROI_PATCHES: 3, VECTOR_SVG: 4, AUDIO_TOKENS: 5,
  VIDEO_BASE_STREAM: 6, VIDEO_BG_IMAGE: 7, VIDEO_AUDIO_STREAM: 8, VIDEO_MASK_STREAM: 9,
  EXTRA_BLOB: 10, ALPHA_MASK: 11, LOSSLESS_PATCHES: 12, ICC_PROFILE: 13,
});
export const CHUNK_TYPE_NAMES = Object.freeze(Object.fromEntries(Object.entries(ChunkType).map(([k, v]) => [v, k])));
export const ChunkCompression = Object.freeze({ RAW: 0, ZSTD: 1 });

export const routeMediaType = (id) => (id >= 10 && id < 20 ? "image" : id >= 20 && id < 30 ? "audio" : id >= 30 && id < 40 ? "video" : "unknown");

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1;
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function crc32(bytes, start = 0, end = bytes.length) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export function parseV3BitstreamHeader(blob) {
  if (!blob || blob.length < 26 || blob[0] !== 0x4f || blob[1] !== 0x33) return null;
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const origH = dv.getUint16(2, false), origW = dv.getUint16(4, false);
  const [gainBytes, zBytes, yBytes, res8MaskBytes, res8Bytes] = [6, 10, 14, 18, 22].map((o) => dv.getUint32(o, false));
  const gainOffset = 26, zOffset = gainOffset + gainBytes, yOffset = zOffset + zBytes;
  const res8MaskOffset = yOffset + yBytes, res8Offset = res8MaskOffset + res8MaskBytes;
  if (res8Offset + res8Bytes > blob.length) return null;
  return {
    origH, origW,
    paddedH: origH + ((64 - (origH % 64)) % 64), paddedW: origW + ((64 - (origW % 64)) % 64),
    gainBytes, zBytes, yBytes, res8MaskBytes, res8Bytes,
    gainOffset, zOffset, yOffset, res8MaskOffset, res8Offset,
  };
}

function indexChunkedAudioStream(blob, baseOffset, channelStream, sampleRate, hopLength) {
  if (!blob || blob.length < 4) return [];
  const dv = new DataView(blob.buffer, blob.byteOffset, blob.byteLength);
  const nChunks = dv.getUint32(0, false), sr = Math.max(1, sampleRate || 44100), out = [];
  let off = 4, curFrame = 0;
  for (let i = 0; i < nChunks; i++) {
    if (off + 4 > blob.length) return [];
    const clen = dv.getUint32(off, false); off += 4;
    if (off + clen > blob.length || clen < 9) return [];
    const tFrames = dv.getUint32(off + 1, false), nextFrame = curFrame + tFrames;
    out.push({
      subIndex: i, channelStream, numCodebooks: blob[off], tFrames,
      ransSubchunkFrames: dv.getUint32(off + 5, false), startFrame: curFrame,
      startMs: Math.floor((curFrame * hopLength * 1000) / sr),
      endMs: Math.floor((nextFrame * hopLength * 1000) / sr),
      byteOffset: baseOffset + off, byteLen: clen,
    });
    curFrame = nextFrame; off += clen;
  }
  return off === blob.length ? out : [];
}

function indexVideoDcvcGops(blob, fps) {
  let rec;
  try { rec = decodeMsgPack(blob); } catch { return { encodedSize: null, gops: [] }; }
  const ew = Number(rec?.ew || 0), eh = Number(rec?.eh || 0);
  const encodedSize = ew > 0 && eh > 0 ? [ew, eh] : null;
  const rawGops = Array.isArray(rec?.gops) ? rec.gops : [], fpsSafe = fps > 0 ? fps : 24.0;
  let curFrame = 0;
  const gops = rawGops.map((g, gi) => {
    const chunkList = Array.isArray(g?.chunks) ? g.chunks : [];
    const dcvcChunkBytes = chunkList.map((c) => (c instanceof Uint8Array ? c.length : 0));
    const pFrames = Array.isArray(g?.valids) ? g.valids.reduce((a, v) => a + Number(v || 0), 0) : dcvcChunkBytes.length * 8;
    const frameCount = 1 + pFrames;
    const entry = {
      gopIndex: gi, startFrame: curFrame, frameCount,
      startMs: Math.round((curFrame * 1000) / fpsSafe),
      endMs: Math.round(((curFrame + frameCount) * 1000) / fpsSafe),
      iFrameBytes: g?.i_frame instanceof Uint8Array ? g.i_frame.length : 0,
      dcvcChunkCount: dcvcChunkBytes.length, dcvcChunkBytes,
      iFrameBlob: g?.i_frame instanceof Uint8Array ? g.i_frame : null,
      chunkBlobs: chunkList, resets: Array.isArray(g?.resets) ? g.resets : [], valids: Array.isArray(g?.valids) ? g.valids : [],
    };
    curFrame += frameCount;
    return entry;
  });
  return { encodedSize, gops };
}

export class OmniContainer {
  constructor(raw, version, flags, header, chunks, headerBytes, storedChunkSizes) {
    Object.assign(this, {
      raw, version, flags, header, chunks, headerBytes, storedChunkSizes,
      totalBytes: raw.length, imageV3: null, audioChunks: [], videoGops: [], videoEncodedSize: null,
    });
    this._buildModalityIndex();
  }

  get compressionRatio() {
    return this.header.original_size_bytes > 0 && this.totalBytes > 0
      ? Math.round((this.header.original_size_bytes / this.totalBytes) * 100) / 100
      : 0;
  }

  findChunkIndex(typeId) { return this.chunks.findIndex((c) => c.chunkType === typeId); }

  readChunk(index) {
    const e = this.chunks[index];
    if (!e) throw new RangeError(`Chunk index ${index} out of bounds (len=${this.chunks.length})`);
    const slice = this.raw.subarray(e.payloadOffset, e.payloadOffset + e.payloadLen);
    return e.compressed ? decompressZstd(slice) : slice;
  }

  getChunk(typeId) { const i = this.findChunkIndex(typeId); return i >= 0 ? this.readChunk(i) : null; }

  _buildModalityIndex() {
    const base = this.getChunk(ChunkType.BASE_SCAFFOLD);
    if (base) this.imageV3 = parseV3BitstreamHeader(base);
    if (this.header.media_type === "audio" && String(this.header.extra?.entropy_coder || "").endsWith("_rans")) {
      const blob = this.getChunk(ChunkType.AUDIO_TOKENS);
      if (blob) {
        const sr = this.header.sample_rate || 44100;
        if (this.header.extra?.stereo && Number.isFinite(this.header.extra?.mid_bytes)) {
          const mid = Number(this.header.extra.mid_bytes);
          if (mid <= blob.length) {
            this.audioChunks = [
              ...indexChunkedAudioStream(blob.subarray(0, mid), 0, "left", sr, DEFAULT_AUDIO_HOP_LENGTH),
              ...indexChunkedAudioStream(blob.subarray(mid), mid, "right", sr, DEFAULT_AUDIO_HOP_LENGTH),
            ];
          }
        } else {
          this.audioChunks = indexChunkedAudioStream(blob, 0, "mono", sr, DEFAULT_AUDIO_HOP_LENGTH);
        }
      }
    }
    if (this.header.media_type === "video" && this.header.extra?.codec === "omni_video_dcvc_uf") {
      const blob = this.getChunk(ChunkType.VIDEO_BASE_STREAM);
      if (blob) {
        const { encodedSize, gops } = indexVideoDcvcGops(blob, this.header.fps);
        this.videoEncodedSize = encodedSize; this.videoGops = gops;
      }
    }
  }

  seekMs(targetMs) {
    const t = Math.max(0, Math.floor(targetMs));
    if (this.header.media_type === "video" && this.videoGops.length > 0) {
      let chosen = this.videoGops[0];
      for (const g of this.videoGops) if (t >= g.startMs) chosen = g; else break;
      return {
        found: true, mediaType: "video", chunkIndex: Math.max(0, this.findChunkIndex(ChunkType.VIDEO_BASE_STREAM)),
        subIndex: chosen.gopIndex, startMs: chosen.startMs, endMs: chosen.endMs, frameIndex: chosen.startFrame,
        byteOffset: 0, byteLength: chosen.iFrameBytes + chosen.dcvcChunkBytes.reduce((a, b) => a + b, 0),
      };
    }
    if (this.header.media_type === "audio" && this.audioChunks.length > 0) {
      const primary = this.audioChunks.filter((c) => c.channelStream === "mono" || c.channelStream === "left");
      if (primary.length > 0) {
        let chosen = primary[0];
        for (const c of primary) if (t >= c.startMs) chosen = c; else break;
        return {
          found: true, mediaType: "audio", chunkIndex: Math.max(0, this.findChunkIndex(ChunkType.AUDIO_TOKENS)),
          subIndex: chosen.subIndex, startMs: chosen.startMs, endMs: chosen.endMs, frameIndex: chosen.startFrame,
          byteOffset: chosen.byteOffset, byteLength: chosen.byteLen,
        };
      }
    }
    const f = this.chunks[0];
    return f
      ? { found: true, mediaType: this.header.media_type, chunkIndex: 0, subIndex: 0, startMs: 0, endMs: Math.max(0, this.header.duration_ms || 0), frameIndex: 0, byteOffset: f.payloadOffset, byteLength: f.payloadLen }
      : { found: false, mediaType: this.header.media_type, chunkIndex: 0, subIndex: 0, startMs: 0, endMs: 0, frameIndex: 0, byteOffset: 0, byteLength: 0 };
  }
}

export function parseOmniContainer(buffer) {
  const raw = buffer instanceof Uint8Array ? buffer : ArrayBuffer.isView(buffer) ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength) : new Uint8Array(buffer);
  if (raw.length < 17) throw new Error("Invalid .omni file: too short (< 17 bytes)");
  const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]);
  if (magic !== OMNI_MAGIC) throw new Error(`Invalid .omni magic bytes: ${JSON.stringify(magic)}`);

  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const payloadEnd = raw.length - 4, expectedCrc = dv.getUint32(payloadEnd, false), actualCrc = crc32(raw, 0, payloadEnd);
  if (actualCrc !== expectedCrc) throw new Error(`Corrupted .omni file: CRC32 mismatch (0x${actualCrc.toString(16)} != 0x${expectedCrc.toString(16)})`);

  const version = raw[4], flags = raw[5], routeByte = raw[6];
  if (version !== OMNI_FORMAT_VERSION) throw new Error(`Unsupported .omni format version: ${version}`);
  const headerLen = dv.getUint32(7, false);
  let offset = 11;
  if (offset + headerLen + 2 > payloadEnd) throw new Error("Invalid .omni file: header exceeds bounds");
  const hDict = decodeMsgPack(decompressZstd(raw.subarray(offset, offset + headerLen)));
  offset += headerLen;

  const routeId = Number(hDict.route ?? routeByte);
  const header = {
    route: routeId, route_name: String(hDict.route_name ?? ROUTE_NAMES[routeId] ?? "UNKNOWN"),
    media_type: String(hDict.media_type ?? routeMediaType(routeId)),
    quality: Number(hDict.quality ?? 50), width: Number(hDict.w ?? 0), height: Number(hDict.h ?? 0),
    fps: Number(hDict.fps ?? 0), sample_rate: Number(hDict.sr ?? 0), channels: Number(hDict.ch ?? 0),
    duration_ms: Number(hDict.dur ?? 0), original_size_bytes: Number(hDict.orig_sz ?? 0),
    original_format: String(hDict.orig_fmt ?? ""), model_id: String(hDict.model ?? ""), extra: hDict.extra ?? {},
  };

  const numChunks = dv.getUint16(offset, false); offset += 2;
  const headerBytes = offset, storedChunkSizes = { HEADER: headerBytes }, chunks = [];
  for (let i = 0; i < numChunks; i++) {
    if (offset + 6 > payloadEnd) throw new Error(`Truncated chunk ${i} header`);
    const chunkType = raw[offset], compFlag = raw[offset + 1], payloadLen = dv.getUint32(offset + 2, false);
    offset += 6;
    if (offset + payloadLen > payloadEnd) throw new Error(`Chunk ${i} payload exceeds bounds`);
    const chunkTypeName = CHUNK_TYPE_NAMES[chunkType] ?? `CHUNK_${chunkType}`;
    chunks.push({ index: i, chunkType, chunkTypeName, compressed: compFlag === ChunkCompression.ZSTD, payloadOffset: offset, payloadLen });
    storedChunkSizes[chunkTypeName] = (storedChunkSizes[chunkTypeName] || 0) + payloadLen + 6;
    offset += payloadLen;
  }
  return new OmniContainer(raw, version, flags, header, chunks, headerBytes, storedChunkSizes);
}
