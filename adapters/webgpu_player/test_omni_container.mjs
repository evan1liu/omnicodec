/**
 * test_omni_container.mjs — Node.js unit test suite verifying:
 *   1. IEEE CRC-32 bit-exactness
 *   2. Pure-JS RFC 8878 Zstandard decompression (Raw, RLE, 1-stream & 4-stream Huffman + FSE)
 *   3. Pure-JS MessagePack decoding across all primitive & nested types
 *   4. `.omni` binary container parsing, CRC corruption rejection, Image V3 header,
 *      Audio rANS chunk seeking, and Video DCVC-UF GOP seeking.
 */

import test from "node:test";
import assert from "node:assert/strict";
import zlib from "node:zlib";

import {
  ChunkCompression,
  ChunkType,
  OmniRoute,
  crc32,
  decodeMsgPack,
  decompressZstd,
  parseOmniContainer,
  parseV3BitstreamHeader,
} from "./omni_container.js";

test("IEEE CRC-32 matches standard RFC check value", () => {
  const bytes = new TextEncoder().encode("123456789");
  assert.equal(crc32(bytes), 0xcbf43926);
});

test("Pure-JS RFC 8878 Zstd decompressor matches native Node zlib.zstdCompressSync across small, medium, and large payloads", () => {
  const cases = [
    new Uint8Array(0),
    new TextEncoder().encode("short omni header"),
    new Uint8Array(4096).fill(0x42), // RLE block
    new TextEncoder().encode(
      JSON.stringify({
        route: 12,
        media_type: "image",
        route_name: "IMAGE_PHOTO",
        quality: 50,
        w: 1920,
        h: 1080,
        model: "omni-image-v3-dual-system-rans",
        extra: { tags: Array.from({ length: 40 }, (_, i) => `layer_${i}_metadata_entry`) },
      })
    ),
    // Large structured payload triggering 4-stream Huffman + multi-sequence FSE + repeat offsets
    (() => {
      const out = new Uint8Array(48 * 1024);
      const phrase = new TextEncoder().encode("OmniCodec-Unified-Neural-Media-Codec-Zstd-RFC8878-Test-");
      let seed = 0x12345678;
      for (let i = 0; i < out.length; i++) {
        if ((i % 97) < phrase.length) {
          out[i] = phrase[i % 97];
        } else {
          seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
          out[i] = (seed >>> 24) & 0x3f;
        }
      }
      return out;
    })(),
  ];

  for (const original of cases) {
    const compressed = zlib.zstdCompressSync(original);
    const decompressed = decompressZstd(new Uint8Array(compressed));
    assert.deepEqual(decompressed, original);
  }
});

// Minimal MessagePack encoder helper for self-contained Node tests
function encodeMsgPackMap(entries) {
  const parts = [];
  const pushU8 = (v) => parts.push(Uint8Array.of(v & 0xff));
  const pushStr = (s) => {
    const b = new TextEncoder().encode(s);
    if (b.length < 32) pushU8(0xa0 | b.length);
    else { pushU8(0xd9); pushU8(b.length); }
    parts.push(b);
  };
  const pushVal = (v) => {
    if (v === null) { pushU8(0xc0); return; }
    if (typeof v === "boolean") { pushU8(v ? 0xc3 : 0xc2); return; }
    if (typeof v === "number") {
      if (Number.isInteger(v) && v >= 0 && v <= 127) { pushU8(v); return; }
      if (Number.isInteger(v) && v >= 0 && v <= 0xffff) {
        const b = new Uint8Array(3); b[0] = 0xcd; new DataView(b.buffer).setUint16(1, v, false); parts.push(b); return;
      }
      const b = new Uint8Array(9); b[0] = 0xcb; new DataView(b.buffer).setFloat64(1, v, false); parts.push(b); return;
    }
    if (typeof v === "string") { pushStr(v); return; }
    if (v instanceof Uint8Array) {
      const b = new Uint8Array(3); b[0] = 0xc5; new DataView(b.buffer).setUint16(1, v.length, false);
      parts.push(b, v); return;
    }
    if (Array.isArray(v)) {
      pushU8(0x90 | v.length);
      for (const item of v) pushVal(item);
      return;
    }
    if (typeof v === "object") {
      const kvs = Object.entries(v);
      pushU8(0x80 | kvs.length);
      for (const [k, val] of kvs) { pushStr(k); pushVal(val); }
    }
  };
  pushVal(entries);
  const total = parts.reduce((a, b) => a + b.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

function buildTestOmni(headerObj, chunkList) {
  const hdrZstd = new Uint8Array(zlib.zstdCompressSync(encodeMsgPackMap(headerObj)));
  const bodyParts = [];
  const head = new Uint8Array(11);
  head.set(new TextEncoder().encode("OMNI"), 0);
  head[4] = 1;
  head[5] = 0;
  head[6] = headerObj.route;
  new DataView(head.buffer).setUint32(7, hdrZstd.length, false);
  bodyParts.push(head, hdrZstd);

  const nBuf = new Uint8Array(2);
  new DataView(nBuf.buffer).setUint16(0, chunkList.length, false);
  bodyParts.push(nBuf);

  for (const ch of chunkList) {
    const payload = ch.compress ? new Uint8Array(zlib.zstdCompressSync(ch.data)) : ch.data;
    const chHdr = new Uint8Array(6);
    chHdr[0] = ch.type;
    chHdr[1] = ch.compress ? ChunkCompression.ZSTD : ChunkCompression.RAW;
    new DataView(chHdr.buffer).setUint32(2, payload.length, false);
    bodyParts.push(chHdr, payload);
  }

  const preLen = bodyParts.reduce((a, b) => a + b.length, 0);
  const full = new Uint8Array(preLen + 4);
  let off = 0;
  for (const p of bodyParts) { full.set(p, off); off += p.length; }
  new DataView(full.buffer).setUint32(preLen, crc32(full, 0, preLen), false);
  return full;
}

test("MessagePack decoder & Image V3 .omni container parsing + CRC rejection", () => {
  // Build synthetic OmniImage-V3 ('O3') bitstream header + payload
  const v3 = new Uint8Array(26 + 4 + 8 + 12 + 1 + 0);
  v3[0] = 0x4f; v3[1] = 0x33; // "O3"
  const dv = new DataView(v3.buffer);
  dv.setUint16(2, 113, false);
  dv.setUint16(4, 67, false);
  dv.setUint32(6, 4, false);
  dv.setUint32(10, 8, false);
  dv.setUint32(14, 12, false);
  dv.setUint32(18, 1, false);
  dv.setUint32(22, 0, false);

  const parsedV3 = parseV3BitstreamHeader(v3);
  assert.equal(parsedV3.origH, 113);
  assert.equal(parsedV3.origW, 67);
  assert.equal(parsedV3.paddedH, 128);
  assert.equal(parsedV3.paddedW, 128);

  const rawOmni = buildTestOmni(
    {
      route: OmniRoute.IMAGE_PHOTO,
      media_type: "image",
      route_name: "IMAGE_PHOTO",
      quality: 50,
      w: 67,
      h: 113,
      fps: 0,
      sr: 0,
      ch: 0,
      dur: 0,
      orig_sz: 50000,
      orig_fmt: ".png",
      model: "omni-image-v3-dual-system-rans",
      extra: { pure_neural_v3: true },
    },
    [{ type: ChunkType.BASE_SCAFFOLD, data: v3, compress: false }]
  );

  const container = parseOmniContainer(rawOmni);
  assert.equal(container.header.width, 67);
  assert.equal(container.header.height, 113);
  assert.equal(container.imageV3.origW, 67);
  assert.deepEqual(container.readChunk(0), v3);

  // Flip 1 bit -> CRC mismatch MUST throw
  const bad = rawOmni.slice();
  bad[15] ^= 0x01;
  assert.throws(() => parseOmniContainer(bad), /CRC32 mismatch/);
});

test("Audio rANS chunked container parsing and timestamp seeking", () => {
  // Build 3 audio chunks of 861 frames each (~10 seconds per chunk at 44100 Hz, hop=512)
  const chunkParts = [];
  const header4 = new Uint8Array(4);
  new DataView(header4.buffer).setUint32(0, 3, false);
  chunkParts.push(header4);
  for (let i = 0; i < 3; i++) {
    const sub = new Uint8Array(9 + 16);
    sub[0] = 18; // num_q
    const sdv = new DataView(sub.buffer);
    sdv.setUint32(1, 861, false); // t_total frames (~9996 ms)
    sdv.setUint32(5, 512, false); // chunk_frames
    const lenBuf = new Uint8Array(4);
    new DataView(lenBuf.buffer).setUint32(0, sub.length, false);
    chunkParts.push(lenBuf, sub);
  }
  const totalLen = chunkParts.reduce((a, b) => a + b.length, 0);
  const audioBlob = new Uint8Array(totalLen);
  let off = 0;
  for (const p of chunkParts) { audioBlob.set(p, off); off += p.length; }

  const rawOmni = buildTestOmni(
    {
      route: OmniRoute.AUDIO_MUSIC,
      media_type: "audio",
      route_name: "AUDIO_MUSIC",
      quality: 50,
      w: 0,
      h: 0,
      fps: 0,
      sr: 44100,
      ch: 1,
      dur: 30000,
      orig_sz: 2646000,
      orig_fmt: ".wav",
      model: "descript/dac_44khz+OmniAudioPrior-rANS",
      extra: { entropy_coder: "omni_audio_v2_rans", stereo: false },
    },
    [{ type: ChunkType.AUDIO_TOKENS, data: audioBlob, compress: false }]
  );

  const c = parseOmniContainer(rawOmni);
  assert.equal(c.audioChunks.length, 3);
  assert.equal(c.seekMs(0).subIndex, 0);
  assert.equal(c.seekMs(12500).subIndex, 1);
  assert.equal(c.seekMs(25000).subIndex, 2);
});

test("Video DCVC-UF multi-GOP container parsing and GOP seeking", () => {
  // 2 GOPs at 25 fps, each 1 I-frame + 3 chunks * 8 P-frames = 25 frames = 1000 ms/GOP
  const videoPayload = encodeMsgPackMap({
    ew: 320,
    eh: 192,
    gops: [
      { i_frame: new Uint8Array(64), chunks: [new Uint8Array(32), new Uint8Array(30), new Uint8Array(28)], resets: [false, false, false], valids: [8, 8, 8] },
      { i_frame: new Uint8Array(70), chunks: [new Uint8Array(35), new Uint8Array(31), new Uint8Array(29)], resets: [false, false, false], valids: [8, 8, 8] },
    ],
  });

  const rawOmni = buildTestOmni(
    {
      route: OmniRoute.VIDEO_GENERAL,
      media_type: "video",
      route_name: "VIDEO_GENERAL",
      quality: 50,
      w: 320,
      h: 192,
      fps: 25,
      sr: 0,
      ch: 0,
      dur: 2000,
      orig_sz: 900000,
      orig_fmt: ".mp4",
      model: "omni-video-dcvc-uf",
      extra: { codec: "omni_video_dcvc_uf" },
    },
    [{ type: ChunkType.VIDEO_BASE_STREAM, data: videoPayload, compress: false }]
  );

  const c = parseOmniContainer(rawOmni);
  assert.equal(c.videoGops.length, 2);
  assert.deepEqual(c.videoEncodedSize, [320, 192]);
  const s0 = c.seekMs(400);
  assert.equal(s0.subIndex, 0);
  assert.equal(s0.frameIndex, 0);
  const s1 = c.seekMs(1200);
  assert.equal(s1.subIndex, 1);
  assert.equal(s1.frameIndex, 25);
});
