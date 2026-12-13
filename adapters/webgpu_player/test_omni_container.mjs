/**
 * test_omni_container.mjs — Node.js unit test suite verifying Pure 2026 V4 WebGPU Runtime:
 *   1. IEEE CRC-32 bit-exactness
 *   2. Pure-JS RFC 8878 Zstandard decompression (Raw, RLE, 1-stream & 4-stream Huffman + FSE)
 *   3. Pure-JS MessagePack decoding across all primitive & nested types
 *   4. `.omni` binary container parsing, CRC corruption rejection, OmniImage-V4 (`OMV4`) header,
 *      OmniAudio-V4 (`OA4\x01`, 48 kHz Stereo MOSS-v2) window seeking & 10-bit unpacking,
 *      and OmniVideo-V4 (`DCVC-UF HT-L` v2 zero-drift chunks) GOP seeking.
 */

import test from "node:test";
import assert from "node:assert/strict";
import zlib from "node:zlib";

import {
  AUDIO_V4_SAMPLE_RATE,
  ChunkCompression,
  ChunkType,
  OmniRoute,
  VIDEO_V2_ZERO_DRIFT_FLAG,
  crc32,
  decompressZstd,
  parseAudioV4Stream,
  parseOmniContainer,
  parseV4BitstreamHeader,
  parseVideoChunkV2Header,
} from "./omni_container.js";
import { V4_DECODER_MODELS, unpackAudioV410BitCodes } from "./omni_webgpu_player.js";

test("IEEE CRC-32 matches standard RFC check value", () => {
  const bytes = new TextEncoder().encode("123456789");
  assert.equal(crc32(bytes), 0xcbf43926);
});

test("Pure-JS RFC 8878 Zstd decompressor matches native Node zlib.zstdCompressSync across small, medium, and large payloads", () => {
  const cases = [
    new Uint8Array(0),
    new TextEncoder().encode("short omni v4 header"),
    new Uint8Array(4096).fill(0x42),
    new TextEncoder().encode(
      JSON.stringify({
        route: 12,
        media_type: "image",
        route_name: "IMAGE_PHOTO",
        quality: 50,
        w: 1920,
        h: 1080,
        model: "omni-image-v4-dcvc-uf-qwen4-rans",
        extra: { tags: Array.from({ length: 40 }, (_, i) => `layer_${i}_metadata_entry`) },
      })
    ),
    (() => {
      const out = new Uint8Array(48 * 1024);
      const phrase = new TextEncoder().encode("OmniCodec-V4-Unified-Neural-Media-Codec-Zstd-RFC8878-Test-");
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

test("OmniImage-V4 ('OMV4', DCVC-UF-Intra) .omni container parsing + CRC rejection", () => {
  // 27-byte OMV4 header (>4sBHHBBIIII) + gain(4) + z(8) + y(12) + res8(6)
  const v4 = new Uint8Array(27 + 4 + 8 + 12 + 6);
  v4.set(new TextEncoder().encode("OMV4"), 0);
  v4[4] = 1; // FORMAT_V4
  const dv = new DataView(v4.buffer);
  dv.setUint16(5, 113, false); // origH
  dv.setUint16(7, 67, false);  // origW
  v4[9] = 38;                  // QP
  v4[10] = 0x01;               // has_res8 = true, uniform_gain = false
  dv.setUint32(11, 4, false);  // gain_bytes
  dv.setUint32(15, 8, false);  // z_bytes
  dv.setUint32(19, 12, false); // y_bytes
  dv.setUint32(23, 6, false);  // res8_bytes

  const parsedV4 = parseV4BitstreamHeader(v4);
  assert.equal(parsedV4.origH, 113);
  assert.equal(parsedV4.origW, 67);
  assert.equal(parsedV4.paddedH, 128);
  assert.equal(parsedV4.paddedW, 128);
  assert.equal(parsedV4.qp, 38);
  assert.equal(parsedV4.hasRes8, true);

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
      model: "omni-image-v4-dcvc-uf-qwen4-rans",
      extra: { pure_neural_v4: true, codec: "omni_image_v4_dcvc_uf_intra" },
    },
    [{ type: ChunkType.BASE_SCAFFOLD, data: v4, compress: false }]
  );

  const container = parseOmniContainer(rawOmni);
  assert.equal(container.header.width, 67);
  assert.equal(container.header.height, 113);
  assert.equal(container.imageV4.origW, 67);
  assert.equal(container.imageV4.qp, 38);
  assert.deepEqual(container.readChunk(0), v4);

  const bad = rawOmni.slice();
  bad[15] ^= 0x01;
  assert.throws(() => parseOmniContainer(bad), /CRC32 mismatch/);
});

test("OmniAudio-V4 ('OA4\\x01', 48 kHz Stereo MOSS-v2) parsing, seeking, and 10-bit token unpacking", () => {
  // 20-byte OA4\x01 header (>4sBBHIfI) + 3 predictor rANS windows (128 frames each @ 12.5 Hz = 10.24s/window)
  const chunkLen = 24;
  const oa4 = new Uint8Array(20 + 2 + 3 * (4 + chunkLen));
  oa4.set([0x4f, 0x41, 0x34, 0x01], 0);
  oa4[4] = 32; // 32-layer RLFQ
  oa4[5] = 1;  // coded_with_predictor = true
  const dv = new DataView(oa4.buffer);
  dv.setUint16(6, 128, false);            // window_frames
  dv.setUint32(8, 350, false);            // total_frames_12_5hz (28.0s)
  dv.setFloat32(12, 1.0, false);          // headroom scale
  dv.setUint32(16, 48000 * 28, false);    // orig_samples_48k
  dv.setUint16(20, 3, false);             // n_chunks
  let off = 22;
  for (let ci = 0; ci < 3; ci++) {
    dv.setUint32(off, chunkLen, false);
    off += 4;
    oa4.fill(ci + 1, off, off + chunkLen);
    off += chunkLen;
  }

  const parsed = parseAudioV4Stream(oa4);
  assert.equal(parsed.header.sampleRate, AUDIO_V4_SAMPLE_RATE);
  assert.equal(parsed.header.channels, 2);
  assert.equal(parsed.header.nCodebooks, 32);
  assert.equal(parsed.chunks.length, 3);

  const rawOmni = buildTestOmni(
    {
      route: OmniRoute.AUDIO_MUSIC,
      media_type: "audio",
      route_name: "AUDIO_MUSIC",
      quality: 55,
      w: 0,
      h: 0,
      fps: 0,
      sr: 48000,
      ch: 2,
      dur: 28000,
      orig_sz: 48000 * 28 * 4,
      orig_fmt: ".wav",
      model: "omni-audio-v4-moss-v2-predictor-rans",
      extra: { codec: "omni_audio_v4_moss_v2", n_q: 32 },
    },
    [{ type: ChunkType.AUDIO_TOKENS, data: oa4, compress: false }]
  );

  const c = parseOmniContainer(rawOmni);
  assert.equal(c.audioV4.sampleRate, 48000);
  assert.equal(c.audioChunks.length, 3);
  assert.equal(c.seekMs(0).subIndex, 0);
  assert.equal(c.seekMs(12500).subIndex, 1);
  assert.equal(c.seekMs(24000).subIndex, 2);

  // Verify 10-bit packing round-trip for 4 tokens: [513, 1023, 7, 256]
  const p40 = 513n | (1023n << 10n) | (7n << 20n) | (256n << 30n);
  const packed = Uint8Array.from([0, 8, 16, 24, 32].map((s) => Number((p40 >> BigInt(s)) & 0xffn)));
  assert.deepEqual(Array.from(unpackAudioV410BitCodes(packed, 2, 2)), [513, 1023, 7, 256]);
  assert.equal(V4_DECODER_MODELS.AUDIO_V4_PREDICTOR, "audio_v4_predictor");
});

test("OmniVideo-V4 (DCVC-UF HT-L + v2 zero-drift chunks) multi-GOP parsing and GOP seeking", () => {
  const makeV2Chunk = (qp) => {
    const ch = new Uint8Array(13 + 8 + 12);
    const dv = new DataView(ch.buffer);
    dv.setUint16(0, 192, false);
    dv.setUint16(2, 320, false);
    ch[4] = qp | VIDEO_V2_ZERO_DRIFT_FLAG;
    dv.setUint32(5, 8, false);
    dv.setUint32(9, 12, false);
    return ch;
  };
  const chHdr = parseVideoChunkV2Header(makeV2Chunk(46));
  assert.equal(chHdr.isV2ZeroDrift, true);
  assert.equal(chHdr.qp, 46);

  const videoPayload = encodeMsgPackMap({
    ew: 320,
    eh: 192,
    qp: 46,
    gops: [
      { i_frame: new Uint8Array(64), chunks: [makeV2Chunk(46), makeV2Chunk(46), makeV2Chunk(46)], resets: [false, false, false], valids: [8, 8, 8] },
      { i_frame: new Uint8Array(70), chunks: [makeV2Chunk(46), makeV2Chunk(46), makeV2Chunk(46)], resets: [false, false, false], valids: [8, 8, 8] },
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
      model: "omni-video-dcvc-uf-htl+omni-image-v4+omni-audio-v4",
      extra: { codec: "omni_video_dcvc_uf", model_structure: "htl" },
    },
    [{ type: ChunkType.VIDEO_BASE_STREAM, data: videoPayload, compress: false }]
  );

  const c = parseOmniContainer(rawOmni);
  assert.equal(c.videoGops.length, 2);
  assert.equal(c.videoGops[0].v2ZeroDriftChunks, 3);
  assert.deepEqual(c.videoEncodedSize, [320, 192]);
  const s0 = c.seekMs(400);
  assert.equal(s0.subIndex, 0);
  assert.equal(s0.frameIndex, 0);
  const s1 = c.seekMs(1200);
  assert.equal(s1.subIndex, 1);
  assert.equal(s1.frameIndex, 25);

  const hdrOmni = buildTestOmni(
    { route: OmniRoute.VIDEO_GENERAL, media_type: "video", route_name: "VIDEO_GENERAL", quality: 50, w: 320, h: 192, fps: 30, sr: 0, ch: 0, dur: 1000, orig_sz: 1000, orig_fmt: ".mov", model: "omni-video-dcvc-uf-htl", extra: {} },
    [{ type: ChunkType.VIDEO_HDR_METADATA, data: new Uint8Array([1, 2, 3]), compress: false }]
  );
  assert.equal(parseOmniContainer(hdrOmni).findChunkIndex(ChunkType.VIDEO_HDR_METADATA), 0);
});
