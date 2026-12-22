/**
 * test_omni_container.mjs — Node.js unit tests for pure-JS IEEE CRC-32, RFC 8878 Zstd,
 * `.omni` v1 container parsing (`web_player/omni_parser.js`), and 2026 production payload headers.
 */

import test from "node:test";
import assert from "node:assert/strict";
import zlib from "node:zlib";

import {
  ChunkCompression,
  ChunkType,
  OmniRoute,
  crc32,
  decompressZstd,
  parseOav7Header,
  parseOi5pHeader,
  parseOmniContainer,
} from "./omni_container.js";
import { V4_DECODER_MODELS, unpackAudioV410BitCodes } from "./omni_webgpu_player.js";

test("IEEE CRC-32 matches standard RFC check value", () => {
  assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926);
});

test("Pure-JS RFC 8878 Zstd matches Node zlib.zstdCompressSync across small, RLE, and 48 KB payloads", () => {
  const big = new Uint8Array(48 * 1024);
  const phrase = new TextEncoder().encode("OmniCodec-2026-Zstd-RFC8878-Parity-");
  let seed = 0x12345678;
  for (let i = 0; i < big.length; i++) {
    if ((i % 97) < phrase.length) big[i] = phrase[i % phrase.length];
    else { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; big[i] = (seed >>> 24) & 0x3f; }
  }
  for (const original of [new Uint8Array(0), new TextEncoder().encode("short omni header"), new Uint8Array(4096).fill(0x42), big]) {
    assert.deepEqual(decompressZstd(new Uint8Array(zlib.zstdCompressSync(original))), original);
  }
});

test("OI5P (OmniImage-V5.4) and OAV7 (OmniAudio-V7) binary headers parse bit-exact", () => {
  const oi5p = new Uint8Array(36);
  oi5p.set(new TextEncoder().encode("OI5P"), 0);
  const dv = new DataView(oi5p.buffer);
  dv.setUint8(4, 1); dv.setUint8(5, 4); dv.setUint16(6, 512, true); dv.setUint16(8, 768, true);
  dv.setUint16(10, 192, true); dv.setUint16(12, 8, true); dv.setUint16(14, 12, true);
  dv.setUint16(16, 192, true); dv.setUint16(18, 32, true); dv.setUint16(20, 48, true);
  dv.setUint32(22, 2, true); dv.setUint32(26, 4, true);
  const img = parseOi5pHeader(oi5p);
  assert.equal(img.origH, 512); assert.equal(img.origW, 768); assert.equal(img.qp, 4); assert.equal(img.hasRoi, true);

  const oav7 = new Uint8Array(21);
  oav7.set(new TextEncoder().encode("OAV7"), 0);
  const dva = new DataView(oav7.buffer);
  dva.setUint8(4, 3); dva.setUint32(5, 96000, true); dva.setUint32(9, 88200, true); dva.setUint32(13, 4, true);
  const aud = parseOav7Header(oav7);
  assert.equal(aud.sampleRate, 48000); assert.equal(aud.usesPrior, true); assert.equal(aud.usesFlow, true); assert.equal(aud.durationSec, 2);
});

test("parseOmniContainer verifies .omni v1 CRC-32 and rejects corrupted bytes", () => {
  const hdrMsgpack = Uint8Array.of(0x82, 0xa5, 0x72, 0x6f, 0x75, 0x74, 0x65, 12, 0xa1, 0x77, 0xcd, 0x03, 0x00);
  const hdrZ = new Uint8Array(zlib.zstdCompressSync(hdrMsgpack));
  const payload = new Uint8Array([1, 2, 3, 4]);
  const total = 4 + 7 + hdrZ.length + 2 + 6 + payload.length + 4;
  const buf = new Uint8Array(total);
  const dv = new DataView(buf.buffer);
  buf.set(new TextEncoder().encode("OMNI"), 0);
  buf[4] = 1; buf[5] = 0; buf[6] = OmniRoute.IMAGE_PHOTO; dv.setUint32(7, hdrZ.length, false);
  let p = 11; buf.set(hdrZ, p); p += hdrZ.length;
  dv.setUint16(p, 1, false); p += 2;
  buf[p] = ChunkType.BASE_SCAFFOLD; buf[p + 1] = ChunkCompression.RAW; dv.setUint32(p + 2, payload.length, false); p += 6;
  buf.set(payload, p); p += payload.length;
  dv.setUint32(p, crc32(buf.subarray(0, p)), false);

  const parsed = parseOmniContainer(buf);
  assert.equal(parsed.version, 1);
  assert.equal(parsed.header.route, OmniRoute.IMAGE_PHOTO);
  assert.equal(parsed.header.width, 768);
  assert.deepEqual(parsed.readChunk(0), payload);

  const bad = buf.slice(); bad[12] ^= 0xff;
  assert.throws(() => parseOmniContainer(bad), /CRC32/);
});

test("Production decoder registry & 10-bit unpack helper remain valid", () => {
  assert.equal(V4_DECODER_MODELS.IMAGE_PULSE_DECODER, "image_pulse_decoder");
  assert.equal(V4_DECODER_MODELS.AUDIO_V7_PRIOR, "audio_v7_prior");
  const packed = Uint8Array.of(0x01, 0x08, 0x30, 0x00, 0x01);
  assert.equal(unpackAudioV410BitCodes(packed, 2, 2).length, 4);
});
