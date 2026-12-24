#!/usr/bin/env node
/**
 * verify-decode.mjs — Verifies 3-modality offline decode (image, audio, video)
 * AND local offline photo->.omni encode->decode round-trip across presets.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { OmniOfflineDecoder } from "../dist-web/decoder/omni_decoder.js";
import { isVideoV5Y } from "../dist-web/decoder/constriction_rans.js";

const appDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelsDir = path.join(appDir, "..", "..", "models", "exported_decoders");
globalThis.ort = ort;
if (ort.env?.wasm) ort.env.wasm.numThreads = 1;

class LocalDiskDecoder extends OmniOfflineDecoder {
  constructor(dir) { super(dir, "auto"); this.dir = dir; }
  async _fetchCached(relPath) {
    const full = path.join(this.dir, relPath);
    if (!fs.existsSync(full)) throw new Error(`Missing local weight: ${full}`);
    return new Uint8Array(fs.readFileSync(full));
  }
}

function countVideoChunkVersions(parsed) {
  let v4 = 0, v5 = 0;
  for (const g of (parsed.videoData?.gops || [])) {
    for (const bl of (g.chunks || [])) {
      const dv = new DataView(bl.buffer, bl.byteOffset, bl.byteLength);
      const zL = dv.getUint32(5, false), yL = dv.getUint32(9, false);
      if (isVideoV5Y(bl.subarray(13 + zL, 13 + zL + yL))) v5++; else v4++;
    }
  }
  return { v4, v5 };
}

async function main() {
  const decoder = new LocalDiskDecoder(modelsDir);
  await decoder.init();

  let decodedImg = null;
  for (const [kind, file] of [["image", "sample_landscape.omni"], ["audio", "sample_piano.omni"], ["video", "sample_video.omni"]]) {
    const t0 = performance.now();
    const res = await decoder.decodeOmniBuffer(new Uint8Array(fs.readFileSync(path.join(modelsDir, file))));
    if (res.kind !== kind || !res.parsed?.crcVerified) throw new Error(`${file}: decode/CRC failed`);
    if (kind === "image") { decodedImg = res.image; console.log(`PASS [decode:image] ${file}: ${res.image.width}x${res.image.height} CRC=${res.parsed.crc32Hex} (${(performance.now() - t0).toFixed(0)} ms)`); }
    else if (kind === "audio") { console.log(`PASS [decode:audio] ${file}: 48kHz stereo ${res.audio.durationSec.toFixed(2)}s wav=${res.audio.wavBlob.size}B CRC=${res.parsed.crc32Hex} (${(performance.now() - t0).toFixed(0)} ms)`); }
    else {
      const { v4, v5 } = countVideoChunkVersions(res.parsed);
      console.log(`PASS [decode:video] ${file}: ${res.video.width}x${res.video.height} ${res.video.frames.length}f @ ${res.video.fps}fps chunks(v4=${v4},v5=${v5}) audio=${Boolean(res.video.audio)} CRC=${res.parsed.crc32Hex} (${(performance.now() - t0).toFixed(0)} ms)`);
    }
  }

  // Verify PGV5 (OVY5/v5) video decode (via CLI path or local models/exported_decoders/sample_video_v5.omni)
  const v5Paths = process.argv.slice(2).length ? process.argv.slice(2) : [path.join(modelsDir, "sample_video_v5.omni")];
  for (const vp of v5Paths) {
    if (!fs.existsSync(vp)) continue;
    const t0 = performance.now();
    const res = await decoder.decodeOmniBuffer(new Uint8Array(fs.readFileSync(vp)));
    const { v4, v5 } = countVideoChunkVersions(res.parsed);
    if (res.kind !== "video" || !res.parsed?.crcVerified || v5 <= 0) throw new Error(`${vp}: OVY5 v5 decode/CRC failed (v5=${v5})`);
    console.log(`PASS [decode:video:v5] ${path.basename(vp)}: ${res.video.width}x${res.video.height} ${res.video.frames.length}f @ ${res.video.fps}fps chunks(v4=${v4},v5=${v5}) CRC=${res.parsed.crc32Hex} (${(performance.now() - t0).toFixed(0)} ms)`);
  }

  // Round-trip local photo encode -> .omni -> decode verification (Balanced q=42)
  const enc = await decoder.encodeRgbaToOmni(decodedImg.rgba, decodedImg.width, decodedImg.height, { quality: 42, origBytes: decodedImg.width * decodedImg.height * 3, origFmt: "png" });
  const rt = await decoder.decodeOmniBuffer(enc.omniBytes);
  if (rt.kind !== "image" || !rt.parsed?.crcVerified || rt.image.width !== decodedImg.width || rt.image.height !== decodedImg.height) {
    throw new Error("Photo->.omni round-trip failed");
  }
  console.log(`PASS [encode:photo] ${decodedImg.width}x${decodedImg.height} q=42 -> ${enc.omniBytes.length}B PSNR=${enc.psnrDb.toFixed(2)}dB CRC=${rt.parsed.crc32Hex} (${enc.encodeMs.toFixed(0)} ms)`);
}

main().catch((e) => { console.error("VERIFY FAILED:", e); process.exit(1); });
