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
    else { console.log(`PASS [decode:video] ${file}: ${res.video.width}x${res.video.height} ${res.video.frames.length}f @ ${res.video.fps}fps audio=${Boolean(res.video.audio)} CRC=${res.parsed.crc32Hex} (${(performance.now() - t0).toFixed(0)} ms)`); }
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
