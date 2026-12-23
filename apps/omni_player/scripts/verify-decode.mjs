#!/usr/bin/env node
/**
 * verify-decode.mjs — End-to-end verification of the bundled OmniPlayer decoder
 * (`dist-web/decoder/omni_decoder.js`) against real `.omni` image, audio, and video files
 * using local `models/exported_decoders/` weights (0 network calls).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-web";
import { OmniOfflineDecoder } from "../dist-web/decoder/omni_decoder.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const appDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(appDir, "..", "..");
const modelsDir = path.join(repoRoot, "models", "exported_decoders");

globalThis.ort = ort;
if (ort.env?.wasm) {
  ort.env.wasm.numThreads = 1;
}

class LocalDiskTestDecoder extends OmniOfflineDecoder {
  constructor(dir) {
    super(dir, "auto");
    this.dir = dir;
  }
  async _fetchCached(relPath) {
    const full = path.join(this.dir, relPath);
    if (!fs.existsSync(full)) throw new Error(`Missing local test weight: ${full}`);
    return new Uint8Array(fs.readFileSync(full));
  }
}

async function main() {
  if (!fs.existsSync(modelsDir)) {
    throw new Error(`Local exported_decoders directory not found: ${modelsDir}`);
  }
  const decoder = new LocalDiskTestDecoder(modelsDir);
  await decoder.init();

  const samples = [
    ["image", "sample_landscape.omni"],
    ["audio", "sample_piano.omni"],
    ["video", "sample_video.omni"],
  ];

  for (const [expectedKind, fileName] of samples) {
    const samplePath = path.join(modelsDir, fileName);
    if (!fs.existsSync(samplePath)) {
      throw new Error(`Missing sample file: ${samplePath}`);
    }
    const bytes = new Uint8Array(fs.readFileSync(samplePath));
    const t0 = performance.now();
    const res = await decoder.decodeOmniBuffer(bytes);
    const ms = performance.now() - t0;

    if (res.kind !== expectedKind) {
      throw new Error(`${fileName}: expected kind=${expectedKind}, got ${res.kind}`);
    }
    if (!res.parsed?.crcVerified) {
      throw new Error(`${fileName}: CRC-32 verification failed`);
    }

    if (res.kind === "image") {
      const { width, height, rgba } = res.image;
      if (width <= 0 || height <= 0 || rgba.length !== width * height * 4) {
        throw new Error(`${fileName}: invalid decoded RGBA shape`);
      }
      let nonZero = 0;
      for (let i = 0; i < rgba.length; i += 4) if (rgba[i] | rgba[i + 1] | rgba[i + 2]) nonZero++;
      if (nonZero === 0) throw new Error(`${fileName}: decoded image is all black`);
      console.log(`PASS [image] ${fileName}: ${width}x${height} CRC=${res.parsed.crc32Hex} (${ms.toFixed(0)} ms)`);
    } else if (res.kind === "audio") {
      const { sampleRate, durationSec, left, right, wavBlob } = res.audio;
      if (sampleRate !== 48000 || durationSec <= 0 || left.length === 0 || right.length !== left.length) {
        throw new Error(`${fileName}: invalid decoded stereo audio`);
      }
      let peak = 0;
      for (let i = 0; i < left.length; i++) peak = Math.max(peak, Math.abs(left[i]), Math.abs(right[i]));
      if (peak < 1e-4) throw new Error(`${fileName}: decoded audio is silent`);
      console.log(`PASS [audio] ${fileName}: 48kHz stereo ${durationSec.toFixed(2)}s peak=${peak.toFixed(3)} wav=${wavBlob.size}B CRC=${res.parsed.crc32Hex} (${ms.toFixed(0)} ms)`);
    } else if (res.kind === "video") {
      const { width, height, fps, frames, audio } = res.video;
      if (width <= 0 || height <= 0 || frames.length < 2) {
        throw new Error(`${fileName}: invalid decoded video frames=${frames.length}`);
      }
      console.log(`PASS [video] ${fileName}: ${width}x${height} ${frames.length}f @ ${fps}fps audio=${Boolean(audio)} CRC=${res.parsed.crc32Hex} (${ms.toFixed(0)} ms)`);
    }
  }
}

main().catch((err) => {
  console.error("VERIFY FAILED:", err);
  process.exit(1);
});
