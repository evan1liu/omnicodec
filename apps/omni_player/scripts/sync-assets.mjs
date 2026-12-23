#!/usr/bin/env node
/**
 * sync-assets.mjs — Copies read-only web_player/ decoder modules, zstd_msgpack.js,
 * local onnxruntime-web WASM/WebGPU runtime, and desktop UI files into dist-web/.
 * Never mutates web_player/ or adapters/.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const appDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(appDir, "..", "..");
const outDir = path.join(appDir, "dist-web");
const decOutDir = path.join(outDir, "decoder");
const ortOutDir = path.join(outDir, "ort");

fs.rmSync(outDir, { recursive: true, force: true });
fs.mkdirSync(decOutDir, { recursive: true });
fs.mkdirSync(ortOutDir, { recursive: true });

// 1. Copy desktop UI sources from src/ -> dist-web/
const srcDir = path.join(appDir, "src");
for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
  const srcPath = path.join(srcDir, entry.name);
  const dstPath = path.join(outDir, entry.name);
  if (entry.isFile()) fs.copyFileSync(srcPath, dstPath);
}

// 2. Sync verified decoder files from repo web_player/ + adapters/webgpu_player/ (read-only)
const webPlayerDir = path.join(repoRoot, "web_player");
const zstdSrc = path.join(repoRoot, "adapters", "webgpu_player", "zstd_msgpack.js");
if (!fs.existsSync(zstdSrc)) {
  throw new Error(`Missing required read-only dependency: ${zstdSrc}`);
}
fs.copyFileSync(zstdSrc, path.join(decOutDir, "zstd_msgpack.js"));

const decoderFiles = [
  "omni_parser.js",
  "omni_decoder.js",
  "constriction_rans.js",
  "pulse_rans.js",
];
for (const file of decoderFiles) {
  const srcPath = path.join(webPlayerDir, file);
  if (!fs.existsSync(srcPath)) {
    throw new Error(`Missing required read-only decoder module: ${srcPath}`);
  }
  const content = fs
    .readFileSync(srcPath, "utf8")
    .replaceAll("../adapters/webgpu_player/zstd_msgpack.js", "./zstd_msgpack.js");
  fs.writeFileSync(path.join(decOutDir, file), content, "utf8");
}

// 3. Bundle minimal onnxruntime-web WebGPU + WASM SIMD files for 100% offline execution
const ortSrcDir = path.join(appDir, "node_modules", "onnxruntime-web", "dist");
const ortFiles = [
  "ort.webgpu.min.js",
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
];
for (const file of ortFiles) {
  const srcPath = path.join(ortSrcDir, file);
  if (!fs.existsSync(srcPath)) {
    throw new Error(`Missing onnxruntime-web dist file: ${srcPath}`);
  }
  fs.copyFileSync(srcPath, path.join(ortOutDir, file));
}

console.log(`Synced OmniPlayer frontend assets -> ${outDir}`);
