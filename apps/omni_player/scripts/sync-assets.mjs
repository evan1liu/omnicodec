#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const appDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = path.resolve(appDir, "..", "..");
const outDir = path.join(appDir, "dist-web"), decDir = path.join(outDir, "decoder"), ortDir = path.join(outDir, "ort");
fs.rmSync(outDir, { recursive: true, force: true });
fs.mkdirSync(decDir, { recursive: true }); fs.mkdirSync(ortDir, { recursive: true });

for (const e of fs.readdirSync(path.join(appDir, "src"), { withFileTypes: true }))
  if (e.isFile()) fs.copyFileSync(path.join(appDir, "src", e.name), path.join(outDir, e.name));

fs.copyFileSync(path.join(repoRoot, "adapters/webgpu_player/zstd_msgpack.js"), path.join(decDir, "zstd_msgpack.js"));
for (const f of ["omni_parser.js", "omni_decoder.js", "constriction_rans.js", "pulse_rans.js"]) {
  const txt = fs.readFileSync(path.join(repoRoot, "web_player", f), "utf8").replaceAll("../adapters/webgpu_player/zstd_msgpack.js", "./zstd_msgpack.js");
  fs.writeFileSync(path.join(decDir, f), txt, "utf8");
}
for (const f of ["ort.webgpu.min.js", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"])
  fs.copyFileSync(path.join(appDir, "node_modules/onnxruntime-web/dist", f), path.join(ortDir, f));
console.log(`Synced OmniPlayer assets -> ${outDir}`);
