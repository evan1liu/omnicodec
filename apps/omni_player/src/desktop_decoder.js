/**
 * desktop_decoder.js — Tauri offline wrapper around synced `web_player/omni_decoder.js`.
 * Routes model assets through Rust disk cache + HF downloader and adds local offline photo encoding.
 */
import { OmniOfflineDecoder } from "./decoder/omni_decoder.js";
import { parseOmniFile } from "./decoder/omni_parser.js";

export const HF_MODELS_BASE = "https://huggingface.co/evan1liu/omnicodec-weights/resolve/main/exported_decoders";
export const IMAGE_PRESETS = { max_compression: 24, balanced: 42, highest_quality: 75 };
export const getTauri = () => (typeof window !== "undefined" && window.__TAURI__ ? window.__TAURI__ : null);

export function configureOnnxRuntime() {
  const ort = globalThis.ort;
  if (!ort?.env) return;
  ort.env.logLevel = "error";
  if (ort.env.wasm) {
    ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
    if (!globalThis.crossOriginIsolated) ort.env.wasm.numThreads = 1;
  }
}

export async function decodeImageBytesToRgba(bytes, fileName = "") {
  const ext = (fileName.split(".").pop() || "png").toLowerCase();
  const mime = ext === "jpg" || ext === "jpeg" ? "image/jpeg" : ext === "webp" ? "image/webp" : "image/png";
  const blob = new Blob([bytes], { type: mime });
  let width, height, drawSrc, cleanup = () => {};
  if (typeof createImageBitmap === "function") {
    const bmp = await createImageBitmap(blob);
    width = bmp.width; height = bmp.height; drawSrc = bmp; cleanup = () => bmp.close();
  } else {
    const url = URL.createObjectURL(blob);
    const img = await new Promise((res, rej) => { const el = new Image(); el.onload = () => res(el); el.onerror = () => rej(new Error("Unsupported image")); el.src = url; });
    width = img.naturalWidth; height = img.naturalHeight; drawSrc = img; cleanup = () => URL.revokeObjectURL(url);
  }
  try {
    const cv = document.createElement("canvas"); cv.width = width; cv.height = height;
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(drawSrc, 0, 0);
    return { rgba: ctx.getImageData(0, 0, width, height).data, width, height, fmt: ext };
  } finally { cleanup(); }
}

export class DesktopOmniDecoder extends OmniOfflineDecoder {
  constructor(precision = "auto") { super(HF_MODELS_BASE, precision); configureOnnxRuntime(); }

  async init(onStatus = () => {}) {
    configureOnnxRuntime();
    const res = await super.init(onStatus);
    onStatus(this.hasWebGPU ? `WebGPU Ready${this.hasF16 ? " (FP16)" : ""} · Local` : "WASM SIMD Ready · Local");
    return res;
  }

  async _fetchCached(relPath, onStatus = () => {}, label = relPath) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) return super._fetchCached(relPath, onStatus, label);
    let unlisten = null;
    try {
      if (tauri.event?.listen) {
        unlisten = await tauri.event.listen("model-download-progress", ({ payload: p }) => {
          if (!p || p.relPath !== relPath) return;
          const m = p.total > 0 ? `Downloading ${p.label || label} (${(p.loaded / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB · ${p.pct}%)` : `Downloading ${p.label || label} (${(p.loaded / 1048576).toFixed(1)} MB)…`;
          onStatus(m, p.total > 0 ? p.pct : null);
        });
      }
      onStatus(`Loading ${label}…`, null);
      const raw = await tauri.core.invoke("fetch_model_asset", { relPath, label });
      return raw instanceof ArrayBuffer ? new Uint8Array(raw) : new Uint8Array(raw);
    } finally { if (typeof unlisten === "function") unlisten(); }
  }

  async loadSession(name, onStatus = () => {}, precOverride = null, forceWasm = false) {
    configureOnnxRuntime();
    try { return await super.loadSession(name, onStatus, precOverride, forceWasm); }
    catch (err) {
      if (!forceWasm) {
        this.provider = "wasm";
        return super.loadSession(name, onStatus, name.startsWith("image_pulse_") || name === "audio_v7_prior" ? "fp32" : "int8", true);
      }
      throw err;
    }
  }

  async encodePhotoToOmni(bytes, fileName, { quality = 42 } = {}, onStatus = () => {}) {
    onStatus(`Decoding ${fileName} pixels…`, 8);
    const { rgba, width, height, fmt } = await decodeImageBytesToRgba(bytes, fileName);
    const enc = await this.encodeRgbaToOmni(rgba, width, height, { quality, origBytes: bytes.byteLength, origFmt: fmt }, onStatus);
    const parsed = parseOmniFile(enc.omniBytes);
    return {
      kind: "image", encoded: true, omniBytes: enc.omniBytes, parsed, origBytes: bytes.byteLength, quality,
      image: { width, height, rgba: enc.decodedRgba, decodeMs: enc.encodeMs, psnrDb: enc.psnrDb, qp: enc.qp },
    };
  }
}
