/**
 * desktop_decoder.js — Tauri Desktop wrapper around synced `web_player/omni_decoder.js`.
 * Routes model asset loading through Rust native disk cache + HuggingFace streaming
 * downloader (zero CORS, 100% offline once cached) and configures local ONNX Runtime WASM.
 */
import { OmniOfflineDecoder } from "./decoder/omni_decoder.js";

export const HF_MODELS_BASE =
  "https://huggingface.co/evan1liu/omnicodec-weights/resolve/main/exported_decoders";

export function getTauri() {
  return typeof window !== "undefined" && window.__TAURI__ ? window.__TAURI__ : null;
}

export function configureOnnxRuntime() {
  const ort = globalThis.ort;
  if (!ort || !ort.env) return;
  ort.env.logLevel = "error";
  if (ort.env.wasm) {
    // Serve WASM + JSEP glue strictly from bundled local ./ort/ directory (100% offline)
    ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
    // WKWebView & WebView2 without COOP/COEP do not expose SharedArrayBuffer -> single-threaded WASM SIMD
    if (!globalThis.crossOriginIsolated) {
      ort.env.wasm.numThreads = 1;
    }
  }
}

export class DesktopOmniDecoder extends OmniOfflineDecoder {
  constructor(precision = "auto") {
    super(HF_MODELS_BASE, precision);
    configureOnnxRuntime();
  }

  async init(onStatus = () => {}) {
    configureOnnxRuntime();
    const res = await super.init(onStatus);
    onStatus(
      this.hasWebGPU
        ? `WebGPU Ready${this.hasF16 ? " (FP16)" : ""} · Local`
        : "WASM SIMD Ready · Local"
    );
    return res;
  }

  async _fetchCached(relPath, onStatus = () => {}, label = relPath) {
    const tauri = getTauri();
    if (!tauri?.core?.invoke) {
      return super._fetchCached(relPath, onStatus, label);
    }
    let unlisten = null;
    try {
      if (tauri.event?.listen) {
        unlisten = await tauri.event.listen("model-download-progress", (ev) => {
          const p = ev?.payload;
          if (!p || p.relPath !== relPath) return;
          if (p.total > 0) {
            onStatus(
              `Downloading ${p.label || label} (${(p.loaded / 1048576).toFixed(1)} / ${(p.total / 1048576).toFixed(1)} MB · ${p.pct}%)`,
              p.pct
            );
          } else {
            onStatus(
              `Downloading ${p.label || label} (${(p.loaded / 1048576).toFixed(1)} MB)…`,
              null
            );
          }
        });
      }
      onStatus(`Loading ${label}…`, null);
      const raw = await tauri.core.invoke("fetch_model_asset", { relPath, label });
      if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
      if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
      return new Uint8Array(raw);
    } finally {
      if (typeof unlisten === "function") unlisten();
    }
  }

  async loadSession(name, onStatus = () => {}, precOverride = null, forceWasm = false) {
    configureOnnxRuntime();
    try {
      return await super.loadSession(name, onStatus, precOverride, forceWasm);
    } catch (err) {
      // If WebGPU / FP16 session creation failed on a driver quirk, gracefully fall back to WASM FP32/INT8
      if (!forceWasm) {
        const fallbackPrec = name.startsWith("image_pulse_") || name === "audio_v7_prior" ? "fp32" : "int8";
        this.provider = "wasm";
        return super.loadSession(name, onStatus, fallbackPrec, true);
      }
      throw err;
    }
  }

  async fetchSample(sampleFileName, onStatus = () => {}) {
    return this._fetchCached(sampleFileName, onStatus, sampleFileName);
  }
}
