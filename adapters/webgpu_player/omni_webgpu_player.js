/**
 * omni_webgpu_player.js — Zero-Server Browser WebGPU / WASM `.omni` Pure 2026 V4 Player Engine.
 *
 * Uses `onnxruntime-web` (WebGPU Execution Provider with automatic WASM SIMD fallback),
 * Web Audio API (48 kHz Native Stereo 80 ms streaming + scrubbing), MediaSource Extensions (MSE),
 * and Display P3 `<canvas>` rendering to play `.omni` files directly inside Chrome / Edge / Arc /
 * Firefox / Safari with ZERO backend server and ZERO VLM on decode:
 *   - Image (`OMV4`): Microsoft CVPR 2026 `DCVC-UF-Intra` (`image_base_decoder`) + `image_res8_decoder`
 *   - Audio (`OA4\x01`): April 2026 `MOSS-Audio-Tokenizer-v2` (48 kHz Stereo, 12.5 Hz, 32-layer RLFQ, `audio_v4_predictor`)
 *   - Video: Microsoft CVPR 2026 `DCVC-UF HT-L` (`video_dcvc_uf_decoder`, ~2s GOP streaming seek)
 */

import {
  AUDIO_V4_CHANNELS,
  AUDIO_V4_SAMPLE_RATE,
  ChunkType,
  parseOmniContainer,
} from "./omni_container.js";

const IDB_NAME = "omnicodec_webgpu_models_v4";
const IDB_STORE = "onnx_artifacts";

export const V4_DECODER_MODELS = Object.freeze({
  IMAGE_BASE_DECODER: "image_base_decoder",       // DCVC-UF-Intra-DMCI (y_hat_16, q_dec -> rgb_16)
  IMAGE_RES8_DECODER: "image_res8_decoder",       // Sparse8xDetailResidual.dec (y8_hat -> delta_rgb)
  IMAGE_RES8_PRIOR: "image_res8_prior",           // Sparse8xDetailResidual.prior_net
  AUDIO_V4_PREDICTOR: "audio_v4_predictor",       // OmniAudioPredictorV4 (MOSS-v2 48 kHz Stereo)
  AUDIO_V5_ADAPTER: "audio_v5_decoder_adapter",   // OmniAudioV5 instant per-file decoder weight adapter
  AUDIO_V5_TEMPORAL: "audio_v5_temporal",         // OmniAudioV5 fast variable-depth predictor
  VIDEO_DCVC_UF_DECODER: "video_dcvc_uf_decoder", // DCVC-UF HT-L (y_hat, ctx, q_dec -> frames_rgb, next_feature)
});

/** Unpack bit-tight 10-bit OmniAudio-V4 (MOSS-v2) token payload `(n_q, t_len)` in `[0..1023]`. */
export function unpackAudioV410BitCodes(blob, nq, tLen) {
  const n = nq * tLen;
  const nGroups = Math.ceil(n / 4);
  if (blob.length < nGroups * 5) {
    throw new Error(`OA4 10-bit token payload too short: ${blob.length} < ${nGroups * 5}`);
  }
  const out = new Int32Array(n);
  let outIdx = 0;
  for (let g = 0; g < nGroups; g++) {
    const o = g * 5;
    const b0 = BigInt(blob[o]);
    const b1 = BigInt(blob[o + 1]);
    const b2 = BigInt(blob[o + 2]);
    const b3 = BigInt(blob[o + 3]);
    const b4 = BigInt(blob[o + 4]);
    const packed40 = b0 | (b1 << 8n) | (b2 << 16n) | (b3 << 24n) | (b4 << 32n);
    for (let k = 0; k < 4 && outIdx < n; k++) {
      out[outIdx++] = Number((packed40 >> BigInt(10 * k)) & 0x3ffn);
    }
  }
  return out;
}

/** Compute SHA-256 hex digest using WebCrypto for runtime manifest verification. */
export async function sha256Hex(arrayBuffer) {
  const digest = await crypto.subtle.digest("SHA-256", arrayBuffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/** Detect WebGPU & shader-f16 hardware acceleration in the current browser. */
export async function detectWebGPUCapabilities() {
  const caps = {
    webgpuAvailable: false,
    shaderF16: false,
    adapterName: "WASM SIMD CPU",
    mediaSourceSupported: typeof globalThis.MediaSource !== "undefined",
    webCodecsSupported: typeof globalThis.VideoFrame !== "undefined",
    webAudioSupported:
      typeof globalThis.AudioContext !== "undefined" ||
      typeof globalThis.webkitAudioContext !== "undefined",
  };
  if (typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        caps.webgpuAvailable = true;
        caps.shaderF16 = adapter.features?.has?.("shader-f16") ?? false;
        const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
        caps.adapterName = info?.description || info?.architecture || "WebGPU Hardware Adapter";
      }
    } catch {
      caps.webgpuAvailable = false;
    }
  }
  return caps;
}

class ModelCacheDB {
  async _open() {
    if (typeof indexedDB === "undefined") return null;
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(IDB_STORE)) {
          req.result.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async get(key) {
    const db = await this._open();
    if (!db) return null;
    return new Promise((resolve) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  }

  async put(key, buf) {
    const db = await this._open();
    if (!db) return;
    return new Promise((resolve) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(buf, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  }
}

/**
 * Manages `onnxruntime-web` WebGPU/WASM sessions backed by `omni_runtime_manifest.json` (Pure 2026 V4).
 */
export class OmniWebGPURuntime {
  constructor({ manifestUrl = null, preferWebGPU = true } = {}) {
    this.manifestUrl = manifestUrl;
    this.preferWebGPU = preferWebGPU;
    this.manifest = null;
    this.sessions = new Map();
    this.cache = new ModelCacheDB();
    this.activeProvider = "wasm";
  }

  async init() {
    const caps = await detectWebGPUCapabilities();
    this.activeProvider = this.preferWebGPU && caps.webgpuAvailable ? "webgpu" : "wasm";
    if (this.manifestUrl) {
      const resp = await fetch(this.manifestUrl);
      if (resp.ok) {
        this.manifest = await resp.json();
      }
    }
    return { caps, activeProvider: this.activeProvider, manifestLoaded: Boolean(this.manifest) };
  }

  _resolveOrt() {
    const ort = globalThis.ort;
    if (!ort) {
      throw new Error(
        "onnxruntime-web (`globalThis.ort`) not loaded. Bundle ort.webgpu.min.js alongside player.html."
      );
    }
    return ort;
  }

  /** Fetch, SHA-256 verify, IndexedDB-cache, and instantiate an exported `.webgpu.onnx` V4 decoder. */
  async getSession(modelName) {
    if (this.sessions.has(modelName)) return this.sessions.get(modelName);
    const ort = this._resolveOrt();
    if (!this.manifest?.models?.[modelName]) {
      throw new Error(`Model '${modelName}' missing from omni_runtime_manifest.json`);
    }
    const entry = this.manifest.models[modelName];
    if (entry.requires_vlm_on_decode) {
      throw new Error(`Model '${modelName}' must never require VLM on decode`);
    }
    const art =
      entry.artifacts.find((a) => a.format === "onnx_webgpu") ||
      entry.artifacts.find((a) => a.format === "onnx_fp32");
    if (!art) {
      throw new Error(`No browser-compatible ONNX artifact for '${modelName}'`);
    }

    const cacheKey = `${modelName}:${art.sha256}`;
    let modelBuf = await this.cache.get(cacheKey);
    if (!modelBuf) {
      const baseUrl = new URL(".", new URL(this.manifestUrl, globalThis.location?.href));
      const modelUrl = new URL(art.relative_path, baseUrl);
      const resp = await fetch(modelUrl);
      if (!resp.ok) throw new Error(`Failed fetching ${modelUrl}: HTTP ${resp.status}`);
      modelBuf = await resp.arrayBuffer();
      const gotSha = await sha256Hex(modelBuf);
      if (gotSha !== art.sha256) {
        throw new Error(`SHA-256 verification failed for ${modelName}: expected ${art.sha256}, got ${gotSha}`);
      }
      await this.cache.put(cacheKey, modelBuf);
    }

    const providers = this.activeProvider === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
    const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
      executionProviders: providers,
      graphOptimizationLevel: "all",
    });
    this.sessions.set(modelName, session);
    return session;
  }

  /** Execute `image_base_decoder` (DCVC-UF-Intra: y_hat_16 + q_dec) + optional `image_res8_decoder`. */
  async decodeImageLatentsToRGBA(yHat16Float32, qDecFloat32, h16, w16, y8Float32 = null) {
    const ort = this._resolveOrt();
    const baseSess = await this.getSession(V4_DECODER_MODELS.IMAGE_BASE_DECODER);
    const yTensor = new ort.Tensor("float32", yHat16Float32, [1, 256, h16, w16]);
    const qTensor = new ort.Tensor("float32", qDecFloat32, [1, 384, 1, 1]);
    const baseOut = await baseSess.run({ y_hat_16: yTensor, q_dec: qTensor });
    const rgbTensor = baseOut.rgb_16 || Object.values(baseOut)[0];
    const [_, __, H, W] = rgbTensor.dims;
    const rgb = rgbTensor.data;

    let delta = null;
    if (y8Float32) {
      const resSess = await this.getSession(V4_DECODER_MODELS.IMAGE_RES8_DECODER);
      const y8Tensor = new ort.Tensor("float32", y8Float32, [1, 32, h16 * 2, w16 * 2]);
      const resOut = await resSess.run({ y8_hat: y8Tensor });
      delta = (resOut.delta_rgb || Object.values(resOut)[0]).data;
    }

    const rgba = new Uint8ClampedArray(H * W * 4);
    const plane = H * W;
    for (let i = 0; i < plane; i++) {
      const r = rgb[i] + (delta ? delta[i] : 0);
      const g = rgb[plane + i] + (delta ? delta[plane + i] : 0);
      const b = rgb[2 * plane + i] + (delta ? delta[2 * plane + i] : 0);
      rgba[i * 4] = Math.max(0, Math.min(255, Math.round(r * 255)));
      rgba[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
      rgba[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
      rgba[i * 4 + 3] = 255;
    }
    return { rgba, width: W, height: H };
  }

  /** Execute `audio_v4_predictor` (OmniAudioPredictorV4 for MOSS-Audio-Tokenizer-v2 48 kHz Stereo). */
  async predictAudioV4Logits(codesInt64, numCodebooks, numFrames) {
    const ort = this._resolveOrt();
    const sess = await this.getSession(V4_DECODER_MODELS.AUDIO_V4_PREDICTOR);
    const tensor = new ort.Tensor("int64", codesInt64, [1, numCodebooks, numFrames]);
    const out = await sess.run({ audio_codes: tensor });
    const logits = out.token_logits || Object.values(out)[0];
    return { logits: new Float32Array(logits.data), dims: logits.dims };
  }

  /** Execute `video_dcvc_uf_decoder` (DCVC-UF HT-L) on WebGPU/WASM to synthesize an 8-frame RGB block. */
  async decodeVideoChunk8Frames(yHat, ctx, qDec, h16, w16) {
    const ort = this._resolveOrt();
    const sess = await this.getSession(V4_DECODER_MODELS.VIDEO_DCVC_UF_DECODER);
    const out = await sess.run({
      y_hat: new ort.Tensor("float32", yHat, [1, 256, h16, w16]),
      ctx: new ort.Tensor("float32", ctx, [1, 512, h16 * 2, w16 * 2]),
      q_dec: new ort.Tensor("float32", qDec, [1, 512, 1, 1]),
    });
    return {
      framesTensor: out.frames_rgb,
      nextFeatureTensor: out.next_feature,
    };
  }
}

/**
 * Gapless Web Audio API 48 kHz Native Stereo streaming player with instant 80 ms window seeking.
 */
export class OmniWebAudioStreamer {
  constructor(runtime) {
    this.runtime = runtime;
    this.audioCtx = null;
    this.analyser = null;
    this.activeSources = [];
    this.container = null;
    this.isPlaying = false;
    this.cursorMs = 0;
  }

  attachContainer(container) {
    this.stop();
    this.container = container;
    this.cursorMs = 0;
  }

  _ensureContext() {
    if (!this.audioCtx) {
      const Ctx = globalThis.AudioContext || globalThis.webkitAudioContext;
      const sr = this.container?.audioV4?.sampleRate || this.container?.header?.sample_rate || AUDIO_V4_SAMPLE_RATE;
      this.audioCtx = new Ctx({ sampleRate: sr });
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.connect(this.audioCtx.destination);
    }
    return this.audioCtx;
  }

  /** Schedule a decoded 48 kHz stereo Float32Array PCM chunk with sample-accurate startTime. */
  schedulePCMChunk(pcmLeft, pcmRight, sampleRate = AUDIO_V4_SAMPLE_RATE, startTimeSec = 0) {
    const ctx = this._ensureContext();
    const channels = pcmRight ? AUDIO_V4_CHANNELS : 1;
    const buf = ctx.createBuffer(channels, pcmLeft.length, sampleRate);
    buf.copyToChannel(pcmLeft, 0);
    if (pcmRight) buf.copyToChannel(pcmRight, 1);

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.analyser);
    src.start(startTimeSec);
    this.activeSources.push(src);
    src.onended = () => {
      this.activeSources = this.activeSources.filter((s) => s !== src);
    };
    return startTimeSec + buf.duration;
  }

  seek(targetMs) {
    if (!this.container) return null;
    this.cursorMs = Math.max(0, targetMs);
    return this.container.seekMs(this.cursorMs);
  }

  stop() {
    this.isPlaying = false;
    for (const src of this.activeSources) {
      try { src.stop(); } catch {}
    }
    this.activeSources = [];
  }
}

/**
 * MediaSource Extensions (MSE) + WebCodecs `<canvas>` video controller for DCVC-UF HT-L `.omni` video.
 */
export class OmniVideoMSEPlayer {
  constructor(runtime, videoElement = null, canvasElement = null) {
    this.runtime = runtime;
    this.videoEl = videoElement;
    this.canvasEl = canvasElement;
    this.mediaSource = null;
    this.sourceBuffer = null;
    this.container = null;
  }

  attachContainer(container) {
    this.container = container;
  }

  /** Attach an MSE MediaSource to the `<video>` element for progressive segment streaming. */
  initMediaSource(mimeCodec = 'video/mp4; codecs="av01.0.04M.08"') {
    if (!this.videoEl || typeof globalThis.MediaSource === "undefined") {
      return Promise.resolve(false);
    }
    if (!MediaSource.isTypeSupported(mimeCodec)) {
      mimeCodec = 'video/webm; codecs="vp9"';
    }
    if (!MediaSource.isTypeSupported(mimeCodec)) {
      return Promise.resolve(false);
    }
    return new Promise((resolve) => {
      this.mediaSource = new MediaSource();
      this.videoEl.src = URL.createObjectURL(this.mediaSource);
      this.mediaSource.addEventListener("sourceopen", () => {
        try {
          this.sourceBuffer = this.mediaSource.addSourceBuffer(mimeCodec);
          resolve(true);
        } catch {
          resolve(false);
        }
      }, { once: true });
    });
  }

  appendSegment(uint8Segment) {
    if (!this.sourceBuffer || this.sourceBuffer.updating) return false;
    this.sourceBuffer.appendBuffer(uint8Segment);
    return true;
  }

  /** Render a decoded RGB/RGBA frame directly onto Display P3 `<canvas>` via ImageData/WebCodecs. */
  renderRGBAFrame(rgba, width, height) {
    if (!this.canvasEl) return;
    this.canvasEl.width = width;
    this.canvasEl.height = height;
    const ctx = this.canvasEl.getContext("2d", { colorSpace: "display-p3" }) || this.canvasEl.getContext("2d");
    const imgData = new ImageData(rgba, width, height);
    ctx.putImageData(imgData, 0, 0);
  }

  seek(targetMs) {
    if (!this.container) return null;
    return this.container.seekMs(targetMs);
  }
}

/**
 * High-level controller wiring `.omni` file loading, CRC-32 parsing, WebGPU V4 runtime,
 * 48 kHz Stereo Web Audio streaming, MSE video streaming, and Display P3 Canvas rendering.
 */
export class OmniPlayer {
  constructor({ manifestUrl = null, canvas = null, video = null } = {}) {
    this.runtime = new OmniWebGPURuntime({ manifestUrl });
    this.audio = new OmniWebAudioStreamer(this.runtime);
    this.video = new OmniVideoMSEPlayer(this.runtime, video, canvas);
    this.canvas = canvas;
    this.container = null;
  }

  async initialize() {
    return this.runtime.init();
  }

  async loadArrayBuffer(arrayBuffer) {
    const t0 = performance.now();
    this.container = parseOmniContainer(arrayBuffer);
    const parseMs = Math.round((performance.now() - t0) * 100) / 100;

    if (this.container.header.media_type === "audio") {
      this.audio.attachContainer(this.container);
    } else if (this.container.header.media_type === "video") {
      this.video.attachContainer(this.container);
    }

    let svgMarkup = null;
    const svgBytes = this.container.getChunk(ChunkType.VECTOR_SVG);
    if (svgBytes) {
      svgMarkup = new TextDecoder("utf-8").decode(svgBytes);
    }

    return {
      container: this.container,
      parseMs,
      svgMarkup,
    };
  }

  async loadUrl(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed loading ${url}: HTTP ${resp.status}`);
    return this.loadArrayBuffer(await resp.arrayBuffer());
  }

  seek(targetMs) {
    if (!this.container) return null;
    return this.container.seekMs(targetMs);
  }
}
