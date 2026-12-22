/**
 * omni_webgpu_player.js — Thin MV3 extension shim backed by the standalone `web_player/` WebGPU runtime.
 */

export const V4_DECODER_MODELS = Object.freeze({
  IMAGE_PULSE_EM_STEP1: "image_pulse_em_step1",
  IMAGE_PULSE_EM_STEP2: "image_pulse_em_step2",
  IMAGE_PULSE_DECODER: "image_pulse_decoder",
  AUDIO_V4_PREDICTOR: "audio_v4_predictor",
  AUDIO_V7_PRIOR: "audio_v7_prior",
  AUDIO_V7_STEREO_FLOW: "audio_v7_stereo_flow",
  VIDEO_DCVC_UF_DECODER: "video_dcvc_uf_decoder",
  VIDEO_V5_STATIC_REFINER: "video_v5_static_refiner",
});

export function unpackAudioV410BitCodes(blob, nq, tLen) {
  const n = nq * tLen, nGroups = Math.ceil(n / 4);
  if (blob.length < nGroups * 5) throw new Error(`10-bit token payload too short: ${blob.length} < ${nGroups * 5}`);
  const out = new Int32Array(n);
  let outIdx = 0;
  for (let g = 0; g < nGroups; g++) {
    const o = g * 5;
    const p40 = BigInt(blob[o]) | (BigInt(blob[o + 1]) << 8n) | (BigInt(blob[o + 2]) << 16n) | (BigInt(blob[o + 3]) << 24n) | (BigInt(blob[o + 4]) << 32n);
    for (let k = 0; k < 4 && outIdx < n; k++) out[outIdx++] = Number((p40 >> BigInt(10 * k)) & 0x3ffn);
  }
  return out;
}

export async function sha256Hex(arrayBuffer) {
  const digest = await crypto.subtle.digest("SHA-256", arrayBuffer);
  return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

export async function detectWebGPUCapabilities() {
  const caps = { webgpuAvailable: false, shaderF16: false, adapterName: "WASM SIMD CPU" };
  if (typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (adapter) {
        caps.webgpuAvailable = true;
        caps.shaderF16 = adapter.features?.has?.("shader-f16") ?? false;
        caps.adapterName = adapter.info?.description || adapter.info?.architecture || "WebGPU Hardware Adapter";
      }
    } catch { caps.webgpuAvailable = false; }
  }
  return caps;
}
