/**
 * app.js — OmniPlayer native desktop controller: offline 3-modality .omni player,
 * local offline image/audio/video encoder (3 unified presets), and multi-file batch queue.
 */
import { DesktopOmniDecoder, PRESET_QUALITIES, friendlyErrorMessage, getTauri } from "./desktop_decoder.js";
import { createZoomController, drawFrame, drawWaveform, fmtBytes, fmtSec, renderBatchPanel, renderInspector, renderKvRows, rgbaToPngBytes, saveBatchToFolder } from "./player_ui.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), empty = $("empty-state"), viewport = $("viewport"), canvas = $("canvas");
const zoomBar = $("zoom-bar"), vidBar = $("vid-bar"), vidPlay = $("vid-play"), vidScrub = $("vid-scrub");
const vidTime = $("vid-time"), vidFrame = $("vid-frame"), vidMute = $("vid-mute");
const audioWrap = $("audio-wrap"), audioEl = $("audio-el"), waveCanvas = $("wave-canvas");
const audPlay = $("aud-play"), audScrub = $("aud-scrub"), audTime = $("aud-time"), audMute = $("aud-mute");
const progWrap = $("prog-wrap"), progLbl = $("prog-lbl"), progFill = $("prog-fill");
const statusEl = $("runtime-status"), filePill = $("file-pill"), openBtn = $("open-btn"), exportBtn = $("export-btn"), emptyNotice = $("empty-notice");
const inspectorBtn = $("inspector-btn"), inspectorEl = $("inspector"), fileIn = $("file-input");
const batchPanel = $("batch-panel"), batchList = $("batch-list"), batchCount = $("batch-count"), batchSaveBtn = $("batch-save-all"), toolbarPresets = $("toolbar-presets");

const PHOTO_EXTS = new Set(["png", "jpg", "jpeg", "webp", "heic", "heif", "avif", "bmp", "gif", "tif", "tiff"]);
const AUDIO_EXTS = new Set(["wav", "mp3", "flac", "m4a", "aac", "ogg", "opus", "aiff", "aif", "caf"]);
const VIDEO_EXTS = new Set(["mp4", "mov", "m4v", "mkv", "webm", "avi", "ts", "mts"]);

const tauri = getTauri(), decoder = new DesktopOmniDecoder("auto");
let selectedPreset = "balanced", activeKind = null, activeExport = null, activeLocalSrc = null;
let vidState = null, rafId = 0, wavePeaks = null, activeBlobUrl = null, busy = false, batchItems = [], activeItemId = null, nextId = 1;
const zoom = createZoomController(viewport, canvas, $("zoom-pct"), () => activeKind);

const fileExt = (n) => (n.includes(".") ? n.split(".").pop().toLowerCase() : "");
const fileStem = (n) => n.replace(/\.[^.]+$/, "");
const setProgress = (msg, pct = null) => {
  statusEl.textContent = msg; progLbl.textContent = msg; progWrap.classList.remove("hidden");
  if (pct !== null && Number.isFinite(pct)) progFill.style.width = `${Math.max(4, Math.min(100, pct))}%`;
};
const clearProgress = () => { progWrap.classList.add("hidden"); progWrap.classList.remove("top"); progFill.style.width = "0%"; };

function stopPlayback() {
  if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  if (vidState?.audioEl) { vidState.audioEl.pause(); vidState.audioEl.src = ""; }
  audioEl.pause(); audioEl.removeAttribute("src");
  if (activeBlobUrl) { URL.revokeObjectURL(activeBlobUrl); activeBlobUrl = null; }
  vidState = null; wavePeaks = null; activeExport = null; activeKind = null;
}

function resetToEmpty(keepCrc = false, notice = "", isErr = false) {
  stopPlayback(); activeLocalSrc = null;
  for (const el of [viewport, zoomBar, vidBar, audioWrap, exportBtn, inspectorBtn, inspectorEl, openBtn, filePill, toolbarPresets]) el.classList.add("hidden");
  empty.classList.remove("hidden"); document.title = "OmniPlayer";
  emptyNotice.textContent = notice; emptyNotice.className = isErr ? "notice err" : "notice"; emptyNotice.classList.toggle("hidden", !notice);
  if (!keepCrc) { $("s-crc").textContent = "—"; $("s-crc").className = "v"; }
}

function updateAudioUI() {
  const dur = audioEl.duration || 0, cur = audioEl.currentTime || 0, frac = dur > 0 ? cur / dur : 0;
  if (wavePeaks) drawWaveform(waveCanvas, wavePeaks, frac);
  audScrub.value = String(Math.round(frac * 1000)); audTime.textContent = `${fmtSec(cur)} / ${fmtSec(dur)}`;
  audPlay.textContent = audioEl.paused ? "Play" : "Pause";
}
for (const ev of ["timeupdate", "play", "pause", "ended"]) audioEl.addEventListener(ev, updateAudioUI);
audPlay.onclick = () => (audioEl.paused ? audioEl.play().catch(() => {}) : audioEl.pause());
audScrub.oninput = () => { if (audioEl.duration) { audioEl.currentTime = (Number(audScrub.value) / 1000) * audioEl.duration; updateAudioUI(); } };
audMute.onclick = () => { audioEl.muted = !audioEl.muted; audMute.textContent = audioEl.muted ? "Unmute" : "Mute"; };
waveCanvas.onclick = (e) => { if (!audioEl.duration) return; const r = waveCanvas.getBoundingClientRect(); audioEl.currentTime = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * audioEl.duration; updateAudioUI(); };

function renderVideoFrame(idx) {
  if (!vidState || !vidState.frames.length) return;
  const c = Math.max(0, Math.min(vidState.frames.length - 1, idx)), tot = Math.max(vidState.frames.length, vidState.totalEst || 0);
  vidState.curIdx = c; drawFrame(canvas, vidState.frames[c], vidState.width, vidState.height);
  vidScrub.value = String(c); vidTime.textContent = `${fmtSec(c / vidState.fps)} / ${fmtSec(tot / vidState.fps)}`;
  vidFrame.textContent = vidState.streaming ? `${c + 1} / ${vidState.frames.length} (of ${tot})` : `${c + 1} / ${vidState.frames.length}`;
}

function startVideoLoop() {
  if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  const tick = () => {
    if (!vidState?.playing) { rafId = 0; return; }
    const { frames, fps, audioEl: aEl, streaming } = vidState, dur = frames.length / fps, totDur = Math.max(frames.length, vidState.totalEst || 0) / fps;
    let t = aEl && !aEl.paused ? aEl.currentTime : (performance.now() - vidState.t0) / 1000;
    if (streaming) {
      const maxT = Math.max(0, (frames.length - 1) / fps);
      if (t > maxT) { t = maxT; vidState.t0 = performance.now() - t * 1000; }
    } else if (t >= dur) {
      t = 0; vidState.t0 = performance.now();
      if (aEl) { aEl.currentTime = 0; aEl.play().catch(() => {}); }
    }
    const idx = Math.min(frames.length - 1, Math.floor(t * fps));
    if (idx !== vidState.curIdx) renderVideoFrame(idx); else vidTime.textContent = `${fmtSec(t)} / ${fmtSec(totDur)}`;
    rafId = requestAnimationFrame(tick);
  };
  rafId = requestAnimationFrame(tick);
}

function pushLiveVideoFrame(fr) {
  if (fr?.reset) { stopPlayback(); viewport.classList.add("hidden"); vidBar.classList.add("hidden"); progWrap.classList.remove("top"); return; }
  if (!vidState || !vidState.streaming) {
    activeKind = "video"; empty.classList.add("hidden"); viewport.classList.remove("hidden"); vidBar.classList.remove("hidden");
    vidMute.classList.add("hidden"); progWrap.classList.add("top");
    vidState = { width: fr.width, height: fr.height, fps: fr.fps || 30, frames: [fr.rgba], totalEst: fr.total || 1, streaming: true, curIdx: 0, playing: true, t0: performance.now(), audioEl: null };
    vidScrub.max = "0"; vidPlay.textContent = "Pause";
    renderVideoFrame(0); requestAnimationFrame(() => zoom.setPreset("fit")); startVideoLoop();
  } else {
    vidState.frames.push(fr.rgba); if (fr.total) vidState.totalEst = Math.max(vidState.totalEst, fr.total);
    vidScrub.max = String(vidState.frames.length - 1);
    vidFrame.textContent = `${vidState.curIdx + 1} / ${vidState.frames.length} (of ${Math.max(vidState.frames.length, vidState.totalEst)})`;
  }
}

function toggleVideoPlay() {
  if (!vidState) return;
  vidState.playing = !vidState.playing; vidPlay.textContent = vidState.playing ? "Pause" : "Play";
  if (vidState.playing) {
    vidState.t0 = performance.now() - (vidState.curIdx / vidState.fps) * 1000;
    if (vidState.audioEl) { vidState.audioEl.currentTime = vidState.curIdx / vidState.fps; vidState.audioEl.play().catch(() => {}); }
    startVideoLoop();
  } else vidState.audioEl?.pause();
}

const seekVideoFrame = (idx) => { if (!vidState) return; renderVideoFrame(idx); const t = vidState.curIdx / vidState.fps; vidState.t0 = performance.now() - t * 1000; if (vidState.audioEl) vidState.audioEl.currentTime = t; };
vidPlay.onclick = toggleVideoPlay;
$("vid-prev").onclick = () => { if (vidState) { if (vidState.playing) toggleVideoPlay(); seekVideoFrame(vidState.curIdx - 1); } };
$("vid-next").onclick = () => { if (vidState) { if (vidState.playing) toggleVideoPlay(); seekVideoFrame(vidState.curIdx + 1); } };
vidScrub.oninput = () => seekVideoFrame(Number(vidScrub.value));
vidMute.onclick = () => { if (!vidState?.audioEl) return; vidState.audioEl.muted = !vidState.audioEl.muted; vidMute.textContent = vidState.audioEl.muted ? "Unmute" : "Mute"; };

function buildExportSpec(res, fileName) {
  const stem = fileStem(fileName);
  if (res.encoded && res.omniBytes) return { label: "Save .omni", defaultName: `${stem}.omni`, ext: "omni", filterName: "OmniCodec Media", getBytes: async () => res.omniBytes };
  if (res.kind === "image") return { label: "Export PNG", defaultName: `${stem}.png`, ext: "png", filterName: "PNG Image", getBytes: () => rgbaToPngBytes(res.image.rgba, res.image.width, res.image.height) };
  if (res.kind === "audio") return { label: "Export WAV", defaultName: `${stem}.wav`, ext: "wav", filterName: "WAV Audio", getBytes: async () => new Uint8Array(await res.audio.wavBlob.arrayBuffer()) };
  if (res.kind === "video") return { label: "Export Frame PNG", defaultName: `${stem}_frame.png`, ext: "png", filterName: "PNG Image", getBytes: () => rgbaToPngBytes(res.video.frames[vidState?.curIdx || 0], res.video.width, res.video.height) };
  return null;
}

function presentResult(res, fileName, localSrc = null) {
  const reuseStream = res.kind === "video" && vidState?.streaming && vidState.width === res.video.width && vidState.height === res.video.height;
  if (!reuseStream) stopPlayback();
  activeLocalSrc = localSrc;
  empty.classList.add("hidden"); openBtn.classList.remove("hidden"); inspectorBtn.classList.remove("hidden");
  for (const el of reuseStream ? [zoomBar, audioWrap, exportBtn] : [viewport, zoomBar, vidBar, audioWrap, exportBtn]) el.classList.add("hidden");
  toolbarPresets.classList.toggle("hidden", !localSrc);
  filePill.textContent = fileName; filePill.classList.remove("hidden"); document.title = `${fileName} — OmniPlayer`;

  const { parsed } = res, mid = String(parsed.header.model_id || parsed.header.routeName || "");
  $("s-crc").textContent = `OK (${parsed.crc32Hex})`; $("s-crc").className = "v ok";
  const imgLbl = /v5\.4/i.test(mid) ? "OmniImage-V5.4" : /v5\.3/i.test(mid) ? "OmniImage-V5.3" : "OmniImage-V5.5";
  $("s-codec").textContent = res.kind === "image" ? imgLbl : res.kind === "audio" ? "OmniAudio-V7" : res.kind === "video" ? (/v5\.3/i.test(mid) ? "OmniVideo-V5.3" : "OmniVideo-V5.4") : mid;
  const orig = Number(parsed.header.original_size_bytes || res.origBytes || 0), ratio = parsed.compressionRatio ? ` (${parsed.compressionRatio.toFixed(1)}×)` : "";
  $("s-size").textContent = `${fmtBytes(orig)} → ${fmtBytes(parsed.fileBytes)}${ratio}`;
  $("s-ep").textContent = decoder.provider === "native" ? "Native Engine (Offline)" : decoder.provider === "webgpu" ? "GPU Accelerated (Offline)" : "Local Offline";
  renderInspector($("meta-kv"), $("meta-chunks"), parsed, res);

  activeExport = buildExportSpec(res, fileName);
  if (activeExport) { exportBtn.textContent = activeExport.label; exportBtn.classList.remove("hidden"); }

  if (res.kind === "image") {
    activeKind = "image"; const img = res.image;
    viewport.classList.remove("hidden"); drawFrame(canvas, img.rgba, img.width, img.height); zoomBar.classList.remove("hidden");
    requestAnimationFrame(() => zoom.setPreset("fit"));
    $("s-dims").textContent = `${img.width}×${img.height}`; $("s-time").textContent = `${img.decodeMs.toFixed(0)} ms`;
    statusEl.textContent = res.encoded ? `Compressed ${fileName} → ${fmtBytes(parsed.fileBytes)}${ratio} (${img.psnrDb.toFixed(1)} dB)` : `Opened ${img.width}×${img.height} image`;
  } else if (res.kind === "audio") {
    activeKind = "audio"; const a = res.audio; wavePeaks = a.peaks;
    activeBlobUrl = URL.createObjectURL(a.wavBlob); audioEl.src = activeBlobUrl; audioEl.muted = false;
    $("audio-title").textContent = fileName; $("audio-sub").textContent = `48 kHz Stereo, ${a.durationSec.toFixed(2)}s`;
    drawWaveform(waveCanvas, wavePeaks, 0); audTime.textContent = `0:00 / ${fmtSec(a.durationSec)}`; audScrub.value = "0"; audPlay.textContent = "Play"; audMute.textContent = "Mute";
    audioWrap.classList.remove("hidden");
    $("s-dims").textContent = `48 kHz Stereo, ${a.durationSec.toFixed(2)}s`;
    $("s-time").textContent = `${((res.encoded && res.encodeMs ? res.encodeMs : a.decodeMs) / 1000).toFixed(2)} s`;
    statusEl.textContent = res.encoded ? `Compressed ${fileName} → ${fmtBytes(parsed.fileBytes)}${ratio}${res.kbps ? ` (${res.kbps.toFixed(0)} kbps)` : ""}` : "Opened 48 kHz stereo audio";
  } else if (res.kind === "video") {
    activeKind = "video"; const v = res.video; viewport.classList.remove("hidden");
    let syncAudio = null;
    if (v.audio) { activeBlobUrl = URL.createObjectURL(v.audio.wavBlob); syncAudio = new Audio(activeBlobUrl); syncAudio.preload = "auto"; vidMute.textContent = "Mute"; vidMute.classList.remove("hidden"); }
    else vidMute.classList.add("hidden");
    const keepIdx = reuseStream ? Math.min(v.frames.length - 1, vidState.curIdx) : 0, keepPlay = reuseStream ? vidState.playing : true;
    vidState = { ...v, totalEst: v.frames.length, streaming: false, curIdx: keepIdx, playing: keepPlay, t0: performance.now() - (keepIdx / v.fps) * 1000, audioEl: syncAudio };
    vidScrub.max = String(Math.max(0, v.frames.length - 1)); vidPlay.textContent = keepPlay ? "Pause" : "Play"; vidBar.classList.remove("hidden");
    renderVideoFrame(keepIdx); if (!reuseStream) requestAnimationFrame(() => zoom.setPreset("fit"));
    $("s-dims").textContent = `${v.width}×${v.height}, ${v.frames.length}f @ ${v.fps.toFixed(0)} fps${v.audio ? " + 48k" : ""}`;
    $("s-time").textContent = `${((res.encoded && res.encodeMs ? res.encodeMs : v.decodeMs) / 1000).toFixed(1)} s`;
    if (syncAudio) { syncAudio.currentTime = keepIdx / v.fps; if (keepPlay) syncAudio.play().catch(() => {}); }
    if (keepPlay) startVideoLoop();
    statusEl.textContent = res.encoded ? `Compressed ${fileName} → ${fmtBytes(parsed.fileBytes)}${ratio} (${v.frames.length} frames)` : `Opened ${v.frames.length}-frame video${v.audio ? " with audio" : ""}`;
  }
}

const isMediaSourceExt = (ext) => PHOTO_EXTS.has(ext) || AUDIO_EXTS.has(ext) || VIDEO_EXTS.has(ext);

async function processEntry(entry, showLiveFrames) {
  const ext = fileExt(entry.name);
  const drawLive = showLiveFrames ? pushLiveVideoFrame : () => {};
  if (isMediaSourceExt(ext)) {
    try {
      const res = PHOTO_EXTS.has(ext)
        ? await decoder.encodePhotoToOmni(entry, { preset: selectedPreset }, setProgress)
        : AUDIO_EXTS.has(ext)
          ? await decoder.encodeAudioFileToOmni(entry, { preset: selectedPreset }, setProgress)
          : await decoder.encodeVideoFileToOmni(entry, { preset: selectedPreset }, setProgress, drawLive);
      const origSize = entry.origBytes || entry.bytes?.length || res.origBytes || 0;
      const ratio = res.parsed.compressionRatio ? ` (${res.parsed.compressionRatio.toFixed(1)}×)` : "";
      const localSrc = { path: entry.path, bytes: entry.bytes, name: entry.name, origBytes: origSize };
      return { status: "done", res, localSrc, exportSpec: buildExportSpec(res, entry.name), summary: `${fmtBytes(origSize)} → ${fmtBytes(res.parsed.fileBytes)}${ratio}` };
    } catch (err) { return { status: "error", summary: friendlyErrorMessage(err) }; }
  }
  if (ext !== "omni") return { status: "warn", summary: `Unsupported file type (.${ext || "unknown"}) — drop .omni, image, audio, or video` };
  let crcHex = null;
  try {
    const u8 = entry.bytes || new Uint8Array(await tauri.core.invoke("read_local_file", { path: entry.path }));
    setProgress(`Opening ${entry.name}…`, 6);
    const res = await decoder.decodeOmniBuffer(u8, setProgress, drawLive);
    if (res.parsed?.crcVerified) crcHex = res.parsed.crc32Hex;
    if (res.kind === "unknown") {
      const mid = String(res.parsed?.header?.model_id || res.parsed?.header?.routeName || "unknown");
      return { status: "warn", crcHex, parsed: res.parsed, summary: `Unsupported legacy pre-v1.0 format (${mid}) — re-encode with OmniCodec v1.0` };
    }
    const dim = res.kind === "image" ? `${res.image.width}×${res.image.height}` : res.kind === "audio" ? `${res.audio.durationSec.toFixed(1)}s stereo` : `${res.video.frames.length}f video`;
    return { status: "done", res, exportSpec: buildExportSpec(res, entry.name), summary: `Opened (${dim})` };
  } catch (err) { return { status: "error", crcHex, summary: friendlyErrorMessage(err) }; }
}

const syncBatchUI = () => {
  batchPanel.classList.toggle("hidden", batchItems.length < 2);
  if (batchItems.length >= 2) renderBatchPanel(batchList, batchCount, batchSaveBtn, batchItems, activeItemId, (it) => { activeItemId = it.id; presentResult(it.res, it.name, it.localSrc || null); syncBatchUI(); });
};

async function runInputs(entries) {
  if (!entries.length || busy) return;
  busy = true;
  const isBatch = entries.length > 1;
  stopPlayback(); emptyNotice.classList.add("hidden"); empty.classList.add("hidden");
  for (const el of [viewport, zoomBar, vidBar, audioWrap, exportBtn, inspectorBtn, inspectorEl]) el.classList.add("hidden");
  openBtn.classList.remove("hidden");
  filePill.textContent = isBatch ? `${entries.length} files` : entries[0].name; filePill.classList.remove("hidden");
  document.title = `${entries[0].name} — OmniPlayer`;
  toolbarPresets.classList.toggle("hidden", isBatch || !isMediaSourceExt(fileExt(entries[0].name)));
  batchItems = entries.map((e) => ({ id: nextId++, ...e, mode: isMediaSourceExt(fileExt(e.name)) ? "ENCODE" : fileExt(e.name) === "omni" ? "DECODE" : "SKIP", status: "queued", summary: "Queued" }));
  activeItemId = null; syncBatchUI();
  let shownFirst = false;
  try {
    for (const it of batchItems) {
      it.status = "working"; it.summary = it.mode === "ENCODE" ? "Compressing…" : it.mode === "DECODE" ? "Opening…" : "Checking…";
      syncBatchUI();
      const out = await processEntry(it, !isBatch);
      Object.assign(it, out); syncBatchUI();
      if (out.status === "done" && !shownFirst) {
        shownFirst = true; activeItemId = it.id; presentResult(out.res, it.name, out.localSrc || null); syncBatchUI();
      } else if (!isBatch && out.status !== "done") {
        if (out.crcHex) {
          $("s-crc").textContent = `OK (${out.crcHex})`; $("s-crc").className = "v ok";
          const h = out.parsed?.header || {};
          $("s-codec").textContent = String(h.model_id || h.routeName || "Legacy Pre-v1.0");
          $("s-size").textContent = `${fmtBytes(h.original_size_bytes)} → ${fmtBytes(out.parsed?.fileBytes)}`;
          resetToEmpty(true, out.summary, false);
        } else {
          resetToEmpty(false, out.summary, out.status === "error");
          if (out.status === "error") { $("s-crc").textContent = "FAILED"; $("s-crc").className = "v err"; }
        }
        statusEl.textContent = out.summary;
      }
    }
    if (isBatch) {
      const ok = batchItems.filter((x) => x.status === "done").length;
      statusEl.textContent = `Batch complete: ${ok}/${batchItems.length} succeeded`;
    }
  } finally { clearProgress(); busy = false; }
}

async function openFromPaths(paths) {
  if (!paths?.length || !tauri?.core?.invoke) return;
  const entries = await Promise.all(paths.map(async (p) => {
    const [name, origBytes] = await Promise.all([
      tauri.core.invoke("get_file_name", { path: p }),
      tauri.core.invoke("get_file_size", { path: p }).catch(() => 0),
    ]);
    return { path: p, name, origBytes: Number(origBytes || 0) };
  }));
  await runInputs(entries);
}

async function pickFiles() {
  if (tauri?.dialog?.open) {
    const sel = await tauri.dialog.open({ multiple: true });
    const list = Array.isArray(sel) ? sel : typeof sel === "string" ? [sel] : [];
    if (list.length) await openFromPaths(list);
  } else fileIn.click();
}

exportBtn.onclick = async () => {
  if (!activeExport) return;
  try {
    const bytes = await activeExport.getBytes();
    if (tauri?.dialog?.save && tauri?.core?.invoke) {
      const target = await tauri.dialog.save({ defaultPath: activeExport.defaultName, filters: [{ name: activeExport.filterName, extensions: [activeExport.ext] }] });
      if (!target) return;
      await tauri.core.invoke("save_export_file", bytes, { headers: { "x-file-path": encodeURIComponent(target) } });
      statusEl.textContent = `Saved ${activeExport.defaultName}`;
    } else { const u = URL.createObjectURL(new Blob([bytes])), a = document.createElement("a"); a.href = u; a.download = activeExport.defaultName; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000); }
  } catch (err) { statusEl.textContent = `Export failed: ${err.message || err}`; }
};

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.onclick = async () => {
    const p = btn.dataset.preset;
    if (!PRESET_QUALITIES[p]) return;
    selectedPreset = p;
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", b.dataset.preset === p));
    if (activeLocalSrc && !busy && batchItems.length <= 1) await runInputs([activeLocalSrc]);
  };
});

batchSaveBtn.onclick = () => saveBatchToFolder(batchItems, tauri, (m) => { statusEl.textContent = m; });
$("batch-clear").onclick = () => { if (busy) return; batchItems = []; activeItemId = null; syncBatchUI(); resetToEmpty(false); statusEl.textContent = "Ready"; };

const cacheModal = $("cache-modal");
async function refreshCacheModal() {
  if (!tauri?.core?.invoke) return;
  const info = await tauri.core.invoke("get_cache_info");
  renderKvRows($("cache-kv"), [["Cached Files", String(info.cachedFiles)], ["Cache Size", fmtBytes(info.totalBytes)], ["Cache Folder", info.cacheDir], ["Custom Local Dir", info.customDir || "Not set (Hugging Face cache)"]], true);
  $("cache-reset-dir").classList.toggle("hidden", !info.customDir);
}
$("cache-btn").onclick = async () => { await refreshCacheModal(); cacheModal.classList.remove("hidden"); };
$("cache-close").onclick = () => cacheModal.classList.add("hidden");
cacheModal.onclick = (e) => { if (e.target === cacheModal) cacheModal.classList.add("hidden"); };
$("cache-pick-dir").onclick = async () => { const d = await tauri?.dialog?.open?.({ directory: true, multiple: false, title: "Select exported_decoders folder" }); if (typeof d === "string") { await tauri.core.invoke("set_custom_models_dir", { dir: d }); await refreshCacheModal(); statusEl.textContent = "Using local models folder"; } };
$("cache-reset-dir").onclick = async () => { await tauri.core.invoke("set_custom_models_dir", { dir: null }); await refreshCacheModal(); };
$("cache-clear").onclick = async () => { const n = await tauri.core.invoke("clear_model_cache"); await refreshCacheModal(); statusEl.textContent = `Cleared ${fmtBytes(n)} from cache`; };
$("z-fit").onclick = () => zoom.setPreset("fit"); $("z-100").onclick = () => zoom.setPreset("fixed", 1); $("z-200").onclick = () => zoom.setPreset("fixed", 2); $("z-400").onclick = () => zoom.setPreset("fixed", 4); $("z-in").onclick = () => zoom.zoomBy(1.25); $("z-out").onclick = () => zoom.zoomBy(0.8);
inspectorBtn.onclick = () => { const h = inspectorEl.classList.toggle("hidden"); inspectorBtn.classList.toggle("active", !h); if (activeKind === "image" || activeKind === "video") requestAnimationFrame(zoom.apply); };
openBtn.onclick = pickFiles; $("pick-cta").onclick = pickFiles;
fileIn.onchange = async () => { const fs = Array.from(fileIn.files || []); if (fs.length) await runInputs(await Promise.all(fs.map(async (f) => ({ bytes: new Uint8Array(await f.arrayBuffer()), name: f.name, origBytes: f.size })))); fileIn.value = ""; };
stage.ondragover = (e) => { e.preventDefault(); stage.classList.add("drag"); };
stage.ondragleave = () => stage.classList.remove("drag");
stage.ondrop = async (e) => { e.preventDefault(); stage.classList.remove("drag"); const fs = Array.from(e.dataTransfer?.files || []); if (fs.length) await runInputs(await Promise.all(fs.map(async (f) => ({ bytes: new Uint8Array(await f.arrayBuffer()), name: f.name, origBytes: f.size })))); };
window.addEventListener("resize", () => { if (activeKind === "image" || activeKind === "video") zoom.apply(); });
window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "o") { e.preventDefault(); pickFiles(); return; }
  if (e.key === "Escape" && !cacheModal.classList.contains("hidden")) { cacheModal.classList.add("hidden"); return; }
  if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.code === "Space" && activeKind === "video") { e.preventDefault(); toggleVideoPlay(); }
  else if (e.code === "Space" && activeKind === "audio") { e.preventDefault(); audPlay.click(); }
  else if (e.key.toLowerCase() === "i" && !inspectorBtn.classList.contains("hidden")) inspectorBtn.click();
  else if (activeKind === "image") { if (e.key === "0") zoom.setPreset("fit"); else if (e.key === "1") zoom.setPreset("fixed", 1); else if (e.key === "2") zoom.setPreset("fixed", 2); else if (e.key === "4") zoom.setPreset("fixed", 4); }
  else if (activeKind === "video") { if (e.key === "ArrowLeft") $("vid-prev").click(); else if (e.key === "ArrowRight") $("vid-next").click(); }
});

async function bootstrap() {
  if (tauri?.event?.listen) {
    await tauri.event.listen("open-files", (ev) => { const ps = Array.isArray(ev.payload) ? ev.payload : typeof ev.payload === "string" ? [ev.payload] : []; if (ps.length) openFromPaths(ps); });
    await tauri.event.listen("open-omni-file", (ev) => { if (typeof ev.payload === "string") openFromPaths([ev.payload]); });
  }
  if (tauri?.webview?.getCurrentWebview) {
    await tauri.webview.getCurrentWebview().onDragDropEvent((ev) => {
      const p = ev.payload;
      if (p.type === "over" || p.type === "enter") stage.classList.add("drag");
      else if (p.type === "leave") stage.classList.remove("drag");
      else if (p.type === "drop") { stage.classList.remove("drag"); if (p.paths?.length) openFromPaths(p.paths); }
    });
  }
  await decoder.init((msg) => { statusEl.textContent = msg; });
  if (tauri?.core?.invoke) {
    const pending = await tauri.core.invoke("take_pending_files");
    if (Array.isArray(pending) && pending.length > 0) await openFromPaths(pending);
  }
}
bootstrap();
