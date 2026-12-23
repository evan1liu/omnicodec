/**
 * app.js — OmniPlayer native cross-platform desktop player controller.
 */
import { DesktopOmniDecoder, getTauri } from "./desktop_decoder.js";
import { createZoomController, drawFrame, drawWaveform, fmtBytes, fmtSec, renderInspector, renderKvRows } from "./player_ui.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), empty = $("empty-state"), viewport = $("viewport"), canvas = $("canvas");
const zoomBar = $("zoom-bar"), vidBar = $("vid-bar"), vidPlay = $("vid-play"), vidScrub = $("vid-scrub");
const vidTime = $("vid-time"), vidFrame = $("vid-frame"), vidMute = $("vid-mute");
const audioWrap = $("audio-wrap"), audioEl = $("audio-el"), waveCanvas = $("wave-canvas");
const audPlay = $("aud-play"), audScrub = $("aud-scrub"), audTime = $("aud-time"), audMute = $("aud-mute");
const progWrap = $("prog-wrap"), progLbl = $("prog-lbl"), progFill = $("prog-fill");
const statusEl = $("runtime-status"), filePill = $("file-pill"), exportBtn = $("export-btn");
const inspectorBtn = $("inspector-btn"), inspectorEl = $("inspector"), fileIn = $("file-input");

const tauri = getTauri(), decoder = new DesktopOmniDecoder("auto");
let activeKind = null, activeExport = null, vidState = null, rafId = 0, wavePeaks = null, activeBlobUrl = null, decodeBusy = false;
const zoom = createZoomController(viewport, canvas, $("zoom-pct"), () => activeKind);

const setProgress = (msg, pct = null) => {
  statusEl.textContent = msg; progLbl.textContent = msg; progWrap.classList.remove("hidden");
  if (pct !== null && Number.isFinite(pct)) progFill.style.width = `${Math.max(4, Math.min(100, pct))}%`;
};
const clearProgress = () => { progWrap.classList.add("hidden"); progFill.style.width = "0%"; };

function stopPlayback() {
  if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
  if (vidState?.audioEl) { vidState.audioEl.pause(); vidState.audioEl.src = ""; }
  audioEl.pause(); audioEl.removeAttribute("src");
  if (activeBlobUrl) { URL.revokeObjectURL(activeBlobUrl); activeBlobUrl = null; }
  vidState = null; wavePeaks = null; activeExport = null; activeKind = null;
}

function updateAudioUI() {
  const dur = audioEl.duration || 0, cur = audioEl.currentTime || 0, frac = dur > 0 ? cur / dur : 0;
  if (wavePeaks) drawWaveform(waveCanvas, wavePeaks, frac);
  audScrub.value = String(Math.round(frac * 1000));
  audTime.textContent = `${fmtSec(cur)} / ${fmtSec(dur)}`;
  audPlay.textContent = audioEl.paused ? "Play" : "Pause";
}
for (const ev of ["timeupdate", "play", "pause", "ended"]) audioEl.addEventListener(ev, updateAudioUI);
audPlay.onclick = () => (audioEl.paused ? audioEl.play().catch(() => {}) : audioEl.pause());
audScrub.oninput = () => { if (audioEl.duration) { audioEl.currentTime = (Number(audScrub.value) / 1000) * audioEl.duration; updateAudioUI(); } };
audMute.onclick = () => { audioEl.muted = !audioEl.muted; audMute.textContent = audioEl.muted ? "Unmute" : "Mute"; };
waveCanvas.onclick = (e) => { if (!audioEl.duration) return; const r = waveCanvas.getBoundingClientRect(); audioEl.currentTime = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * audioEl.duration; updateAudioUI(); };

function renderVideoFrame(idx) {
  if (!vidState) return;
  const c = Math.max(0, Math.min(vidState.frames.length - 1, idx));
  vidState.curIdx = c; drawFrame(canvas, vidState.frames[c], vidState.width, vidState.height);
  vidScrub.value = String(c);
  vidTime.textContent = `${fmtSec(c / vidState.fps)} / ${fmtSec(vidState.frames.length / vidState.fps)}`;
  vidFrame.textContent = `f${c + 1}/${vidState.frames.length}`;
}

function startVideoLoop() {
  const tick = () => {
    if (!vidState?.playing) return;
    const { frames, fps, audioEl: aEl } = vidState, dur = frames.length / fps;
    let t = aEl && !aEl.paused ? aEl.currentTime : (performance.now() - vidState.t0) / 1000;
    if (t >= dur) { t = 0; vidState.t0 = performance.now(); if (aEl) { aEl.currentTime = 0; aEl.play().catch(() => {}); } }
    const idx = Math.min(frames.length - 1, Math.floor(t * fps));
    if (idx !== vidState.curIdx) renderVideoFrame(idx); else vidTime.textContent = `${fmtSec(t)} / ${fmtSec(dur)}`;
    rafId = requestAnimationFrame(tick);
  };
  rafId = requestAnimationFrame(tick);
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

const seekVideoFrame = (idx) => {
  if (!vidState) return;
  renderVideoFrame(idx); const t = vidState.curIdx / vidState.fps; vidState.t0 = performance.now() - t * 1000;
  if (vidState.audioEl) vidState.audioEl.currentTime = t;
};

vidPlay.onclick = toggleVideoPlay;
$("vid-prev").onclick = () => { if (vidState) { if (vidState.playing) toggleVideoPlay(); seekVideoFrame(vidState.curIdx - 1); } };
$("vid-next").onclick = () => { if (vidState) { if (vidState.playing) toggleVideoPlay(); seekVideoFrame(vidState.curIdx + 1); } };
vidScrub.oninput = () => seekVideoFrame(Number(vidScrub.value));
vidMute.onclick = () => { if (!vidState?.audioEl) return; vidState.audioEl.muted = !vidState.audioEl.muted; vidMute.textContent = vidState.audioEl.muted ? "Unmute" : "Mute"; };

const canvasToPngBytes = async () => new Uint8Array(await (await new Promise((r) => canvas.toBlob(r, "image/png"))).arrayBuffer());

exportBtn.onclick = async () => {
  if (!activeExport) return;
  try {
    const bytes = await activeExport.getBytes();
    if (tauri?.dialog?.save && tauri?.core?.invoke) {
      const target = await tauri.dialog.save({ defaultPath: activeExport.defaultName, filters: [{ name: activeExport.filterName, extensions: [activeExport.ext] }] });
      if (!target) return;
      await tauri.core.invoke("save_export_file", bytes, { headers: { "x-file-path": encodeURIComponent(target) } });
      statusEl.textContent = `Saved ${activeExport.defaultName}`;
    } else {
      const u = URL.createObjectURL(new Blob([bytes])), a = document.createElement("a");
      a.href = u; a.download = activeExport.defaultName; a.click(); setTimeout(() => URL.revokeObjectURL(u), 1000);
    }
  } catch (err) { statusEl.textContent = `Export failed: ${err.message || err}`; }
};

async function handleBytes(u8, fileName = "decoded.omni") {
  if (decodeBusy) return;
  decodeBusy = true; stopPlayback();
  filePill.textContent = fileName; filePill.classList.remove("hidden"); document.title = `${fileName} — OmniPlayer`;
  for (const el of [empty, viewport, zoomBar, vidBar, audioWrap, exportBtn]) el.classList.add("hidden");
  inspectorBtn.classList.remove("hidden");
  try {
    setProgress("Verifying CRC-32 & parsing container…", 6);
    const res = await decoder.decodeOmniBuffer(u8, setProgress, (fr) => {
      viewport.classList.remove("hidden"); drawFrame(canvas, fr.rgba, fr.width, fr.height); zoom.setPreset("fit");
    });
    clearProgress();
    const { parsed } = res, mid = String(parsed.header.model_id || parsed.header.routeName || "");
    $("s-crc").textContent = `OK · ${parsed.crc32Hex}`; $("s-crc").className = "v ok";
    const imgLbl = /v5\.4/i.test(mid) ? "OmniImage-V5.4" : /v5\.3/i.test(mid) ? "OmniImage-V5.3" : "OmniImage-V5.5";
    $("s-codec").textContent = res.kind === "image" ? imgLbl : res.kind === "audio" ? "OmniAudio-V7" : res.kind === "video" ? (/v5\.3/i.test(mid) ? "OmniVideo-V5.3" : "OmniVideo-V5.4") : mid;
    const orig = Number(parsed.header.original_size_bytes || 0), ratio = parsed.compressionRatio ? ` (${parsed.compressionRatio.toFixed(1)}×)` : "";
    $("s-size").textContent = `${fmtBytes(orig)} → ${fmtBytes(parsed.fileBytes)}${ratio}`;
    $("s-ep").textContent = `${decoder.provider.toUpperCase()} · Local Offline`;
    renderInspector($("meta-kv"), $("meta-chunks"), parsed, res);
    const stem = fileName.replace(/\.omni$/i, "");

    if (res.kind === "image") {
      activeKind = "image"; const img = res.image;
      viewport.classList.remove("hidden"); drawFrame(canvas, img.rgba, img.width, img.height); zoomBar.classList.remove("hidden");
      requestAnimationFrame(() => zoom.setPreset("fit"));
      $("s-dims").textContent = `${img.width}×${img.height}`; $("s-time").textContent = `${img.decodeMs.toFixed(0)} ms`;
      exportBtn.textContent = "Export PNG"; exportBtn.classList.remove("hidden");
      activeExport = { defaultName: `${stem}.png`, ext: "png", filterName: "PNG Image", getBytes: canvasToPngBytes };
      statusEl.textContent = `Decoded ${img.width}×${img.height} image offline`;
    } else if (res.kind === "audio") {
      activeKind = "audio"; const a = res.audio; wavePeaks = a.peaks;
      activeBlobUrl = URL.createObjectURL(a.wavBlob); audioEl.src = activeBlobUrl; audioEl.muted = false;
      $("audio-title").textContent = fileName; $("audio-sub").textContent = `48 kHz Stereo · ${a.durationSec.toFixed(2)}s`;
      drawWaveform(waveCanvas, wavePeaks, 0); audTime.textContent = `0:00 / ${fmtSec(a.durationSec)}`; audScrub.value = "0"; audPlay.textContent = "Play"; audMute.textContent = "Mute";
      audioWrap.classList.remove("hidden");
      $("s-dims").textContent = `48 kHz Stereo · ${a.durationSec.toFixed(2)}s`; $("s-time").textContent = `${(a.decodeMs / 1000).toFixed(2)} s`;
      exportBtn.textContent = "Export WAV"; exportBtn.classList.remove("hidden");
      activeExport = { defaultName: `${stem}.wav`, ext: "wav", filterName: "WAV Audio", getBytes: async () => new Uint8Array(await a.wavBlob.arrayBuffer()) };
      statusEl.textContent = "Decoded 48 kHz stereo audio offline";
    } else if (res.kind === "video") {
      activeKind = "video"; const v = res.video; viewport.classList.remove("hidden");
      let syncAudio = null;
      if (v.audio) { activeBlobUrl = URL.createObjectURL(v.audio.wavBlob); syncAudio = new Audio(activeBlobUrl); syncAudio.preload = "auto"; vidMute.textContent = "Mute"; vidMute.classList.remove("hidden"); }
      else vidMute.classList.add("hidden");
      vidState = { ...v, curIdx: 0, playing: true, t0: performance.now(), audioEl: syncAudio };
      vidScrub.max = String(Math.max(0, v.frames.length - 1)); vidPlay.textContent = "Pause"; vidBar.classList.remove("hidden");
      renderVideoFrame(0); requestAnimationFrame(() => zoom.setPreset("fit"));
      $("s-dims").textContent = `${v.width}×${v.height} · ${v.frames.length}f @ ${v.fps.toFixed(0)} fps${v.audio ? " + 48k" : ""}`;
      $("s-time").textContent = `${(v.decodeMs / 1000).toFixed(1)} s`;
      exportBtn.textContent = "Export Frame PNG"; exportBtn.classList.remove("hidden");
      activeExport = { defaultName: `${stem}_frame.png`, ext: "png", filterName: "PNG Image", getBytes: canvasToPngBytes };
      syncAudio?.play().catch(() => {}); startVideoLoop();
      statusEl.textContent = `Decoded ${v.frames.length}f video${v.audio ? " + audio" : ""} offline`;
    } else throw new Error("Unsupported .omni payload route");
  } catch (err) {
    clearProgress(); $("s-crc").textContent = "FAILED"; $("s-crc").className = "v err";
    statusEl.textContent = err.message || String(err); empty.classList.remove("hidden");
    inspectorBtn.classList.add("hidden"); inspectorEl.classList.add("hidden");
  } finally { decodeBusy = false; }
}

async function openFromPath(filePath) {
  if (!filePath || !tauri?.core?.invoke) return;
  try {
    setProgress("Reading local .omni file…", 4);
    const [raw, name] = await Promise.all([tauri.core.invoke("read_omni_file", { path: filePath }), tauri.core.invoke("get_file_name", { path: filePath })]);
    await handleBytes(new Uint8Array(raw), name || "decoded.omni");
  } catch (err) { clearProgress(); statusEl.textContent = `Could not open file: ${err.message || err}`; }
}

async function pickFile() {
  if (tauri?.dialog?.open) {
    const sel = await tauri.dialog.open({ multiple: false, filters: [{ name: "OmniCodec Media (.omni)", extensions: ["omni"] }] });
    if (typeof sel === "string") await openFromPath(sel);
  } else fileIn.click();
}

async function loadSample(name) {
  try { setProgress(`Loading ${name}…`, 5); await handleBytes(await decoder.fetchSample(name, setProgress), name); }
  catch (err) { clearProgress(); statusEl.textContent = `Sample load failed: ${err.message || err}`; }
}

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
$("z-fit").onclick = () => zoom.setPreset("fit"); $("z-100").onclick = () => zoom.setPreset("fixed", 1);
$("z-200").onclick = () => zoom.setPreset("fixed", 2); $("z-400").onclick = () => zoom.setPreset("fixed", 4);
$("z-in").onclick = () => zoom.zoomBy(1.25); $("z-out").onclick = () => zoom.zoomBy(0.8);
inspectorBtn.onclick = () => { const h = inspectorEl.classList.toggle("hidden"); inspectorBtn.classList.toggle("active", !h); if (activeKind === "image" || activeKind === "video") requestAnimationFrame(zoom.apply); };
$("open-btn").onclick = pickFile; $("pick-cta").onclick = pickFile;
$("s-img-btn").onclick = () => loadSample("sample_landscape.omni");
$("s-aud-btn").onclick = () => loadSample("sample_piano.omni");
$("s-vid-btn").onclick = () => loadSample("sample_video.omni");
fileIn.onchange = async () => { const f = fileIn.files?.[0]; if (f) await handleBytes(new Uint8Array(await f.arrayBuffer()), f.name); };
stage.ondragover = (e) => { e.preventDefault(); stage.classList.add("drag"); };
stage.ondragleave = () => stage.classList.remove("drag");
stage.ondrop = async (e) => { e.preventDefault(); stage.classList.remove("drag"); const f = e.dataTransfer?.files?.[0]; if (f) await handleBytes(new Uint8Array(await f.arrayBuffer()), f.name); };
window.addEventListener("resize", () => { if (activeKind === "image" || activeKind === "video") zoom.apply(); });
window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "o") { e.preventDefault(); pickFile(); return; }
  if (e.key === "Escape" && !cacheModal.classList.contains("hidden")) { cacheModal.classList.add("hidden"); return; }
  if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
  if (e.code === "Space" && activeKind === "video") { e.preventDefault(); toggleVideoPlay(); }
  else if (e.code === "Space" && activeKind === "audio") { e.preventDefault(); audPlay.click(); }
  else if (e.key.toLowerCase() === "i" && !inspectorBtn.classList.contains("hidden")) inspectorBtn.click();
  else if (activeKind === "image") { if (e.key === "0") zoom.setPreset("fit"); else if (e.key === "1") zoom.setPreset("fixed", 1); else if (e.key === "2") zoom.setPreset("fixed", 2); else if (e.key === "4") zoom.setPreset("fixed", 4); }
  else if (activeKind === "video") { if (e.key === "ArrowLeft") $("vid-prev").click(); else if (e.key === "ArrowRight") $("vid-next").click(); }
});

async function bootstrap() {
  if (tauri?.event?.listen) await tauri.event.listen("open-omni-file", (ev) => { if (typeof ev.payload === "string") openFromPath(ev.payload); });
  if (tauri?.webview?.getCurrentWebview) {
    await tauri.webview.getCurrentWebview().onDragDropEvent((ev) => {
      const p = ev.payload;
      if (p.type === "over" || p.type === "enter") stage.classList.add("drag");
      else if (p.type === "leave") stage.classList.remove("drag");
      else if (p.type === "drop") { stage.classList.remove("drag"); const f = (p.paths || []).find((x) => x.toLowerCase().endsWith(".omni")) || p.paths?.[0]; if (f) openFromPath(f); }
    });
  }
  await decoder.init((msg) => { statusEl.textContent = msg; });
  if (tauri?.core?.invoke) {
    const pending = await tauri.core.invoke("take_pending_files");
    if (Array.isArray(pending) && pending.length > 0) await openFromPath(pending[0]);
  }
}
bootstrap();
