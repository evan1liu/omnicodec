/**
 * player_ui.js — Canvas rendering, zoom/pan, waveform, inspector, and batch queue UI for OmniPlayer.
 */
export const fmtBytes = (n) => (!n ? "—" : n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(2)} MB`);
export const fmtSec = (s) => (!Number.isFinite(s) || s < 0 ? "0:00" : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`);

export function drawFrame(canvas, rgba, w, h) {
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas._omniCtx || (canvas._omniCtx = canvas.getContext("2d", { colorSpace: "display-p3" }) || canvas.getContext("2d"));
  ctx.putImageData(new ImageData(rgba, w, h), 0, 0);
}

export async function rgbaToPngBytes(rgba, w, h) {
  const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
  cv.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
  const b = await new Promise((res) => cv.toBlob(res, "image/png"));
  return new Uint8Array(await b.arrayBuffer());
}

export function drawWaveform(waveCanvas, peaks, frac = 0) {
  const ctx = waveCanvas._omniCtx || (waveCanvas._omniCtx = waveCanvas.getContext("2d")), W = waveCanvas.width, H = waveCanvas.height, mid = H / 2, bw = W / peaks.length;
  let maxP = 0.12; for (let i = 0; i < peaks.length; i++) if (peaks[i] > maxP) maxP = peaks[i];
  ctx.clearRect(0, 0, W, H);
  for (let i = 0; i < peaks.length; i++) {
    const h = Math.max(3, (peaks[i] / maxP) * (H - 18));
    ctx.fillStyle = i / peaks.length <= frac ? "#3b82f6" : "#303647";
    ctx.fillRect(i * bw + 0.5, mid - h / 2, Math.max(1.5, bw - 1), h);
  }
}

export function createZoomController(viewport, canvas, zoomPctEl, getKind) {
  const st = { mode: "fit", scale: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0, ox: 0, oy: 0 };
  const fitScale = () => {
    if (!canvas.width || !canvas.height) return 1;
    return Math.min(Math.max(120, viewport.clientWidth - 36) / canvas.width, Math.max(120, viewport.clientHeight - (getKind() === "video" ? 136 : 68)) / canvas.height, 1);
  };
  const apply = () => {
    const s = st.mode === "fit" ? fitScale() : st.scale; st.scale = s;
    if (st.mode === "fit") { st.tx = 0; st.ty = 0; }
    canvas.style.transform = `translate(${st.tx}px, ${st.ty}px) scale(${s})`;
    canvas.classList.toggle("pixelated", s >= 1.99);
    viewport.classList.toggle("pannable", getKind() === "image" && st.mode !== "fit");
    zoomPctEl.textContent = st.mode === "fit" ? `Fit (${Math.round(s * 100)}%)` : `${Math.round(s * 100)}%`;
    for (const [id, ok] of [["z-fit", st.mode === "fit"], ["z-100", st.mode === "fixed" && Math.abs(s - 1) < 0.02], ["z-200", st.mode === "fixed" && Math.abs(s - 2) < 0.02], ["z-400", st.mode === "fixed" && Math.abs(s - 4) < 0.02]])
      document.getElementById(id)?.classList.toggle("active", ok);
  };
  const setPreset = (mode, scale = 1) => { st.mode = mode; st.scale = scale; st.tx = 0; st.ty = 0; apply(); };
  const zoomBy = (f) => { st.scale = Math.max(0.1, Math.min(16, (st.mode === "fit" ? fitScale() : st.scale) * f)); st.mode = "fixed"; apply(); };
  viewport.addEventListener("pointerdown", (e) => {
    if (getKind() !== "image" || st.mode === "fit" || e.button !== 0) return;
    Object.assign(st, { dragging: true, sx: e.clientX, sy: e.clientY, ox: st.tx, oy: st.ty });
    viewport.classList.add("panning"); viewport.setPointerCapture(e.pointerId);
  });
  viewport.addEventListener("pointermove", (e) => { if (st.dragging) { st.tx = st.ox + (e.clientX - st.sx); st.ty = st.oy + (e.clientY - st.sy); apply(); } });
  const endPan = () => { st.dragging = false; viewport.classList.remove("panning"); };
  viewport.addEventListener("pointerup", endPan); viewport.addEventListener("pointercancel", endPan);
  viewport.addEventListener("wheel", (e) => { if (getKind() === "image") { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15); } }, { passive: false });
  return { apply, setPreset, zoomBy };
}

export function renderKvRows(el, rows, mono = false) {
  el.innerHTML = "";
  for (const [k, v] of rows) {
    const d = document.createElement("div"); d.className = "kv";
    const ks = document.createElement("span"); ks.className = "k"; ks.textContent = k;
    const vs = document.createElement("span"); vs.className = mono ? "v mono" : "v"; vs.textContent = v;
    d.append(ks, vs); el.appendChild(d);
  }
}

export function renderInspector(kvEl, chunksEl, parsed, res) {
  const h = parsed.header || {}, ex = h.extra || {}, icc = parsed.getChunkByType(13), alpha = parsed.getChunkByType(11), hdr = parsed.getChunkByType(14);
  let iccDesc = "sRGB (default)";
  if (icc?.length) {
    const txt = new TextDecoder("latin1").decode(icc);
    iccDesc = `${/Display P3/i.test(txt) ? "Display P3" : /Adobe RGB/i.test(txt) ? "Adobe RGB" : /2020/i.test(txt) ? "Rec. 2020" : "Embedded ICC"} (${fmtBytes(icc.length)})`;
  }
  const rows = [
    ["Container", `OMNI v${parsed.version}`], ["CRC-32", `0x${parsed.crc32Hex} (OK)`],
    ["Route", `${h.mediaType || res.kind} (${h.routeName || h.route})`], ["Model ID", h.model_id || "—"],
    ["Original Format", h.original_format ? h.original_format.toUpperCase() : "—"],
    ["Original → .omni", `${fmtBytes(h.original_size_bytes)} → ${fmtBytes(parsed.fileBytes)}`],
    ["Compression Ratio", parsed.compressionRatio ? `${parsed.compressionRatio.toFixed(2)}×` : "—"],
    ["Color Profile", iccDesc], ["Alpha", alpha ? `Straight Alpha (${fmtBytes(alpha.length)})` : "Opaque"],
  ];
  if (hdr) rows.push(["HDR Metadata", fmtBytes(hdr.length)]);
  if (ex.pulse_qp !== undefined) rows.push(["PULSE QP", String(ex.pulse_qp)]);
  if (ex.bpp !== undefined) rows.push(["Bits / Pixel", `${ex.bpp} bpp`]);
  if (res.image?.psnrDb) rows.push(["PSNR", `${res.image.psnrDb.toFixed(2)} dB`]);
  if (parsed.videoSummary) rows.push(["Video GOPs", `${parsed.videoSummary.gopCount} (QP ${parsed.videoSummary.qp})`], ["Soundtrack", parsed.videoSummary.hasAudioTrack ? "48 kHz Stereo OAV7" : "None"]);
  renderKvRows(kvEl, rows);
  chunksEl.innerHTML = "";
  for (const c of parsed.chunks) {
    const r = document.createElement("div"); r.className = "chunk-row";
    const l = document.createElement("span"); l.textContent = `#${c.index} ${c.chunkTypeName}${c.compressed ? " (zstd)" : ""}`;
    const v = document.createElement("span"); v.textContent = fmtBytes(c.storedLength);
    r.append(l, v); chunksEl.appendChild(r);
  }
}

export function renderBatchPanel(listEl, countEl, saveBtn, items, activeId, onSelect) {
  const doneCount = items.filter((it) => it.status === "done").length;
  countEl.textContent = `Batch (${doneCount} / ${items.length} done)`;
  saveBtn.disabled = doneCount === 0;
  listEl.innerHTML = "";
  for (const it of items) {
    const row = document.createElement("div");
    row.className = `batch-row ${it.status}${it.id === activeId ? " selected" : ""}`;
    const tag = document.createElement("span"); tag.className = "b-tag"; tag.textContent = it.mode;
    const name = document.createElement("span"); name.className = "b-name"; name.textContent = it.name;
    const msg = document.createElement("span"); msg.className = "b-msg"; msg.textContent = it.summary;
    row.append(tag, name, msg);
    if (it.status === "done") row.onclick = () => onSelect(it);
    listEl.appendChild(row);
  }
}

export async function saveBatchToFolder(items, tauri, onStatus) {
  const ready = items.filter((it) => it.status === "done" && it.exportSpec);
  if (!ready.length || !tauri?.dialog?.open || !tauri?.core?.invoke) return;
  const dir = await tauri.dialog.open({ directory: true, multiple: false, title: "Select Destination Folder for Batch Output" });
  if (typeof dir !== "string") return;
  const used = new Map(); let saved = 0;
  for (const it of ready) {
    let base = it.exportSpec.defaultName;
    const count = used.get(base.toLowerCase()) || 0;
    used.set(base.toLowerCase(), count + 1);
    if (count > 0) { const dot = base.lastIndexOf("."); base = dot > 0 ? `${base.slice(0, dot)}_${count + 1}${base.slice(dot)}` : `${base}_${count + 1}`; }
    onStatus(`Saving ${saved + 1}/${ready.length}: ${base}…`);
    const bytes = await it.exportSpec.getBytes();
    await tauri.core.invoke("write_file_to_dir", bytes, { headers: { "x-dir-path": encodeURIComponent(dir), "x-file-name": encodeURIComponent(base) } });
    saved++;
  }
  onStatus(`Saved ${saved} file${saved === 1 ? "" : "s"} to folder`);
}
