/**
 * player_ui.js — Canvas rendering, image zoom/pan controller, waveform drawing,
 * and container metadata inspector for OmniPlayer.
 */
export const fmtBytes = (n) =>
  !n ? "—" : n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(2)} MB`;

export const fmtSec = (s) => {
  if (!Number.isFinite(s) || s < 0) return "0:00";
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};

export function drawFrame(canvas, rgba, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d", { colorSpace: "display-p3" }) || canvas.getContext("2d");
  ctx.putImageData(new ImageData(rgba, w, h), 0, 0);
}

export function drawWaveform(waveCanvas, peaks, frac = 0) {
  const ctx = waveCanvas.getContext("2d");
  const W = waveCanvas.width;
  const H = waveCanvas.height;
  const mid = H / 2;
  const bw = W / peaks.length;
  let maxP = 0.12;
  for (let i = 0; i < peaks.length; i++) if (peaks[i] > maxP) maxP = peaks[i];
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
    const pad = getKind() === "video" ? 88 : 68;
    const availW = Math.max(120, viewport.clientWidth - 36);
    const availH = Math.max(120, viewport.clientHeight - pad);
    return Math.min(availW / canvas.width, availH / canvas.height, 1);
  };

  const apply = () => {
    const s = st.mode === "fit" ? fitScale() : st.scale;
    st.scale = s;
    if (st.mode === "fit") {
      st.tx = 0;
      st.ty = 0;
    }
    canvas.style.transform = `translate(${st.tx}px, ${st.ty}px) scale(${s})`;
    canvas.classList.toggle("pixelated", s >= 1.99);
    viewport.classList.toggle("pannable", getKind() === "image" && st.mode !== "fit");
    zoomPctEl.textContent = st.mode === "fit" ? `Fit (${Math.round(s * 100)}%)` : `${Math.round(s * 100)}%`;
    for (const [id, active] of [
      ["z-fit", st.mode === "fit"],
      ["z-100", st.mode === "fixed" && Math.abs(s - 1) < 0.02],
      ["z-200", st.mode === "fixed" && Math.abs(s - 2) < 0.02],
      ["z-400", st.mode === "fixed" && Math.abs(s - 4) < 0.02],
    ]) {
      document.getElementById(id)?.classList.toggle("active", active);
    }
  };

  const setPreset = (mode, scale = 1) => {
    st.mode = mode;
    st.scale = scale;
    st.tx = 0;
    st.ty = 0;
    apply();
  };

  const zoomBy = (factor) => {
    const cur = st.mode === "fit" ? fitScale() : st.scale;
    st.mode = "fixed";
    st.scale = Math.max(0.1, Math.min(16, cur * factor));
    apply();
  };

  viewport.addEventListener("pointerdown", (e) => {
    if (getKind() !== "image" || st.mode === "fit" || e.button !== 0) return;
    st.dragging = true;
    st.sx = e.clientX;
    st.sy = e.clientY;
    st.ox = st.tx;
    st.oy = st.ty;
    viewport.classList.add("panning");
    viewport.setPointerCapture(e.pointerId);
  });
  viewport.addEventListener("pointermove", (e) => {
    if (!st.dragging) return;
    st.tx = st.ox + (e.clientX - st.sx);
    st.ty = st.oy + (e.clientY - st.sy);
    apply();
  });
  const endPan = () => {
    st.dragging = false;
    viewport.classList.remove("panning");
  };
  viewport.addEventListener("pointerup", endPan);
  viewport.addEventListener("pointercancel", endPan);
  viewport.addEventListener(
    "wheel",
    (e) => {
      if (getKind() !== "image") return;
      e.preventDefault();
      zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15);
    },
    { passive: false }
  );

  return { apply, setPreset, zoomBy };
}

export function renderKvRows(container, rows, mono = false) {
  container.innerHTML = "";
  for (const [k, v] of rows) {
    const d = document.createElement("div");
    d.className = "kv";
    const ks = document.createElement("span");
    ks.className = "k";
    ks.textContent = k;
    const vs = document.createElement("span");
    vs.className = mono ? "v mono" : "v";
    vs.textContent = v;
    d.append(ks, vs);
    container.appendChild(d);
  }
}

export function renderInspector(kvEl, chunksEl, parsed, res) {
  const h = parsed.header || {};
  const ex = h.extra || {};
  const icc = parsed.getChunkByType(13);
  const alpha = parsed.getChunkByType(11);
  const hdr = parsed.getChunkByType(14);
  let iccDesc = "sRGB (default)";
  if (icc?.length) {
    const txt = new TextDecoder("latin1").decode(icc);
    const label = /Display P3/i.test(txt)
      ? "Display P3"
      : /Adobe RGB/i.test(txt)
        ? "Adobe RGB"
        : /Rec\.?\s*2020|BT\.?\s*2020/i.test(txt)
          ? "Rec. 2020"
          : "Embedded ICC";
    iccDesc = `${label} (${fmtBytes(icc.length)})`;
  }
  const rows = [
    ["Container", `OMNI v${parsed.version}`],
    ["CRC-32", `0x${parsed.crc32Hex} (OK)`],
    ["Route", `${h.mediaType || res.kind} · ${h.routeName || h.route}`],
    ["Model ID", h.model_id || "—"],
    ["Original Format", h.original_format ? h.original_format.toUpperCase() : "—"],
    ["Original → .omni", `${fmtBytes(h.original_size_bytes)} → ${fmtBytes(parsed.fileBytes)}`],
    ["Compression Ratio", parsed.compressionRatio ? `${parsed.compressionRatio.toFixed(2)}×` : "—"],
    ["Color Profile", iccDesc],
    ["Alpha", alpha ? `Straight Alpha (${fmtBytes(alpha.length)})` : "Opaque"],
  ];
  if (hdr) rows.push(["HDR Metadata", fmtBytes(hdr.length)]);
  if (ex.pulse_qp !== undefined) rows.push(["PULSE QP", String(ex.pulse_qp)]);
  if (ex.bpp !== undefined) rows.push(["Bits / Pixel", `${ex.bpp} bpp`]);
  if (h.exif_orientation) rows.push(["EXIF Orientation", String(h.exif_orientation)]);
  if (parsed.videoSummary) {
    rows.push(["Video GOPs", `${parsed.videoSummary.gopCount} · QP ${parsed.videoSummary.qp}`]);
    rows.push(["Soundtrack", parsed.videoSummary.hasAudioTrack ? "48 kHz Stereo OAV7" : "None"]);
  }
  renderKvRows(kvEl, rows);

  chunksEl.innerHTML = "";
  for (const c of parsed.chunks) {
    const row = document.createElement("div");
    row.className = "chunk-row";
    const l = document.createElement("span");
    l.textContent = `#${c.index} ${c.chunkTypeName}${c.compressed ? " (zstd)" : ""}`;
    const r = document.createElement("span");
    r.textContent = fmtBytes(c.storedLength);
    row.append(l, r);
    chunksEl.appendChild(row);
  }
}
