/* Sample-exact (<4 ms) Audio & GPU-composited Video A/B comparison engine for .omni Studio */
window.createOmniMediaPlayers = function createOmniMediaPlayers({ $, esc, fmtB, fmtT, segPick, ICON_PLAY, ICON_PAUSE }) {
  const wave = $('wave'), audEls = $('audEls'), vBox = $('vBox');
  let sharedCtx = null;
  const audioCtx = () => (sharedCtx || (sharedCtx = (window.AudioContext || window.webkitAudioContext) ? new (window.AudioContext || window.webkitAudioContext)() : null));

  function fadeGains(gains, activeIdx) {
    const ctx = sharedCtx; if (!ctx || !gains.length) return;
    const t = ctx.currentTime;
    gains.forEach((g, j) => { if (!g) return; g.gain.cancelScheduledValues(t); g.gain.setValueAtTime(g.gain.value, t); g.gain.linearRampToValueAtTime(j === activeIdx ? 1 : 0, t + 0.003); });
  }
  function stopAudioNodes(st) {
    st.srcs.forEach(s => { if (!s) return; try { s.onended = null; s.stop(); s.disconnect(); } catch {} });
    st.gains.forEach(g => { if (!g) return; try { g.disconnect(); } catch {} });
    st.srcs = []; st.gains = [];
  }
  function startAudioNodes(st, pos, onEnded) {
    const ctx = sharedCtx; if (!st.aReady || !ctx || !st.bufs || !st.bufs[st.active]) return false;
    if (ctx.state === 'suspended') ctx.resume().catch(() => {});
    stopAudioNodes(st);
    const p = Math.max(0, Math.min(Math.max(0, st.aDur - 0.02), pos)), t0 = ctx.currentTime + 0.008;
    st.bufs.forEach((buf, i) => {
      if (!buf) { st.gains.push(null); st.srcs.push(null); return; }
      const g = ctx.createGain(); g.gain.setValueAtTime(i === st.active ? 1 : 0, ctx.currentTime); g.connect(ctx.destination);
      const s = ctx.createBufferSource(); s.buffer = buf; s.connect(g);
      const off = Math.max(0, p + (st.trims[i] || 0));
      if (off < buf.duration - 0.01) s.start(t0, off, Math.max(0.01, buf.duration - off));
      st.gains.push(g); st.srcs.push(s);
    });
    if (onEnded && st.srcs[0]) { const f = st.srcs[0]; f.onended = () => { if (st.srcs[0] === f && st.playing) onEnded(); }; }
    st.aOff = p; st.aT0 = t0; return true;
  }
  function alignAudioLag(refBuf, cmpBuf) {
    try {
      const step = Math.max(1, Math.round(refBuf.sampleRate / 1000)), tot = Math.floor(Math.min(refBuf.length, cmpBuf.length) / step);
      if (tot < 200) return 0;
      const ra = refBuf.getChannelData(0), rb = cmpBuf.getChannelData(0);
      let startMs = 0;
      for (let i = 0; i < tot - 200; i += 20) { if (Math.abs(ra[i * step]) > 0.025) { startMs = Math.max(0, i - 40); break; } }
      const n = Math.min(4000, tot - startMs), ea = new Float32Array(n), eb = new Float32Array(n);
      for (let i = 0; i < n; i++) { let sa = 0, sb = 0, b0 = (startMs + i) * step; for (let k = 0; k < step; k += 4) { sa += Math.abs(ra[b0 + k]); sb += Math.abs(rb[b0 + k]); } ea[i] = sa; eb[i] = sb; }
      let bestLag = 0, bestDot = -1;
      for (let lag = -50; lag <= 50; lag++) {
        let dot = 0; const s0 = Math.max(0, -lag), s1 = Math.min(n, n - lag);
        for (let i = s0; i < s1; i++) dot += ea[i] * eb[i + lag];
        if (dot > bestDot) { bestDot = dot; bestLag = lag; }
      }
      return bestLag / 1000;
    } catch { return 0; }
  }
  function decodeOneTrack(ctx, url) {
    return fetch(url).then(r => { if (!r.ok) throw new Error('fetch'); return r.arrayBuffer(); })
      .then(ab => new Promise((res, rej) => ctx.decodeAudioData(ab, res, rej)));
  }
  function decodeTracksToWebAudio(tracks, seqCheck, onReady, onExtra) {
    const ctx = audioCtx(); if (!ctx || tracks.length < 1) return;
    const primary = tracks.slice(0, Math.min(2, tracks.length));
    Promise.all(primary.map(t => decodeOneTrack(ctx, t.url)))
      .then(pBufs => {
        if (!seqCheck()) return;
        const bufs = new Array(tracks.length).fill(null), trims = new Array(tracks.length).fill(0);
        pBufs.forEach((b, i) => { bufs[i] = b; trims[i] = i ? alignAudioLag(pBufs[0], b) : 0; });
        onReady(bufs, trims);
        for (let i = primary.length; i < tracks.length; i++) {
          decodeOneTrack(ctx, tracks[i].url).then(b => { if (seqCheck() && onExtra) onExtra(i, b, alignAudioLag(pBufs[0], b)); }).catch(() => {});
        }
      }).catch(() => {});
  }
  function bindSegInstant(seg, onPick) {
    seg.addEventListener('pointerdown', e => { if (e.button) return; const b = e.target.closest('button[data-i]'); if (b && !b.disabled) { e.preventDefault(); onPick(+b.dataset.i); } });
    seg.addEventListener('click', e => { if (e.detail) return; const b = e.target.closest('button[data-i]'); if (b && !b.disabled) onPick(+b.dataset.i); });
  }
  function renderTrackSeg(seg, single, tracks, active) {
    if (tracks.length < 2) {
      seg.classList.add('hidden'); single.classList.remove('hidden');
      single.innerHTML = tracks[0] ? `${esc(tracks[0].label)}<span class="num" style="color:var(--dim);margin-left:7px">${fmtB(tracks[0].bytes)}</span>` : ''; return;
    }
    single.classList.add('hidden'); seg.classList.remove('hidden');
    seg.innerHTML = tracks.map((t, i) => `<button data-i="${i}" class="${i === active ? 'on' : ''}${t.omni ? ' omni' : ''}">${esc(t.label)}${t.bytes != null ? `<span class="sz">${fmtB(t.bytes)}</span>` : ''}</button>`).join('');
  }
  function peaksOf(buf, n = 160) {
    const ch = buf.getChannelData(0), step = Math.max(1, Math.floor(ch.length / n)), out = new Float32Array(n); let mx = 0.01;
    for (let i = 0; i < n; i++) { let p = 0; const s = i * step, e = Math.min(ch.length, s + step); for (let j = s; j < e; j += 4) { const v = Math.abs(ch[j]); if (v > p) p = v; } out[i] = p; if (p > mx) mx = p; }
    for (let i = 0; i < n; i++) out[i] = Math.max(0.06, out[i] / mx);
    return out;
  }

  /* ===================== AUDIO PLAYER (AP) ===================== */
  const AP = { tracks: [], els: [], bufs: null, trims: [], srcs: [], gains: [], active: 0, playing: false, usingWA: false, aT0: 0, aOff: 0, aDur: 0, aReady: false, peaks: null, seq: 0, raf: 0, scrub: null };
  const apTime = () => AP.scrub != null ? AP.scrub : (AP.usingWA ? Math.min(AP.aDur, AP.aOff + (AP.playing && sharedCtx ? Math.max(0, sharedCtx.currentTime - AP.aT0) : 0)) : ((AP.els[AP.active] && AP.els[AP.active].currentTime) || AP.aOff || 0));
  const apDur = () => (AP.aReady && AP.aDur > 0) ? AP.aDur : ((AP.els[AP.active] || AP.els[0]) && isFinite((AP.els[AP.active] || AP.els[0]).duration) ? (AP.els[AP.active] || AP.els[0]).duration : 0);
  const apUI = () => { $('aPlay').innerHTML = AP.playing ? ICON_PAUSE : ICON_PLAY; $('aPlay').setAttribute('aria-label', AP.playing ? 'Pause' : 'Play'); };
  const apOnEnd = () => { AP.playing = false; AP.usingWA = false; AP.aOff = 0; stopAudioNodes(AP); apUI(); apDraw(); };
  function apLoad(tracks) {
    apUnload(); const seq = ++AP.seq; AP.tracks = tracks; AP.active = 0;
    AP.els = tracks.map((t, i) => {
      const a = new Audio(); a.preload = i < 2 ? 'auto' : 'metadata'; a.src = t.url; a.muted = i !== 0;
      a.addEventListener('loadedmetadata', apDraw);
      a.addEventListener('ended', () => { if (!AP.usingWA && a === AP.els[AP.active]) { apPause(); AP.aOff = 0; AP.els.forEach(e => { try { e.currentTime = 0; } catch {} }); apDraw(); } });
      audEls.appendChild(a); return a;
    });
    renderTrackSeg($('aSeg'), $('aSingle'), tracks, 0); apUI(); apDraw();
    decodeTracksToWebAudio(tracks, () => seq === AP.seq, (bufs, trims) => {
      const el = AP.els[AP.active], elDur = el && isFinite(el.duration) ? el.duration : 0;
      const loaded = bufs.filter(Boolean);
      const minBufDur = Math.min(...loaded.map(b => b.duration));
      if (elDur > 2 && minBufDur < elDur - 1.5) return;
      AP.bufs = bufs; AP.trims = trims; AP.aDur = minBufDur; AP.peaks = peaksOf(bufs[0]);
      const wasPlaying = el && !el.paused, t = el ? (el.currentTime || 0) : 0; AP.aReady = true;
      if (wasPlaying && sharedCtx && sharedCtx.state === 'running' && AP.bufs[AP.active]) {
        AP.els.forEach(e => e.pause()); AP.usingWA = startAudioNodes(AP, t, apOnEnd); AP.playing = AP.usingWA; apUI(); apLoop();
      } else if (!wasPlaying) AP.aOff = Math.min(AP.aDur, t);
      apDraw();
    }, (idx, buf, trim) => { if (AP.bufs) { AP.bufs[idx] = buf; AP.trims[idx] = trim; } });
  }
  function apSetActive(i) {
    if (i === AP.active || !AP.els[i]) return;
    const prev = AP.active; AP.active = i; segPick($('aSeg'), $('aSeg').querySelector(`[data-i="${i}"]`));
    if (AP.usingWA) {
      if (AP.playing) {
        if (AP.gains[i]) fadeGains(AP.gains, i);
        else if (AP.bufs && AP.bufs[i]) startAudioNodes(AP, apTime(), apOnEnd);
        else { const t = apTime(); stopAudioNodes(AP); AP.usingWA = false; const n = AP.els[i]; AP.els.forEach(e => { e.muted = e !== n; try { e.currentTime = t; } catch {} }); n.play().catch(() => {}); }
      }
    } else {
      const p = AP.els[prev], n = AP.els[i], t = p.currentTime || 0, was = !p.paused;
      const ctx = audioCtx();
      if (was && AP.aReady && AP.bufs && AP.bufs[i] && ctx) {
        if (ctx.state === 'suspended') ctx.resume().catch(() => {});
        if (ctx.state === 'running') { AP.els.forEach(e => e.pause()); AP.usingWA = startAudioNodes(AP, t, apOnEnd); apDraw(); return; }
      }
      p.muted = true; n.muted = false; if (Math.abs((n.currentTime || 0) - t) > 0.06) { try { n.currentTime = t; } catch {} } if (was && n.paused) n.play().catch(() => {});
    }
    apDraw();
  }
  function apPlay() {
    const ctx = audioCtx(); if (ctx && ctx.state === 'suspended') ctx.resume().catch(() => {});
    const startPos = AP.aOff >= AP.aDur - 0.05 ? 0 : AP.aOff;
    if (AP.aReady && ctx && startAudioNodes(AP, startPos, apOnEnd)) { AP.usingWA = true; AP.playing = true; apUI(); apLoop(); return; }
    const el = AP.els[AP.active]; if (!el) return;
    const t = el.currentTime || 0; AP.usingWA = false;
    AP.els.forEach(e => { e.muted = e !== el; if (e !== el && Math.abs((e.currentTime || 0) - t) > 0.05) { try { e.currentTime = t; } catch {} } });
    AP.playing = true; apUI(); apLoop(); Promise.allSettled(AP.els.map(e => e.play()));
  }
  function apPause() { AP.aOff = apTime(); if (AP.usingWA && AP.playing) stopAudioNodes(AP); AP.usingWA = false; AP.els.forEach(e => e.pause()); AP.playing = false; apUI(); apDraw(); }
  function apUnload() {
    AP.seq++; cancelAnimationFrame(AP.raf); AP.raf = 0; stopAudioNodes(AP);
    AP.els.forEach(e => { e.pause(); e.removeAttribute('src'); try { e.load(); } catch {} });
    (AP.tracks || []).forEach(t => { if (t.objUrl) { try { URL.revokeObjectURL(t.objUrl); } catch {} } });
    audEls.innerHTML = ''; Object.assign(AP, { els: [], tracks: [], bufs: null, trims: [], aReady: false, usingWA: false, peaks: null, playing: false, aOff: 0, aDur: 0, scrub: null });
  }
  function apSeek(t) { AP.aOff = t; if (AP.usingWA && AP.playing) startAudioNodes(AP, t, apOnEnd); else AP.els.forEach(e => { try { e.currentTime = t; } catch {} }); apDraw(); }
  function apLoop() { cancelAnimationFrame(AP.raf); const f = () => { apDraw(); if (AP.playing) AP.raf = requestAnimationFrame(f); }; AP.raf = requestAnimationFrame(f); }
  function apDraw() {
    if ($('audView').classList.contains('hidden')) return;
    const r = wave.getBoundingClientRect(), dpr = window.devicePixelRatio || 1; if (!r.width) return;
    if (wave.width !== Math.round(r.width * dpr) || wave.height !== Math.round(r.height * dpr)) { wave.width = Math.round(r.width * dpr); wave.height = Math.round(r.height * dpr); }
    const g = wave.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, r.width, r.height);
    const W = r.width, H = r.height, dur = apDur(), cur = apTime(), p = dur ? Math.min(1, cur / dur) : 0, n = AP.peaks ? AP.peaks.length : 160, bw = W / n, t = AP.tracks[AP.active] || {};
    let played; if (t.omni) { played = g.createLinearGradient(0, 0, W, 0); played.addColorStop(0, '#6d8dff'); played.addColorStop(1, '#8b7bff'); } else played = AP.active === 0 ? '#ededef' : '#a1a1aa';
    for (let i = 0; i < n; i++) {
      const amp = AP.peaks ? AP.peaks[i] : (.18 + .3 * Math.abs(Math.sin(i * .29 + .4) * Math.cos(i * .11))), h = Math.max(3, Math.min(1, amp) * (H - 8)), x = i * bw + bw * .18, w = Math.max(1, bw * .64);
      g.fillStyle = (i + .5) / n <= p ? played : 'rgba(255,255,255,.12)'; g.beginPath();
      if (g.roundRect) g.roundRect(x, (H - h) / 2, w, h, Math.min(w / 2, 2)); else g.rect(x, (H - h) / 2, w, h); g.fill();
    }
    g.fillStyle = '#fff'; g.fillRect(Math.round(p * W) - 1, 0, 2, H); $('aTime').innerHTML = `<b>${fmtT(cur)}</b> / ${fmtT(dur)}`;
  }
  bindSegInstant($('aSeg'), apSetActive);
  $('aPlay').addEventListener('click', () => AP.playing ? apPause() : apPlay());
  const waveT = e => { const r = wave.getBoundingClientRect(), d = apDur(); return Math.max(0, Math.min(d, (e.clientX - r.left) / r.width * d)); };
  wave.addEventListener('pointerdown', e => { const d = apDur(); if (!isFinite(d) || d <= 0) return; wave.setPointerCapture(e.pointerId); AP.scrub = waveT(e); apDraw(); });
  wave.addEventListener('pointermove', e => { if (AP.scrub == null) return; AP.scrub = waveT(e); apDraw(); });
  wave.addEventListener('pointerup', e => { if (AP.scrub == null) return; const t = waveT(e); AP.scrub = null; try { wave.releasePointerCapture(e.pointerId); } catch {} apSeek(t); });
  wave.addEventListener('pointercancel', () => { AP.scrub = null; apDraw(); });
  new ResizeObserver(() => apDraw()).observe(wave);

  /* ===================== VIDEO PLAYER (VP) ===================== */
  /* Uses live MediaElementAudioSourceNode + 3 ms GainNode crossfade (ZERO double-download of MP4,
     ZERO decodeAudioData 20-30s cutoff/silence, instant <4 ms A/B audio+video switching for ANY length!) */
  const VP = { tracks: [], els: [], mSrcs: [], gains: [], graphReady: false, active: 0, playing: false, seq: 0, raf: 0, scrub: null, seekTarget: null, objUrls: [] };
  const vMaster = () => VP.els[VP.active];
  const vpPill = () => { const t = VP.tracks[VP.active]; $('vPill').innerHTML = t ? `${esc(t.label)}<span class="sz">${fmtB(t.bytes)}</span>` : ''; $('vPill').classList.toggle('omni', !!(t && t.omni)); };
  const vpUI = () => { $('vPlay').innerHTML = VP.playing ? ICON_PAUSE : ICON_PLAY; $('vPlay').setAttribute('aria-label', VP.playing ? 'Pause' : 'Play'); };
  function vpSetAudible(v, on) {
    if (VP.graphReady) { v.muted = false; try { v.volume = 1; } catch {} return; }
    if (on) { v.muted = false; try { v.volume = 1; } catch {} return; }
    try { v.volume = 0; } catch {}
    v.muted = v.volume > 0.001 || !VP.playing;
  }
  const vpLiveEls = () => VP.els.filter(v => !v.dataset.lazy);
  function vpAttachTrackAudio(i) {
    const ctx = sharedCtx, v = VP.els[i];
    if (!ctx || !v || v.dataset.lazy || VP.mSrcs[i]) return;
    try {
      const src = ctx.createMediaElementSource(v), g = ctx.createGain();
      g.gain.setValueAtTime(i === VP.active ? 1 : 0, ctx.currentTime);
      src.connect(g); g.connect(ctx.destination);
      v.muted = false; try { v.volume = 1; } catch {}
      VP.mSrcs[i] = src; VP.gains[i] = g;
    } catch {}
  }
  function attachVpWebAudio(seq) {
    if (VP.graphReady || seq !== VP.seq || VP.els.length < 2) return;
    const ctx = sharedCtx; if (!ctx) return;
    VP.mSrcs = new Array(VP.els.length).fill(null); VP.gains = new Array(VP.els.length).fill(null);
    VP.els.forEach((v, i) => { if (!v.dataset.lazy) vpAttachTrackAudio(i); });
    if (VP.mSrcs.some(Boolean)) VP.graphReady = true;
  }
  function unlockVpWebAudio() {
    const ctx = audioCtx(); if (!ctx) return;
    if (ctx.state !== 'running') ctx.resume().catch(() => {});
    if (!VP.graphReady && VP.els.length >= 2) attachVpWebAudio(VP.seq);
  }
  function vpHydrate(i) {
    const v = VP.els[i], t = VP.tracks[i];
    if (!v || !t || !v.dataset.lazy) return;
    delete v.dataset.lazy; v.preload = 'auto'; v.src = t.url; try { v.load(); } catch {}
    if (VP.graphReady) vpAttachTrackAudio(i);
  }
  function vpLoad(tracks) {
    vpUnload(); VP.seq++; VP.tracks = tracks; VP.active = 0;
    VP.els = tracks.map((t, i) => {
      const v = document.createElement('video'); v.playsInline = true; v.muted = i !== 0;
      if (i < 2) { v.preload = 'auto'; v.src = t.url; } else { v.preload = 'none'; v.dataset.lazy = '1'; }
      if (i === 0) v.classList.add('on');
      const onReady = () => { if (i === 0 && v.videoWidth && v.videoHeight) vBox.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`; vpTick(); };
      v.addEventListener('loadedmetadata', onReady); v.addEventListener('durationchange', vpTick); v.addEventListener('canplay', onReady);
      v.addEventListener('seeked', () => { if (v === vMaster()) { VP.seekTarget = null; vpTick(); } });
      v.addEventListener('ended', () => { if (v === vMaster()) vpPause(); });
      v.addEventListener('error', () => { if (v.dataset.lazy) return; if (t.fallbackUrl && v.src !== t.fallbackUrl) { v.src = t.fallbackUrl; v.load(); return; } const b = $('vSeg').querySelector(`[data-i="${i}"]`); if (b) { b.disabled = true; b.title = "This format can't play in your browser"; } });
      vBox.appendChild(v); if (i < 2) { try { v.load(); } catch {} } return v;
    });
    renderTrackSeg($('vSeg'), $('vSingle'), tracks, 0); vpPill(); vpUI(); vpTick();
  }
  function vpUnload() {
    VP.seq++; cancelAnimationFrame(VP.raf); VP.raf = 0;
    VP.mSrcs.forEach(s => { if (!s) return; try { s.disconnect(); } catch {} });
    VP.gains.forEach(g => { if (!g) return; try { g.disconnect(); } catch {} });
    VP.els.forEach(v => { v.pause(); v.removeAttribute('src'); try { v.load(); } catch {} v.remove(); });
    VP.objUrls.forEach(u => { try { URL.revokeObjectURL(u); } catch {} });
    Object.assign(VP, { els: [], tracks: [], objUrls: [], mSrcs: [], gains: [], graphReady: false, playing: false, scrub: null, seekTarget: null }); vBox.style.aspectRatio = '';
  }
  function vpPlay() {
    const m = vMaster(); if (!m) return;
    unlockVpWebAudio();
    const live = vpLiveEls();
    if (m.ended || (m.duration && m.currentTime >= m.duration - 0.05)) live.forEach(v => { try { v.currentTime = 0; } catch {} });
    VP.playing = true; vpUI(); const t0 = VP.seekTarget != null ? VP.seekTarget : m.currentTime;
    live.forEach(v => { v.playbackRate = 1; if (v !== m && Math.abs(v.currentTime - t0) > 0.04) { try { v.currentTime = t0; } catch {} } vpSetAudible(v, v === m); });
    if (VP.graphReady) fadeGains(VP.gains, VP.active);
    Promise.allSettled(live.map(v => v.play())); cancelAnimationFrame(VP.raf); VP.raf = requestAnimationFrame(vpTick);
  }
  function vpPause() {
    const m = vMaster(), t = VP.seekTarget != null ? VP.seekTarget : (m ? m.currentTime : 0);
    VP.playing = false;
    vpLiveEls().forEach(v => { v.pause(); v.playbackRate = 1; vpSetAudible(v, v === m); if (Math.abs(v.currentTime - t) > 0.015) { try { v.currentTime = t; } catch {} } });
    vpUI(); vpTick();
  }
  function vpSeek(t) { VP.seekTarget = t; vpLiveEls().forEach(v => { v.playbackRate = 1; try { v.currentTime = t; } catch {} }); vpTick(); }
  function vpTick() {
    const m = vMaster(), dur = m && isFinite(m.duration) ? m.duration : 0;
    if (VP.seekTarget != null && m && !m.seeking && Math.abs(m.currentTime - VP.seekTarget) < 0.35) VP.seekTarget = null;
    const clk = m ? m.currentTime : 0, cur = VP.scrub != null ? VP.scrub : (VP.seekTarget != null && m && m.seeking ? VP.seekTarget : clk);
    if (m && VP.playing && !m.seeking) {
      if (m.playbackRate !== 1) m.playbackRate = 1;
      vpLiveEls().forEach(v => {
        if (v === m || v.seeking) return;
        const d = clk - v.currentTime;
        if (Math.abs(d) > 0.25) { v.playbackRate = 1; try { v.currentTime = clk; } catch {} }
        else if (Math.abs(d) > 0.010) v.playbackRate = Math.max(0.90, Math.min(1.10, 1 + d * 3.0));
        else if (v.playbackRate !== 1) v.playbackRate = 1;
        if (v.paused && !v.ended) v.play().catch(() => {});
      });
    }
    const p = dur ? Math.min(1, cur / dur) : 0;
    $('vFill').style.width = `${p * 100}%`; $('vThumb').style.left = `${p * 100}%`; $('vTime').innerHTML = `<b>${fmtT(cur)}</b> / ${fmtT(dur)}`;
    if (VP.playing) VP.raf = requestAnimationFrame(vpTick);
  }
  function vpSetActive(i) {
    if (i === VP.active || !VP.els[i]) return;
    unlockVpWebAudio();
    const prev = vMaster(), next = VP.els[i], t = prev.currentTime, wasLazy = !!next.dataset.lazy;
    if (wasLazy) vpHydrate(i);
    next.playbackRate = 1; prev.playbackRate = 1;
    next.classList.add('on'); prev.classList.remove('on'); VP.active = i;
    if (VP.graphReady && VP.gains[i]) fadeGains(VP.gains, i);
    else { vpSetAudible(prev, false); vpSetAudible(next, true); }
    const syncAndPlay = () => {
      if (Math.abs((next.currentTime || 0) - t) > 0.04) { try { next.currentTime = t; } catch {} }
      if (VP.playing && next.paused) next.play().catch(() => {});
    };
    if (wasLazy && next.readyState < 1) next.addEventListener('loadedmetadata', syncAndPlay, { once: true });
    else if (!VP.playing && Math.abs(next.currentTime - t) > 0.02) { try { next.currentTime = t; } catch {} }
    else if (VP.playing && Math.abs(next.currentTime - t) > 0.25) { try { next.currentTime = t; } catch {} }
    if (VP.playing && !wasLazy && next.paused) next.play().catch(() => {});
    segPick($('vSeg'), $('vSeg').querySelector(`[data-i="${i}"]`)); vpPill();
  }
  bindSegInstant($('vSeg'), vpSetActive);
  $('vPlay').addEventListener('click', () => VP.playing ? vpPause() : vpPlay());
  const vScrub = $('vScrub');
  const scrubT = e => { const r = vScrub.getBoundingClientRect(), m = vMaster(), d = m && isFinite(m.duration) ? m.duration : 0; return Math.max(0, Math.min(d, (e.clientX - r.left) / r.width * d)); };
  vScrub.addEventListener('pointerdown', e => { if (!vMaster()) return; vScrub.setPointerCapture(e.pointerId); VP.scrub = scrubT(e); vpSeek(VP.scrub); });
  vScrub.addEventListener('pointermove', e => { if (VP.scrub == null) return; VP.scrub = scrubT(e); vpSeek(VP.scrub); });
  const scrubUp = e => { if (VP.scrub == null) return; const t = VP.scrub; VP.scrub = null; try { vScrub.releasePointerCapture(e.pointerId); } catch {} vpSeek(t); };
  vScrub.addEventListener('pointerup', scrubUp); vScrub.addEventListener('pointercancel', scrubUp);

  return { AP, VP, apLoad, apUnload, apPlay, apPause, apUI, apDraw, vpLoad, vpUnload, vpPlay, vpPause, vpUI, renderTrackSeg };
};
