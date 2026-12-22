/* Zero-cutoff (<4 ms) MediaElement + GainNode Audio & GPU-composited Video A/B player for .omni Studio */
window.createOmniMediaPlayers = function createOmniMediaPlayers({ $, esc, fmtB, fmtT, segPick, ICON_PLAY, ICON_PAUSE, eagerCount = 2, loopOnEnd = false, singleActivePlay = false, onVidSwitch = null, onAudSwitch = null, onPlayStatus = null }) {
  const wave = $('wave'), audEls = $('audEls'), vBox = $('vBox');
  const IS_SAFARI = typeof navigator !== 'undefined' && /safari/i.test(navigator.userAgent || '') && !/chrome|chromium|crios|edg|android/i.test(navigator.userAgent || '');
  let sharedCtx = null, singleA = null, singleV = null;
  const audioCtx = () => (sharedCtx || (sharedCtx = (window.AudioContext || window.webkitAudioContext) ? new (window.AudioContext || window.webkitAudioContext)() : null));

  function fadeGains(gains, activeIdx) {
    const ctx = sharedCtx; if (!ctx || !gains.length) return;
    const t = ctx.currentTime;
    gains.forEach((g, j) => { if (!g) return; g.gain.cancelScheduledValues(t); g.gain.setValueAtTime(g.gain.value, t); g.gain.linearRampToValueAtTime(j === activeIdx ? 1 : 0, t + 0.003); });
  }
  function bindSegInstant(seg, onPick, isReadyFn) {
    if (singleActivePlay) {
      seg.addEventListener('click', e => {
        const b = e.target.closest('button[data-i]');
        if (b && !b.disabled) onPick(+b.dataset.i, true);
      });
      return;
    }
    seg.addEventListener('pointerdown', e => {
      if (e.button) return;
      const b = e.target.closest('button[data-i]');
      if (b && !b.disabled && (!isReadyFn || isReadyFn(+b.dataset.i))) { e.preventDefault(); onPick(+b.dataset.i, false); }
    });
    seg.addEventListener('click', e => {
      const b = e.target.closest('button[data-i]');
      if (!b || b.disabled) return;
      if (!e.detail || (isReadyFn && !isReadyFn(+b.dataset.i))) onPick(+b.dataset.i, true);
    });
  }
  function renderTrackSeg(seg, single, tracks, active) {
    if (tracks.length < 2) {
      seg.classList.add('hidden'); single.classList.remove('hidden');
      single.innerHTML = tracks[0] ? `${esc(tracks[0].label)}<span class="num" style="color:var(--dim);margin-left:7px">${fmtB(tracks[0].bytes)}</span>` : ''; return;
    }
    single.classList.add('hidden'); seg.classList.remove('hidden');
    seg.innerHTML = tracks.map((t, i) => `<button data-i="${i}" class="${i === active ? 'on' : ''}${t.omni ? ' omni' : ''}">${esc(t.label)}${t.bytes != null ? `<span class="sz">${fmtB(t.bytes)}</span>` : ''}</button>`).join('');
  }
  function attachElToWebAudio(st, i) {
    const ctx = sharedCtx, el = st.els[i];
    if (!ctx || !el || el.dataset.lazy || st.mSrcs[i]) return;
    try {
      const src = ctx.createMediaElementSource(el), g = ctx.createGain();
      g.gain.setValueAtTime(i === st.active ? 1 : 0, ctx.currentTime);
      src.connect(g); g.connect(ctx.destination);
      el.muted = false; try { el.volume = 1; } catch {}
      st.mSrcs[i] = src; st.gains[i] = g;
    } catch {}
  }
  function canUseWebAudioGraph(st) {
    // Safari WebKit's MediaElementAudioSourceNode silently outputs all zeroes on blob: URLs & certain M4A/FLAC streams;
    // direct native <audio>/<video> volume=1/0 with muted=false gives instant (<2 ms) zero-silence CoreAudio switching!
    if (IS_SAFARI) return false;
    return !st.tracks.some(t => /^blob:/i.test(String(t && t.url || '')));
  }
  function unlockWebAudio(st) {
    if (!canUseWebAudioGraph(st)) return;
    const ctx = audioCtx(); if (!ctx) return;
    if (ctx.state !== 'running') ctx.resume().catch(() => {});
    if (!st.graphReady && st.els.length >= 2) {
      st.mSrcs = new Array(st.els.length).fill(null); st.gains = new Array(st.els.length).fill(null);
      st.els.forEach((el, i) => { if (!el.dataset.lazy) attachElToWebAudio(st, i); });
      if (st.mSrcs.some(Boolean)) st.graphReady = true;
    }
  }
  function setAudible(st, el, on) {
    if (st.graphReady) { el.muted = false; try { el.volume = 1; } catch {} return; }
    if (on) { el.muted = false; try { el.volume = 1; } catch {} return; }
    try { el.volume = 0; } catch {}
    el.muted = el.volume > 0.001 || !st.playing;
  }
  function tryPlaySingle(el, isAud) {
    const st = isAud ? AP : VP, ui = isAud ? apUI : vpUI, seq = st.seq;
    el.muted = false; try { el.volume = 1; } catch {}
    el.playbackRate = 1;
    delete el.dataset.retried;
    const attempt = () => {
      if (st.seq !== seq || !st.playing) return;
      const pm = el.play();
      if (pm && pm.then) {
        pm.then(() => { if (st.seq === seq && onPlayStatus) onPlayStatus(''); }).catch(err => {
          if (st.seq !== seq || !st.playing) return;
          const name = (err && err.name) || '';
          if ((name === 'AbortError' || el.readyState < 2) && !el.dataset.retried) {
            el.dataset.retried = '1';
            el.addEventListener('canplay', () => { delete el.dataset.retried; attempt(); }, { once: true });
            return;
          }
          if (name === 'NotAllowedError' && !isAud) {
            el.muted = true;
            const pm2 = el.play();
            if (pm2 && pm2.then) {
              pm2.then(() => { if (onPlayStatus) onPlayStatus('Muted by browser autoplay — tap play for sound'); })
                .catch(() => { st.playing = false; ui(); if (onPlayStatus) onPlayStatus('Tap play to start video'); });
            }
            return;
          }
          st.playing = false; ui();
          if (onPlayStatus) onPlayStatus('Tap play to start');
        });
      }
    };
    attempt();
  }
  function ensureSingleA() {
    if (singleA) return singleA;
    const a = new Audio(); a.preload = 'auto'; a.loop = !!loopOnEnd;
    a.addEventListener('loadedmetadata', apDraw); a.addEventListener('durationchange', apDraw);
    a.addEventListener('playing', () => { if (onPlayStatus) onPlayStatus(''); AP.playing = true; apUI(); });
    a.addEventListener('pause', () => { if (!a.ended && !a.seeking && AP.playing) { AP.playing = false; apUI(); } });
    a.addEventListener('seeked', () => { AP.seekTarget = null; apDraw(); });
    a.addEventListener('ended', () => { if (!loopOnEnd) { apPause(); apDraw(); } });
    a.addEventListener('error', () => { const t = AP.tracks[AP.active]; if (t && t.fallbackUrl && a.src !== t.fallbackUrl) { a.src = t.fallbackUrl; a.load(); } });
    audEls.appendChild(a); singleA = a; return a;
  }
  function ensureSingleV() {
    if (singleV) return singleV;
    const v = document.createElement('video');
    v.playsInline = true; v.setAttribute('playsinline', ''); v.setAttribute('webkit-playsinline', '');
    v.preload = 'auto'; v.loop = !!loopOnEnd; v.classList.add('on');
    const onReady = () => { if (v.videoWidth && v.videoHeight) vBox.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`; vpTick(); };
    v.addEventListener('loadedmetadata', onReady); v.addEventListener('durationchange', vpTick); v.addEventListener('canplay', onReady);
    v.addEventListener('playing', () => { if (onPlayStatus && !v.muted) onPlayStatus(''); VP.playing = true; vpUI(); });
    v.addEventListener('pause', () => { if (!v.ended && !v.seeking && VP.playing) { VP.playing = false; vpUI(); } });
    v.addEventListener('seeked', () => { VP.seekTarget = null; vpTick(); });
    v.addEventListener('ended', () => { if (!loopOnEnd) { vpPause(); vpTick(); } });
    v.addEventListener('error', () => { const t = VP.tracks[VP.active]; if (t && t.fallbackUrl && v.src !== t.fallbackUrl) { v.src = t.fallbackUrl; v.load(); return; } if (onPlayStatus && v.getAttribute('src')) onPlayStatus('Video load error — tap play to retry'); });
    vBox.appendChild(v); singleV = v; return v;
  }

  /* ===================== AUDIO PLAYER (AP) ===================== */
  /* Uses live MediaElementAudioSourceNode + 3 ms GainNode crossfade (immune to Safari 10s buffer cutoff,
     instant <4 ms A/B switching across full-length tracks of any duration, lazy-loaded MP3/Opus baselines!) */
  const AP = { tracks: [], els: [], mSrcs: [], gains: [], graphReady: false, active: 0, pending: null, playing: false, peaks: null, seq: 0, raf: 0, scrub: null, seekTarget: null };
  const aMaster = () => AP.els[AP.active];
  const apLiveEls = () => singleActivePlay ? (aMaster() ? [aMaster()] : []) : AP.els.filter(a => !a.dataset.lazy);
  const apDur = () => { const m = aMaster() || AP.els[0]; return m && isFinite(m.duration) ? m.duration : 0; };
  const apTime = () => { const m = aMaster(); return AP.scrub != null ? AP.scrub : (AP.seekTarget != null && m && m.seeking ? AP.seekTarget : (m ? (m.currentTime || 0) : 0)); };
  const apUI = () => { $('aPlay').innerHTML = AP.playing ? ICON_PAUSE : ICON_PLAY; $('aPlay').setAttribute('aria-label', AP.playing ? 'Pause' : 'Play'); };

  function apHydrate(i) {
    const a = AP.els[i], t = AP.tracks[i];
    if (!a || !t || !a.dataset.lazy) return;
    delete a.dataset.lazy; a.preload = 'auto'; a.src = t.url; try { a.load(); } catch {}
    if (AP.graphReady) attachElToWebAudio(AP, i);
  }
  function apLoad(tracks, peaks = null) {
    apUnload(); AP.seq++; AP.tracks = tracks; AP.active = 0; AP.peaks = Array.isArray(peaks) && peaks.length ? peaks : null;
    if (singleActivePlay) {
      const a = ensureSingleA();
      a.loop = !!loopOnEnd; a.muted = false; try { a.volume = 1; } catch {}
      if (tracks[0]) { a.src = tracks[0].url; try { a.load(); } catch {} }
      AP.els = tracks.map(() => a);
      renderTrackSeg($('aSeg'), $('aSingle'), tracks, 0); apUI(); apDraw(); return;
    }
    AP.els = tracks.map((t, i) => {
      const a = new Audio(); a.muted = i !== 0;
      if (i < eagerCount) { a.preload = 'auto'; a.src = t.url; } else { a.preload = 'none'; a.dataset.lazy = '1'; }
      a.addEventListener('loadedmetadata', apDraw); a.addEventListener('durationchange', apDraw);
      a.addEventListener('seeked', () => { if (a === aMaster()) { AP.seekTarget = null; apDraw(); } });
      a.addEventListener('ended', () => { if (a === aMaster()) { const wasP = AP.playing; apPause(); apLiveEls().forEach(e => { try { e.currentTime = 0; } catch {} }); apDraw(); if (loopOnEnd && wasP) apPlay(); } });
      a.addEventListener('error', () => { if (a.dataset.lazy) return; if (t.fallbackUrl && a.src !== t.fallbackUrl) { a.src = t.fallbackUrl; a.load(); return; } const b = $('aSeg').querySelector(`[data-i="${i}"]`); if (b) { b.disabled = true; b.title = "This format can't play in your browser"; } });
      audEls.appendChild(a); if (i < eagerCount) { try { a.load(); } catch {} } return a;
    });
    renderTrackSeg($('aSeg'), $('aSingle'), tracks, 0); apUI(); apDraw();
  }
  function apUnload() {
    AP.seq++; cancelAnimationFrame(AP.raf); AP.raf = 0;
    AP.mSrcs.forEach(s => { if (!s) return; try { s.disconnect(); } catch {} });
    AP.gains.forEach(g => { if (!g) return; try { g.disconnect(); } catch {} });
    if (singleActivePlay) {
      if (singleA) { singleA.pause(); singleA.removeAttribute('src'); try { singleA.load(); } catch {} }
    } else {
      AP.els.forEach(e => { e.pause(); e.removeAttribute('src'); try { e.load(); } catch {} });
      audEls.innerHTML = '';
    }
    (AP.tracks || []).forEach(t => { if (t.objUrl) { try { URL.revokeObjectURL(t.objUrl); } catch {} } });
    Object.assign(AP, { els: [], tracks: [], mSrcs: [], gains: [], graphReady: false, pending: null, peaks: null, playing: false, scrub: null, seekTarget: null });
  }
  function apPlay() {
    const m = aMaster(); if (!m) return;
    if (singleActivePlay) {
      if (m.ended || (m.duration && m.currentTime >= m.duration - 0.05)) { try { m.currentTime = 0; } catch {} }
      AP.playing = true; apUI();
      tryPlaySingle(m, true);
      cancelAnimationFrame(AP.raf); AP.raf = requestAnimationFrame(apTick);
      return;
    }
    unlockWebAudio(AP);
    const live = apLiveEls();
    if (m.ended || (m.duration && m.currentTime >= m.duration - 0.05)) live.forEach(a => { try { a.currentTime = 0; } catch {} });
    AP.playing = true; apUI(); const t0 = AP.seekTarget != null ? AP.seekTarget : m.currentTime;
    live.forEach(a => { a.playbackRate = 1; if (a !== m && Math.abs(a.currentTime - t0) > 0.04) { try { a.currentTime = t0; } catch {} } setAudible(AP, a, a === m); });
    if (AP.graphReady) fadeGains(AP.gains, AP.active);
    const pm = m.play();
    if (pm && pm.catch) pm.catch(() => { if (m === aMaster()) { AP.playing = false; apUI(); } });
    live.forEach(a => { if (a !== m) { const p = a.play(); if (p && p.catch) p.catch(() => {}); } });
    cancelAnimationFrame(AP.raf); AP.raf = requestAnimationFrame(apTick);
  }
  function apPause() {
    const m = aMaster(), t = AP.seekTarget != null ? AP.seekTarget : (m ? m.currentTime : 0);
    AP.playing = false;
    apLiveEls().forEach(a => { a.pause(); a.playbackRate = 1; setAudible(AP, a, a === m); if (Math.abs(a.currentTime - t) > 0.015) { try { a.currentTime = t; } catch {} } });
    apUI(); apDraw();
  }
  function apSeek(t) { AP.seekTarget = t; apLiveEls().forEach(a => { a.playbackRate = 1; try { a.currentTime = t; } catch {} }); apDraw(); }
  function apTick() {
    const m = aMaster();
    if (AP.seekTarget != null && m && !m.seeking && Math.abs(m.currentTime - AP.seekTarget) < 0.35) AP.seekTarget = null;
    if (m && AP.playing && !m.seeking && !singleActivePlay) {
      if (m.playbackRate !== 1) m.playbackRate = 1;
      const clk = m.currentTime;
      apLiveEls().forEach(a => {
        if (a === m || a.seeking) return;
        const d = clk - a.currentTime;
        if (Math.abs(d) > 0.25) { a.playbackRate = 1; try { a.currentTime = clk; } catch {} }
        else if (Math.abs(d) > 0.010) a.playbackRate = Math.max(0.92, Math.min(1.08, 1 + d * 2.5));
        else if (a.playbackRate !== 1) a.playbackRate = 1;
        if (a.paused && !a.ended) a.play().catch(() => {});
      });
    }
    apDraw();
    if (AP.playing) AP.raf = requestAnimationFrame(apTick);
  }
  function apCommitActive(i) {
    const prev = aMaster(), next = AP.els[i];
    if (!next || i === AP.active) return;
    const t = prev ? prev.currentTime : 0;
    next.playbackRate = 1; if (prev) prev.playbackRate = 1;
    AP.active = i; AP.pending = null;
    if (AP.graphReady && AP.gains[i]) fadeGains(AP.gains, i);
    else { if (prev) setAudible(AP, prev, false); setAudible(AP, next, true); }
    if (Math.abs((next.currentTime || 0) - t) > (AP.playing ? 0.12 : 0.02)) { try { next.currentTime = t; } catch {} }
    if (AP.playing && next.paused) next.play().catch(() => {});
    segPick($('aSeg'), $('aSeg').querySelector(`[data-i="${i}"]`)); apDraw();
  }
  function apSetActive(i) {
    if ((i === AP.active && AP.pending == null) || !AP.els[i]) return;
    if (singleActivePlay) {
      const a = ensureSingleA(), t = AP.tracks[i], wasP = AP.playing;
      if (!t) return;
      AP.active = i; AP.pending = null;
      a.pause(); a.src = t.url; try { a.currentTime = 0; } catch {} try { a.load(); } catch {}
      segPick($('aSeg'), $('aSeg').querySelector(`[data-i="${i}"]`)); apDraw();
      if (wasP) apPlay();
      return;
    }
    unlockWebAudio(AP);
    const next = AP.els[i], wasLazy = !!next.dataset.lazy;
    if (wasLazy) apHydrate(i);
    if (!wasLazy && next.readyState >= 2) { apCommitActive(i); return; }
    // Keep current track playing smoothly while lazy MP3/Opus buffers; unlock Safari play() synchronously inside gesture!
    AP.pending = i;
    segPick($('aSeg'), $('aSeg').querySelector(`[data-i="${i}"]`));
    if (AP.playing) { setAudible(AP, next, false); next.play().catch(() => {}); }
    const finish = () => { if (AP.pending !== i || !AP.els[i]) return; apCommitActive(i); };
    if (next.readyState >= 2) finish();
    else { next.addEventListener('canplay', finish, { once: true }); next.addEventListener('loadeddata', finish, { once: true }); }
  }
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
  bindSegInstant($('aSeg'), i => (onAudSwitch ? onAudSwitch(i) : apSetActive(i)), i => !!(AP.els[i] && !AP.els[i].dataset.lazy && AP.els[i].readyState >= 2));
  $('aPlay').addEventListener('click', () => AP.playing ? apPause() : apPlay());
  const waveT = e => { const r = wave.getBoundingClientRect(), d = apDur(); return Math.max(0, Math.min(d, (e.clientX - r.left) / r.width * d)); };
  wave.addEventListener('pointerdown', e => { const d = apDur(); if (!isFinite(d) || d <= 0) return; wave.setPointerCapture(e.pointerId); AP.scrub = waveT(e); apDraw(); });
  wave.addEventListener('pointermove', e => { if (AP.scrub == null) return; AP.scrub = waveT(e); apDraw(); });
  wave.addEventListener('pointerup', e => { if (AP.scrub == null) return; const t = waveT(e); AP.scrub = null; try { wave.releasePointerCapture(e.pointerId); } catch {} apSeek(t); });
  wave.addEventListener('pointercancel', () => { AP.scrub = null; apDraw(); });
  new ResizeObserver(() => apDraw()).observe(wave);

  /* ===================== VIDEO PLAYER (VP) ===================== */
  const VP = { tracks: [], els: [], mSrcs: [], gains: [], graphReady: false, active: 0, pending: null, playing: false, seq: 0, raf: 0, scrub: null, seekTarget: null, objUrls: [] };
  const vMaster = () => VP.els[VP.active];
  const vpLiveEls = () => singleActivePlay ? (vMaster() ? [vMaster()] : []) : VP.els.filter(v => !v.dataset.lazy);
  const vpPill = () => { const t = VP.tracks[VP.active]; $('vPill').innerHTML = t ? `${esc(t.label)}<span class="sz">${fmtB(t.bytes)}</span>` : ''; $('vPill').classList.toggle('omni', !!(t && t.omni)); };
  const vpUI = () => { $('vPlay').innerHTML = VP.playing ? ICON_PAUSE : ICON_PLAY; $('vPlay').setAttribute('aria-label', VP.playing ? 'Pause' : 'Play'); if (vBox) vBox.classList.toggle('playing', VP.playing); };
  function vpHydrate(i) {
    const v = VP.els[i], t = VP.tracks[i];
    if (!v || !t || !v.dataset.lazy) return;
    delete v.dataset.lazy; v.preload = 'auto'; v.src = t.url; try { v.load(); } catch {}
    if (VP.graphReady) attachElToWebAudio(VP, i);
  }
  function vpLoad(tracks) {
    vpUnload(); VP.seq++; VP.tracks = tracks; VP.active = 0;
    if (singleActivePlay) {
      const v = ensureSingleV();
      v.loop = !!loopOnEnd; v.muted = false; try { v.volume = 1; } catch {}
      if (tracks[0]) { v.src = tracks[0].url; try { v.load(); } catch {} }
      VP.els = tracks.map(() => v);
      renderTrackSeg($('vSeg'), $('vSingle'), tracks, 0); vpPill(); vpUI(); vpTick(); return;
    }
    VP.els = tracks.map((t, i) => {
      const v = document.createElement('video'); v.playsInline = true; v.muted = i !== 0;
      if (i < eagerCount) { v.preload = 'auto'; v.src = t.url; } else { v.preload = 'none'; v.dataset.lazy = '1'; }
      if (i === 0) v.classList.add('on');
      const onReady = () => { if (i === 0 && v.videoWidth && v.videoHeight) vBox.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`; vpTick(); };
      v.addEventListener('loadedmetadata', onReady); v.addEventListener('durationchange', vpTick); v.addEventListener('canplay', onReady);
      v.addEventListener('seeked', () => { if (v === vMaster()) { VP.seekTarget = null; vpTick(); } });
      v.addEventListener('ended', () => { if (v === vMaster()) { const wasP = VP.playing; vpPause(); if (loopOnEnd && wasP) { vpLiveEls().forEach(x => { try { x.currentTime = 0; } catch {} }); vpPlay(); } } });
      v.addEventListener('error', () => { if (v.dataset.lazy) return; if (t.fallbackUrl && v.src !== t.fallbackUrl) { v.src = t.fallbackUrl; v.load(); return; } const b = $('vSeg').querySelector(`[data-i="${i}"]`); if (b) { b.disabled = true; b.title = "This format can't play in your browser"; } });
      vBox.appendChild(v); if (i < eagerCount) { try { v.load(); } catch {} } return v;
    });
    renderTrackSeg($('vSeg'), $('vSingle'), tracks, 0); vpPill(); vpUI(); vpTick();
  }
  function vpUnload() {
    VP.seq++; cancelAnimationFrame(VP.raf); VP.raf = 0;
    VP.mSrcs.forEach(s => { if (!s) return; try { s.disconnect(); } catch {} });
    VP.gains.forEach(g => { if (!g) return; try { g.disconnect(); } catch {} });
    if (singleActivePlay) {
      if (singleV) { singleV.pause(); singleV.removeAttribute('src'); try { singleV.load(); } catch {} }
    } else {
      VP.els.forEach(v => { v.pause(); v.removeAttribute('src'); try { v.load(); } catch {} v.remove(); });
    }
    VP.objUrls.forEach(u => { try { URL.revokeObjectURL(u); } catch {} });
    Object.assign(VP, { els: [], tracks: [], objUrls: [], mSrcs: [], gains: [], graphReady: false, pending: null, playing: false, scrub: null, seekTarget: null });
    if (vBox) { vBox.style.aspectRatio = ''; vBox.classList.remove('playing'); }
  }
  function vpPlay() {
    const m = vMaster(); if (!m) return;
    if (singleActivePlay) {
      if (m.ended || (m.duration && m.currentTime >= m.duration - 0.05)) { try { m.currentTime = 0; } catch {} }
      VP.playing = true; vpUI();
      tryPlaySingle(m, false);
      cancelAnimationFrame(VP.raf); VP.raf = requestAnimationFrame(vpTick);
      return;
    }
    unlockWebAudio(VP);
    const live = vpLiveEls();
    if (m.ended || (m.duration && m.currentTime >= m.duration - 0.05)) live.forEach(v => { try { v.currentTime = 0; } catch {} });
    VP.playing = true; vpUI(); const t0 = VP.seekTarget != null ? VP.seekTarget : m.currentTime;
    live.forEach(v => { v.playbackRate = 1; if (v !== m && Math.abs(v.currentTime - t0) > 0.04) { try { v.currentTime = t0; } catch {} } setAudible(VP, v, v === m); });
    if (VP.graphReady) fadeGains(VP.gains, VP.active);
    const pm = m.play();
    if (pm && pm.catch) pm.catch(() => { if (m === vMaster()) { VP.playing = false; vpUI(); } });
    live.forEach(v => { if (v !== m) { const p = v.play(); if (p && p.catch) p.catch(() => {}); } });
    cancelAnimationFrame(VP.raf); VP.raf = requestAnimationFrame(vpTick);
  }
  function vpPause() {
    const m = vMaster(), t = VP.seekTarget != null ? VP.seekTarget : (m ? m.currentTime : 0);
    VP.playing = false;
    vpLiveEls().forEach(v => { v.pause(); v.playbackRate = 1; setAudible(VP, v, v === m); if (Math.abs(v.currentTime - t) > 0.015) { try { v.currentTime = t; } catch {} } });
    vpUI(); vpTick();
  }
  function vpSeek(t) { VP.seekTarget = t; vpLiveEls().forEach(v => { v.playbackRate = 1; try { v.currentTime = t; } catch {} }); vpTick(); }
  function vpTick() {
    const m = vMaster(), dur = m && isFinite(m.duration) ? m.duration : 0;
    if (VP.seekTarget != null && m && !m.seeking && Math.abs(m.currentTime - VP.seekTarget) < 0.35) VP.seekTarget = null;
    const clk = m ? m.currentTime : 0, cur = VP.scrub != null ? VP.scrub : (VP.seekTarget != null && m && m.seeking ? VP.seekTarget : clk);
    if (m && VP.playing && !m.seeking && !singleActivePlay) {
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
  function vpCommitActive(i) {
    const prev = vMaster(), next = VP.els[i];
    if (!next || i === VP.active) return;
    const t = prev ? prev.currentTime : 0;
    next.playbackRate = 1; if (prev) prev.playbackRate = 1;
    next.classList.add('on'); if (prev) prev.classList.remove('on');
    VP.active = i; VP.pending = null;
    if (VP.graphReady && VP.gains[i]) fadeGains(VP.gains, i);
    else { if (prev) setAudible(VP, prev, false); setAudible(VP, next, true); }
    if (Math.abs((next.currentTime || 0) - t) > (VP.playing ? 0.12 : 0.02)) { try { next.currentTime = t; } catch {} }
    if (VP.playing && next.paused) next.play().catch(() => {});
    segPick($('vSeg'), $('vSeg').querySelector(`[data-i="${i}"]`)); vpPill();
  }
  function vpSetActive(i) {
    if ((i === VP.active && VP.pending == null) || !VP.els[i]) return;
    if (singleActivePlay) {
      const v = ensureSingleV(), t = VP.tracks[i], wasP = VP.playing;
      if (!t) return;
      VP.active = i; VP.pending = null;
      v.pause(); v.src = t.url; try { v.currentTime = 0; } catch {} try { v.load(); } catch {}
      segPick($('vSeg'), $('vSeg').querySelector(`[data-i="${i}"]`)); vpPill(); vpTick();
      if (wasP) vpPlay();
      return;
    }
    unlockWebAudio(VP);
    const next = VP.els[i], wasLazy = !!next.dataset.lazy;
    if (wasLazy) vpHydrate(i);
    if (!wasLazy && next.readyState >= 2) { vpCommitActive(i); return; }
    VP.pending = i;
    segPick($('vSeg'), $('vSeg').querySelector(`[data-i="${i}"]`));
    if (VP.playing) { setAudible(VP, next, false); next.play().catch(() => {}); }
    const finish = () => { if (VP.pending !== i || !VP.els[i]) return; vpCommitActive(i); };
    if (next.readyState >= 2) finish();
    else { next.addEventListener('canplay', finish, { once: true }); next.addEventListener('loadeddata', finish, { once: true }); }
  }
  const toggleVid = () => {
    const m = vMaster();
    if (VP.playing && m && m.muted) { m.muted = false; try { m.volume = 1; } catch {} if (onPlayStatus) onPlayStatus(''); return; }
    VP.playing ? vpPause() : vpPlay();
  };
  bindSegInstant($('vSeg'), i => (onVidSwitch ? onVidSwitch(i) : vpSetActive(i)), i => !!(VP.els[i] && !VP.els[i].dataset.lazy && VP.els[i].readyState >= 2));
  $('vPlay').addEventListener('click', toggleVid);
  if (singleActivePlay && vBox) vBox.addEventListener('click', e => { if (e.target.closest('.mask.on')) return; toggleVid(); });
  const vScrub = $('vScrub');
  const scrubT = e => { const r = vScrub.getBoundingClientRect(), m = vMaster(), d = m && isFinite(m.duration) ? m.duration : 0; return Math.max(0, Math.min(d, (e.clientX - r.left) / r.width * d)); };
  vScrub.addEventListener('pointerdown', e => { if (!vMaster()) return; vScrub.setPointerCapture(e.pointerId); VP.scrub = scrubT(e); vpSeek(VP.scrub); });
  vScrub.addEventListener('pointermove', e => { if (VP.scrub == null) return; VP.scrub = scrubT(e); vpSeek(VP.scrub); });
  const scrubUp = e => { if (VP.scrub == null) return; const t = VP.scrub; VP.scrub = null; try { vScrub.releasePointerCapture(e.pointerId); } catch {} vpSeek(t); };
  vScrub.addEventListener('pointerup', scrubUp); vScrub.addEventListener('pointercancel', scrubUp);

  return { AP, VP, apLoad, apUnload, apPlay, apPause, apUI, apDraw, apSetActive, vpLoad, vpUnload, vpPlay, vpPause, vpUI, vpSetActive, renderTrackSeg };
};
