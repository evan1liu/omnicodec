/**
 * OmniCodec (.omni) — Cloudflare Edge Worker for omnicodec.org (+ omnicodec.com -> 301 omnicodec.org)
 *
 * - Permanently redirects omnicodec.com, www.omnicodec.com, and www.omnicodec.org -> https://omnicodec.org
 * - Serves flagship homepage at `/`, live `.omni Studio` at `/studio`, public 478-item Blind Test at `/eval`
 * - Serves `/api/eval/*` directly from Hugging Face Datasets CDN at edge speed
 * - Proxies `/api/*` live inference to OMNI_BACKEND_URL (Hugging Face ZeroGPU Space) with private dev panel hidden
 */
const CANONICAL_HOST = "omnicodec.org";
const REDIRECT_HOSTS = new Set(["omnicodec.com", "www.omnicodec.com", "www.omnicodec.org"]);
const SHORT_REDIRECTS = {
  "/paper": "https://github.com/evan1liu/omnicodec/blob/main/paper/OMNICODEC_PAPER.md",
  "/spec": "https://github.com/evan1liu/omnicodec/blob/main/docs/OMNI_FORMAT_SPEC.md",
  "/github": "https://github.com/evan1liu/omnicodec",
  "/release": "https://github.com/evan1liu/omnicodec/releases/tag/v1.0.0",
  "/weights": "https://huggingface.co/evan1liu/omnicodec-weights",
  "/dataset": "https://huggingface.co/datasets/evan1liu/omnicodec-eval-public",
  "/space": "https://huggingface.co/spaces/evan1liu/omnicodec-studio",
};

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // 1. Canonical domain redirect: omnicodec.com & www.* -> https://omnicodec.org (301)
    if (REDIRECT_HOSTS.has(url.hostname.toLowerCase())) {
      return Response.redirect(`https://${CANONICAL_HOST}${url.pathname}${url.search}`, 301);
    }

    // 2. Clean short links (/paper, /github, /weights, /release, /dataset)
    if (SHORT_REDIRECTS[url.pathname]) {
      return Response.redirect(SHORT_REDIRECTS[url.pathname], 302);
    }

    // 3. Fast Edge-cached Blind Eval API (never waits for ZeroGPU cold start)
    const evalBase = (env.OMNI_EVAL_PUBLIC_BASE_URL || "https://huggingface.co/datasets/evan1liu/omnicodec-eval-public/resolve/main").replace(/\/+$/, "");
    if (url.pathname === "/api/eval/suites") {
      return fetch(`${evalBase}/manifest.json`, { headers: { "User-Agent": "OmniCodecEdge/1.0" } });
    }
    if (url.pathname.startsWith("/api/eval/media/")) {
      const rel = url.pathname.slice("/api/eval/media/".length).replace(/^\/+/, "");
      if (rel.includes("..")) return new Response("Invalid path", { status: 400 });
      const reqHeaders = new Headers({ "User-Agent": "OmniCodecEdge/1.0" });
      const range = request.headers.get("Range");
      if (range) reqHeaders.set("Range", range);
      const resp = await fetch(`${evalBase}/${rel}`, { method: request.method, headers: reqHeaders, redirect: "follow" });
      const outHeaders = new Headers();
      for (const h of ["content-type", "content-length", "content-range", "accept-ranges", "etag", "last-modified"]) {
        const v = resp.headers.get(h);
        if (v) outHeaders.set(h, v);
      }
      if (!outHeaders.has("content-type")) {
        if (rel.endsWith(".mp4")) outHeaders.set("Content-Type", "video/mp4");
        else if (rel.endsWith(".wav")) outHeaders.set("Content-Type", "audio/wav");
        else if (rel.endsWith(".png")) outHeaders.set("Content-Type", "image/png");
      }
      if (!outHeaders.has("accept-ranges")) outHeaders.set("Accept-Ranges", "bytes");
      outHeaders.set("Cache-Control", "public, max-age=86400");
      outHeaders.set("Access-Control-Allow-Origin", "*");
      return new Response(request.method === "HEAD" ? null : resp.body, { status: resp.status, headers: outHeaders });
    }
    if (url.pathname === "/api/eval/submit" && request.method === "POST") {
      try {
        const body = await request.json();
        const mode = String(body.mode || "eval").slice(0, 24);
        const mod = String(body.modality || "audio").slice(0, 24);
        const ts = Date.now();
        const rid = crypto.randomUUID().slice(0, 8);
        const record = {
          id: `${ts}_${rid}`,
          ts,
          mode,
          modality: mod,
          listener: String(body.listener || "").slice(0, 48),
          gear: String(body.gear || "unspecified").slice(0, 24),
          trials: Array.isArray(body.trials) ? body.trials.slice(0, 40) : [],
          mushra_screened_pass: typeof body.mushra_screened_pass === "boolean" ? body.mushra_screened_pass : null,
        };
        if (env.EVAL_KV) {
          await env.EVAL_KV.put(`sub:${mode}:${ts}:${rid}`, JSON.stringify(record));
        }
        return Response.json({ ok: true, saved: record.trials.length, id: record.id }, { headers: { "Access-Control-Allow-Origin": "*" } });
      } catch (e) {
        return Response.json({ ok: false, error: String(e) }, { status: 400 });
      }
    }
    if (url.pathname === "/api/eval/results" && request.method === "GET") {
      if (!env.EVAL_KV) return Response.json({ ok: true, mushra: { listeners: 0, screened: 0, systems: {} }, abx: {} });
      const listed = await env.EVAL_KV.list({ prefix: "sub:", limit: 500 });
      const recs = (await Promise.all(listed.keys.map(k => env.EVAL_KV.get(k.name, "json")))).filter(Boolean);
      const mAll = {}, mValid = {};
      let mTotal = 0, mPassed = 0;
      const abx = {};
      for (const r of recs) {
        if (r.mode === "mushra") {
          mTotal++;
          const ok = r.mushra_screened_pass !== false;
          if (ok) mPassed++;
          for (const tr of r.trials || []) {
            for (const [sys, sc] of Object.entries(tr.scores || {})) {
              const v = Number(sc);
              if (!Number.isFinite(v)) continue;
              (mAll[sys] ||= []).push(v);
              if (ok) (mValid[sys] ||= []).push(v);
            }
          }
        } else {
          const k = `${r.modality || "unknown"}_${r.mode || "abx"}`;
          abx[k] ||= { sessions: 0, trials: 0, omni_wins: 0, orig_wins: 0, fooled: 0, omni_shown: 0 };
          abx[k].sessions++;
          for (const tr of r.trials || []) {
            abx[k].trials++;
            if (tr.mode === "turing" && tr.truth === "omni") {
              abx[k].omni_shown++;
              if (tr.choice === "orig") abx[k].fooled++;
            } else if (tr.mode === "pref" && tr.choice && tr.omniKey) {
              if (tr.choice === tr.omniKey) abx[k].omni_wins++; else abx[k].orig_wins++;
            }
          }
        }
      }
      const stats = m => Object.fromEntries(Object.entries(m).map(([k, arr]) => {
        const n = arr.length, mean = arr.reduce((a, b) => a + b, 0) / n;
        const sd = n > 1 ? Math.sqrt(arr.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
        return [k, { n, mean: +mean.toFixed(2), sd: +sd.toFixed(2), ci95: +(1.96 * sd / Math.sqrt(n)).toFixed(2) }];
      }));
      return Response.json(
        { ok: true, total_submissions: recs.length, mushra: { listeners: mTotal, screened: mPassed, systems_screened: stats(mValid), systems_all: stats(mAll) }, abx },
        { headers: { "Access-Control-Allow-Origin": "*", "Cache-Control": "no-store" } }
      );
    }

    // 3b. Client-side Offline WebGPU Player assets (decoder ONNX from HF Weights + canonical JS modules from GitHub main)
    if (url.pathname.startsWith("/api/player/models/")) {
      const rel = url.pathname.slice("/api/player/models/".length).replace(/^\/+/, "");
      if (rel.includes("..")) return new Response("Invalid path", { status: 400 });
      const weightsBase = (env.OMNI_WEIGHTS_BASE_URL || "https://huggingface.co/evan1liu/omnicodec-weights/resolve/main/exported_decoders").replace(/\/+$/, "");
      const resp = await fetch(`${weightsBase}/${rel}`, { method: request.method, headers: { "User-Agent": "OmniCodecEdge/1.0" }, redirect: "follow" });
      const outHeaders = new Headers();
      for (const h of ["content-type", "content-length", "etag", "last-modified"]) {
        const v = resp.headers.get(h);
        if (v) outHeaders.set(h, v);
      }
      if (!outHeaders.has("content-type")) outHeaders.set("Content-Type", "application/octet-stream");
      outHeaders.set("Cache-Control", "public, max-age=604800");
      outHeaders.set("Access-Control-Allow-Origin", "*");
      outHeaders.set("Cross-Origin-Resource-Policy", "same-origin");
      return new Response(request.method === "HEAD" ? null : resp.body, { status: resp.status, headers: outHeaders });
    }
    const PLAYER_JS_MAP = {
      "/player/omni_decoder.js": "https://raw.githubusercontent.com/evan1liu/omnicodec/main/web_player/omni_decoder.js",
      "/player/omni_parser.js": "https://raw.githubusercontent.com/evan1liu/omnicodec/main/web_player/omni_parser.js",
      "/player/pulse_rans.js": "https://raw.githubusercontent.com/evan1liu/omnicodec/main/web_player/pulse_rans.js",
      "/adapters/webgpu_player/zstd_msgpack.js": "https://raw.githubusercontent.com/evan1liu/omnicodec/main/adapters/webgpu_player/zstd_msgpack.js",
    };
    if (PLAYER_JS_MAP[url.pathname]) {
      const resp = await fetch(PLAYER_JS_MAP[url.pathname], { headers: { "User-Agent": "OmniCodecEdge/1.0" } });
      return new Response(resp.body, {
        status: resp.status,
        headers: {
          "Content-Type": "text/javascript; charset=utf-8",
          "Cache-Control": "public, max-age=3600",
          "Cross-Origin-Resource-Policy": "same-origin",
        },
      });
    }

    // 4. API routes -> proxy to configured GPU inference backend (HF ZeroGPU Space)
    if (url.pathname.startsWith("/api/")) {
      if (url.pathname === "/api/models_status") {
        return Response.json({ dev_panel: false });
      }
      const backend = (env.OMNI_BACKEND_URL || "").replace(/\/+$/, "");
      if (!backend) {
        if (url.pathname === "/api/health") {
          return Response.json({ status: "edge_frontend_only", version: "1.0.0", device: "Cloudflare Edge" });
        }
        if (url.pathname === "/api/presets") {
          const d = { max_compression: 16, balanced: 32, highest_quality: 55 };
          return Response.json({ presets: { image: d, audio: d, video: d }, defaults: { image: d, audio: d, video: d } });
        }
        return Response.json({ detail: "GPU backend not configured." }, { status: 503 });
      }
      const proxyReq = new Request(`${backend}${url.pathname}${url.search}`, {
        method: request.method,
        headers: request.headers,
        body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
        redirect: "follow",
      });
      const resp = await fetch(proxyReq);
      const outHeaders = new Headers(resp.headers);
      outHeaders.set("Access-Control-Allow-Origin", "*");
      return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers: outHeaders });
    }

    // 5. Never expose private dev/workspace routes publicly
    if (["/dashboard.html", "/dashboard", "/workspace", "/workspace.html", "/hive_workspace", "/hive_workspace.html"].includes(url.pathname)) {
      return new Response("Not Found", { status: 404 });
    }

    // 6. Clean page routes on omnicodec.org
    if (url.pathname === "/" || url.pathname === "/index.html") {
      return env.ASSETS.fetch(new Request(new URL("/landing", url.origin), request));
    }
    if (url.pathname === "/studio" || url.pathname === "/studio/") {
      return env.ASSETS.fetch(new Request(new URL("/", url.origin), request));
    }
    if (url.pathname === "/eval" || url.pathname === "/eval/") {
      return env.ASSETS.fetch(new Request(new URL("/blind_eval", url.origin), request));
    }
    if (url.pathname === "/mushra" || url.pathname === "/mushra/") {
      return env.ASSETS.fetch(new Request(new URL("/mushra", url.origin), request));
    }
    if (url.pathname === "/player" || url.pathname === "/player/") {
      const resp = await env.ASSETS.fetch(new Request(new URL("/player", url.origin), request));
      const h = new Headers(resp.headers);
      h.set("Cross-Origin-Opener-Policy", "same-origin");
      h.set("Cross-Origin-Embedder-Policy", "credentialless");
      return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers: h });
    }
    if (url.pathname.startsWith("/static/")) {
      return env.ASSETS.fetch(new Request(new URL(url.pathname.slice("/static".length), url.origin), request));
    }
    return env.ASSETS.fetch(request);
  },
};
