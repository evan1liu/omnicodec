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
  "/paper": "https://github.com/evan1liu/omnicodec/blob/v1.0.0/paper/OMNICODEC_PAPER.md",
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
      return Response.json({ ok: true, saved: 0 });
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
    if (url.pathname.startsWith("/static/")) {
      return env.ASSETS.fetch(new Request(new URL(url.pathname.slice("/static".length), url.origin), request));
    }
    return env.ASSETS.fetch(request);
  },
};
