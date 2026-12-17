/**
 * OmniCodec Studio — Cloudflare Worker Entrypoint
 *
 * Serves the static OmniCodec Web Studio directly from Cloudflare's Global Edge
 * and proxies /api/* requests to your configured GPU inference backend
 * (set via `wrangler secret put OMNI_BACKEND_URL` or vars in wrangler.jsonc).
 */
export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // Handle API routes by forwarding to the GPU inference backend
    if (url.pathname.startsWith("/api/")) {
      const backend = (env.OMNI_BACKEND_URL || "").replace(/\/+$/, "");
      if (!backend) {
        if (url.pathname === "/api/health") {
          return Response.json({
            status: "edge_frontend_only",
            version: "1.0.0",
            device: "Cloudflare Edge (connect OMNI_BACKEND_URL for live GPU compression)",
          });
        }
        if (url.pathname === "/api/models_status") {
          return Response.json({ dev_panel: false });
        }
        if (url.pathname === "/api/presets") {
          const d = { max_compression: 16, balanced: 32, highest_quality: 55 };
          return Response.json({ presets: { image: d, audio: d, video: d }, defaults: { image: d, audio: d, video: d } });
        }
        const evalBase = (env.OMNI_EVAL_PUBLIC_BASE_URL || "https://huggingface.co/datasets/evan1liu/omnicodec-eval-public/resolve/main").replace(/\/+$/, "");
        if (url.pathname === "/api/eval/suites") {
          return fetch(`${evalBase}/manifest.json`, { headers: { "User-Agent": "OmniCodecEdge/1.0" } });
        }
        if (url.pathname.startsWith("/api/eval/media/")) {
          const rel = url.pathname.slice("/api/eval/media/".length).replace(/^\/+/, "");
          if (rel.includes("..")) return new Response("Invalid path", { status: 400 });
          return Response.redirect(`${evalBase}/${rel}`, 307);
        }
        if (url.pathname === "/api/eval/submit" && request.method === "POST") {
          return Response.json({ ok: true, saved: 0 });
        }
        return Response.json(
          {
            detail:
              "GPU inference backend URL is not configured yet. Set OMNI_BACKEND_URL with `npx wrangler secret put OMNI_BACKEND_URL` pointing to your OmniCodec GPU server.",
          },
          { status: 503 }
        );
      }

      const targetUrl = `${backend}${url.pathname}${url.search}`;
      const proxyReq = new Request(targetUrl, {
        method: request.method,
        headers: request.headers,
        body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
        redirect: "follow",
      });
      const resp = await fetch(proxyReq);
      const outHeaders = new Headers(resp.headers);
      outHeaders.set("Access-Control-Allow-Origin", "*");
      return new Response(resp.body, {
        status: resp.status,
        statusText: resp.statusText,
        headers: outHeaders,
      });
    }

    // Never expose private dev dashboard on public Cloudflare Edge; serve public /eval cleanly
    if (url.pathname === "/dashboard.html" || url.pathname === "/dashboard") {
      return new Response("Not Found", { status: 404 });
    }
    if (url.pathname === "/eval") {
      return env.ASSETS.fetch(new Request(new URL("/blind_eval", url.origin), request));
    }

    // Serve /static/{studio.css,media_player.js} from ASSETS root directory
    if (url.pathname.startsWith("/static/")) {
      const assetUrl = new URL(url.pathname.slice("/static".length), url.origin);
      return env.ASSETS.fetch(new Request(assetUrl, request));
    }

    // Serve the Web Studio UI assets directly from Cloudflare Edge
    return env.ASSETS.fetch(request);
  },
};
