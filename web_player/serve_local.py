#!/usr/bin/env python3
"""Zero-dependency local HTTP server for the offline `web_player/` (COOP/COEP for WASM SIMD)."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _OfflineHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", ""):
            self.send_response(302)
            self.send_header("Location", "/web_player/index.html")
            self.end_headers()
            return
        super().do_GET()


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve OmniCodec offline web_player/ locally.")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    handler = partial(_OfflineHandler, directory=str(repo_root))
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"OmniCodec Offline Player: http://{args.host}:{args.port}/web_player/index.html", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
