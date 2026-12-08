# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Ephemeral read-only HTTP server for TP=2 peer weight sync."""

import os
import posixpath
import shutil
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def load_allowlist(manifest_path: str) -> set[str]:
    allowed: set[str] = set()
    with open(manifest_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("  ", 1)
            if len(parts) == 2 and parts[1]:
                allowed.add(posixpath.normpath(parts[1]))
    return allowed


def main() -> None:
    bind_host, port_s, model_dir_s, manifest_s, rev, state_dir_s = sys.argv[1:7]
    model_dir = Path(model_dir_s).resolve()
    state_dir = Path(state_dir_s)
    allowed = load_allowlist(manifest_s)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/status":
                (state_dir / "peer_seen").touch()
                st = "ready" if (state_dir / "ready").is_file() else "downloading"
                body = f"{st} {rev}\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path.startswith("/files/") and (state_dir / "ready").is_file():
                (state_dir / "peer_seen").touch()
                rel = urllib.parse.unquote(parsed.path[len("/files/") :]).lstrip("/")
                norm = posixpath.normpath(rel)
                if norm not in allowed or norm.startswith("..") or os.path.isabs(norm):
                    self.send_error(404)
                    return
                target = (model_dir / norm).resolve()
                if not target.is_relative_to(model_dir) or not target.is_file():
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(target.stat().st_size))
                self.end_headers()
                with target.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile, length=1048576)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            if urllib.parse.urlsplit(self.path).path == "/synced":
                (state_dir / "peer_synced").touch()
                self.send_response(200)
                self.send_header("Content-Length", "3")
                self.end_headers()
                self.wfile.write(b"ok\n")
                return
            self.send_error(404)

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True

    srv = Server((bind_host, int(port_s)), Handler)
    (state_dir / "listening").touch()
    srv.serve_forever()


if __name__ == "__main__":
    main()
