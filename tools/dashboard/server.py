"""HTTP server and static exporter for the Swarm-Flow Drone Task-Construction Dashboard."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import socket
import sys
from urllib.parse import unquote, urlparse

from tools.dashboard.scanner import build_overview
from tools.dashboard.reviews import Conflict, ReviewStore
from tools.dashboard.review_sync import ModelScope, ReviewSync

DASHBOARD_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = DASHBOARD_DIR / "templates"
STATIC_DIR = DASHBOARD_DIR / "static"
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def _safe_under(root: Path, rel_parts: list[str]) -> Path | None:
    if not rel_parts or any(p in ("", ".", "..") or "\\" in p for p in rel_parts):
        return None
    root_resolved = root.resolve()
    candidate = (root_resolved.joinpath(*rel_parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def render_static_html(repo_root: Path, extra_runs_dirs: list[Path] | None = None) -> str:
    """Render a self-contained static HTML file with embedded CSS, JS, and JSON data."""
    overview = build_overview(repo_root, extra_runs_dirs=extra_runs_dirs)
    html = (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "dashboard.css").read_text(encoding="utf-8")
    canvas_js = (STATIC_DIR / "canvas.js").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    payload = json.dumps(overview, ensure_ascii=False).replace("</", "<\\/")
    html = html.replace(
        '<link rel="stylesheet" href="/static/dashboard.css">',
        f"<style>\n{css}\n</style>",
    )
    html = html.replace(
        "<!-- BOOTSTRAP_DATA -->",
        f"<script>window.__SWARMFLOW_STATIC_DATA__ = {payload};</script>",
    )
    html = html.replace(
        '<script src="/static/canvas.js"></script>\n  <script src="/static/app.js"></script>',
        f"<script>\n{canvas_js}\n</script>\n  <script>\n{app_js}\n</script>",
    )
    return html


class DashboardHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, repo_root: Path, extra_runs_dirs: list[Path] | None = None):
        self.repo_root = repo_root.resolve()
        self.extra_runs_dirs = [p.resolve() for p in (extra_runs_dirs or [])]
        self.reviews = ReviewStore(self.repo_root / "work_dirs/cofly-review")
        self.sync = ReviewSync(self.reviews, ModelScope())
        super().__init__(server_address, DashboardHandler)

    def runs_root_map(self) -> dict[str, Path]:
        mapping = {"default": (self.repo_root / "datasets/multidrone_language/runs").resolve()}
        for idx, p in enumerate(self.extra_runs_dirs):
            mapping[f"extra_{idx}"] = p
        return mapping


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardHTTPServer

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        if getattr(self.server, "quiet", False):
            return
        super().log_message(format, *args)

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                return

    def _send_json(self, obj: object, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _send_file(self, path: Path) -> None:
        ctype, _ = mimetypes.guess_type(str(path))
        content_type = ctype or "application/octet-stream"
        if content_type.startswith(("text/", "application/javascript", "application/json")):
            content_type += "; charset=utf-8"
        size = path.stat().st_size
        range_header = self.headers.get("Range")
        if range_header:
            match = RANGE_RE.match(range_header.strip())
            if not match:
                self._send_bytes(
                    b"Invalid Range",
                    "text/plain; charset=utf-8",
                    status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                    extra_headers={"Content-Range": f"bytes */{size}"},
                )
                return
            start_s, end_s = match.groups()
            if not start_s and not end_s:
                self._send_bytes(
                    b"Range Not Satisfiable",
                    "text/plain; charset=utf-8",
                    status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                    extra_headers={"Content-Range": f"bytes */{size}"},
                )
                return
            if not start_s:
                suffix = int(end_s)
                if suffix == 0 or size == 0:
                    self._send_bytes(
                        b"Range Not Satisfiable",
                        "text/plain; charset=utf-8",
                        status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        extra_headers={"Content-Range": f"bytes */{size}"},
                    )
                    return
                start = max(0, size - suffix)
                end = size - 1
            else:
                start = int(start_s)
                end = int(end_s) if end_s else size - 1
                if size == 0 or start >= size or end < start:
                    self._send_bytes(
                        b"Range Not Satisfiable",
                        "text/plain; charset=utf-8",
                        status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        extra_headers={"Content-Range": f"bytes */{size}"},
                    )
                    return
                end = min(end, size - 1)
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            if self.command != "HEAD":
                try:
                    with path.open("rb") as fh:
                        fh.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = fh.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        if content_type.startswith(("text/", "application/javascript", "application/json")):
            self.send_header("Cache-Control", "no-store")
        if content_type.startswith("text/html"):
            host = urlparse("//" + self.headers.get("Host", "")).hostname or ""
            ancestors = "'self'"
            if path.name == "home.html" and re.fullmatch(r"[a-zA-Z0-9.-]+", host):
                ancestors += f" http://{host}:8415"
            self.send_header("Content-Security-Policy", "frame-ancestors " + ancestors)
        self.end_headers()
        if self.command != "HEAD":
            try:
                with path.open("rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        if self.path not in ("/api/review", "/api/sync"):
            return self._send_json({"error": "接口不存在"}, 404)
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self._send_json({"error": "仅允许在本站提交"}, 403)
        if self.headers.get_content_type() != "application/json":
            return self._send_json({"error": "仅接受 JSON"}, 415)
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,5}", length) or not 0 < int(length) <= 32768:
            return self._send_json({"error": "请求大小无效"}, 413)
        try:
            data = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            return self._send_json({"error": "请求格式有误"}, 400)
        if not isinstance(data, dict):
            return self._send_json({"error": "请提供 JSON 对象"}, 400)
        try:
            if self.path == "/api/review":
                result = self.server.reviews.save(data)
            else:
                result = self.server.sync.start(data.get("kind"), data.get("action"))
        except Conflict as exc:
            return self._send_json({"error": str(exc)}, 409)
        except ValueError as exc:
            return self._send_json({"error": str(exc)}, 400)
        except OSError:
            return self._send_json({"error": "写入失败，请检查存储状态"}, 503)
        self._send_json(result)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path in ("/", "/review", "/review/"):
            template = "home.html" if path == "/" else "review.html"
            return self._send_file(TEMPLATES_DIR / template)

        if path in ("/api/review", "/api/sync"):
            try:
                result = self.server.reviews.view() if path == "/api/review" else self.server.sync.status()
            except (OSError, ValueError, KeyError):
                return self._send_json({"error": "无法读取评审数据，请核对题目和视频包"}, 503)
            return self._send_json(result)

        if path.startswith("/media/review/"):
            video = self.server.reviews.media.get(path.removeprefix("/media/review/"))
            if video is None:
                return self._send_json({"error": "视频不存在或已更新"}, 404)
            return self._send_file(video)

        if path == "/api/health":
            self._send_json({"status": "ok", "service": "swarm-flow-dashboard"})
            return

        if path == "/api/overview":
            self._send_json(build_overview(self.server.repo_root, self.server.extra_runs_dirs))
            return

        if path == "/api/tasks":
            ov = build_overview(self.server.repo_root, self.server.extra_runs_dirs)
            self._send_json({"tasks": ov["tasks"], "counts": ov["counts"]})
            return

        if path.startswith("/api/tasks/"):
            task_id = path[len("/api/tasks/"):].strip("/")
            ov = build_overview(self.server.repo_root, self.server.extra_runs_dirs)
            for task in ov["tasks"]:
                if task["id"] == task_id:
                    self._send_json({"task": task, "readiness": ov["readiness"], "generated_at": ov["generated_at"]})
                    return
            self._send_json({"error": f"Unknown task: {task_id}"}, status=404)
            return

        if path == "/api/scenes":
            ov = build_overview(self.server.repo_root, self.server.extra_runs_dirs)
            self._send_json({"scenes": ov["scenes"], "sites": ov["sites"], "actors": ov["actors"], "readiness": ov["readiness"]})
            return

        if path == "/api/runs":
            ov = build_overview(self.server.repo_root, self.server.extra_runs_dirs)
            self._send_json({"runs": ov["runs"], "readiness": ov["readiness"]})
            return

        if path == "/api/evals":
            ov = build_overview(self.server.repo_root, self.server.extra_runs_dirs)
            self._send_json(ov["evals"])
            return

        if path.startswith("/static/"):
            parts = [p for p in path[len("/static/"):].split("/") if p]
            target = _safe_under(STATIC_DIR, parts)
            if target is None:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            self._send_file(target)
            return

        if path.startswith("/media/evals/") or path.startswith("/media/eval/"):
            prefix = "/media/evals/" if path.startswith("/media/evals/") else "/media/eval/"
            parts = [p for p in path[len(prefix):].split("/") if p]
            if not parts:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            eval_root = (self.server.repo_root / "tools/cofly_eval/results").resolve()
            target = _safe_under(eval_root, parts)
            if target is None or target.suffix.lower() != ".mp4":
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            self._send_file(target)
            return

        if path.startswith("/media/benchmarks/"):
            parts = [p for p in path[len("/media/benchmarks/"):].split("/") if p]
            if len(parts) < 2:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            bench_root = (self.server.repo_root / "datasets/multidrone_language/benchmarks").resolve()
            target = _safe_under(bench_root, parts)
            if target is None or target.suffix.lower() not in {".mp4", ".jpg", ".png"}:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            self._send_file(target)
            return

        if path.startswith("/media/runs/"):
            parts = [p for p in path[len("/media/runs/"):].split("/") if p]
            if len(parts) < 2:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            root_key, rel_parts = parts[0], parts[1:]
            root_dir = self.server.runs_root_map().get(root_key)
            if root_dir is None:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            target = _safe_under(root_dir, rel_parts)
            if target is None:
                self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)
                return
            self._send_file(target)
            return

        if path in ("/progress", "/progress/", "/evals", "/evals/", "/tasks", "/tasks/", "/scenes", "/scenes/", "/runs", "/runs/") or path.startswith("/task/"):
            html = (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8").encode("utf-8")
            self._send_bytes(html, "text/html; charset=utf-8")
            return

        self._send_bytes(b"Not found", "text/plain; charset=utf-8", status=404)


def create_server(repo_root: Path, host: str = "127.0.0.1", port: int = 8416, extra_runs_dirs: list[Path] | None = None, quiet: bool = False) -> DashboardHTTPServer:
    srv = DashboardHTTPServer((host, port), repo_root=repo_root, extra_runs_dirs=extra_runs_dirs)
    srv.quiet = quiet  # type: ignore[attr-defined]
    return srv


def main() -> None:
    parser = argparse.ArgumentParser(description="Swarm-Flow Drone Task-Construction Dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8416)
    parser.add_argument("--root", type=Path, default=DASHBOARD_DIR.parents[1])
    parser.add_argument("--modelscope-stdin", action="store_true", help="Read the ModelScope credential from stdin")
    parser.add_argument("--runs-dir", action="append", type=Path, default=[], help="Additional runs directory to scan")
    parser.add_argument("--export-html", type=Path, default=None, help="Export a self-contained static HTML snapshot and exit")
    args = parser.parse_args()

    if args.export_html is not None:
        args.export_html.parent.mkdir(parents=True, exist_ok=True)
        args.export_html.write_text(render_static_html(args.root, extra_runs_dirs=args.runs_dir), encoding="utf-8")
        print(f"Exported static dashboard to {args.export_html.resolve()}")
        return

    srv = create_server(args.root, host=args.host, port=args.port, extra_runs_dirs=args.runs_dir)
    if args.modelscope_stdin:
        srv.sync.remote = ModelScope(sys.stdin.read().strip())
    srv.reviews.refresh()
    host_display = args.host if args.host != "0.0.0.0" else socket.gethostname()
    print(f"Swarm-Flow Dashboard listening on http://{args.host}:{args.port}/ (host: {host_display})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
