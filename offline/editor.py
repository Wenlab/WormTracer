"""Serve the local centerline editor with python -m offline.editor."""

import argparse
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

import cv2

from .corrections import Conflict, Recording


RESULTS = Path(r"D:\data\WormTracer_results\20261124_ir_wt_smoothed")
IMAGES = Path(r"F:\Yukun-Cheng\data\20261124")
WEB = Path(__file__).with_name("editor_web")
ASSETS = {"index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript",
          "viewer.js": "text/javascript", "timeline.js": "text/javascript"}


class Editor:
    def __init__(self, results, images, output):
        self.results = results.resolve()
        self.images = images
        self.output = output.resolve()
        if self.output == self.results:
            raise ValueError("请选择独立的校正输出目录")
        paths = self.results.glob("w*/session_*/image_*/centerlines.npz")
        folders = [path.parent.relative_to(self.results) for path in paths]
        self.folders = sorted(folders, key=lambda f: (len(f.parts[0]), f.parts))
        if not self.folders:
            raise ValueError(f"没有找到 centerlines.npz 文件 {self.results}")
        self.recordings = {}
        self.lock = threading.Lock()

    def catalog(self):
        items = []
        for folder in self.folders:
            summary = self.results / folder / "summary.json"
            info = json.loads(summary.read_text(encoding="utf-8"))
            items.append(dict(worm=folder.parts[0], name=folder.name, count=info["frames"]))
        return dict(dataset=self.results.name, recordings=items, results=str(self.results),
                    images=str(self.images.resolve()), output=str(self.output))

    def recording(self, index):
        if not 0 <= index < len(self.folders):
            raise ValueError("未找到记录")
        with self.lock:
            if index not in self.recordings:
                folder = self.folders[index]
                self.recordings[index] = Recording(self.results / folder / "centerlines.npz",
                                                   self.images / folder, self.output / folder)
            return self.recordings[index]


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if str(code) != "200":
            super().log_request(code, size)

    def send_data(self, content, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "private, max-age=3600" if mime == "image/png" else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def json(self, value, code=200):
        self.send_data(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                  separators=(",", ":")).encode(), "application/json; charset=utf-8", code)

    def route(self):
        url = urlsplit(self.path)
        path = url.path
        params = parse_qs(url.query)
        editor = self.server.editor
        if self.command == "GET":
            asset = "index.html" if path == "/" else path[1:]
            if asset in ASSETS:
                return self.send_data((WEB / asset).read_bytes(), ASSETS[asset] + "; charset=utf-8")
            if path == "/api/catalog":
                return self.json(editor.catalog())
            if path not in ("/api/timeline", "/api/frame", "/api/image"):
                return self.json({"error": "路径不存在"}, 404)
            recording = editor.recording(int(params["recording"][0]))
            if path == "/api/timeline":
                return self.json(recording.timeline())
            index = int(params["index"][0])
            if path == "/api/frame":
                return self.json(recording.frame(index))
            return self.send_data(recording.image(index), "image/png")

        origin = self.headers.get("Origin")
        allowed = {f"http://{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        if origin and origin not in allowed:
            return self.json({"error": "请在本机页面操作"}, 403)
        size = int(self.headers.get("Content-Length", 0))
        if self.headers.get_content_type() != "application/json" or not 0 < size <= 1_000_000:
            raise ValueError("请求格式或大小无效")
        command = json.loads(self.rfile.read(size))
        if not isinstance(command, dict):
            raise ValueError("操作格式无效")
        recording = editor.recording(int(params["recording"][0]))
        if path == "/api/change":
            return self.json(recording.change(command))
        if path == "/api/export":
            return self.json(recording.export(command.get("revision")))
        return self.json({"error": "路径不存在"}, 404)

    def respond(self):
        try:
            self.route()
        except Conflict as exc:
            self.json({"error": str(exc)}, 409)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            self.json({"error": str(exc)}, 400)
        except (OSError, sqlite3.Error, cv2.error) as exc:
            self.json({"error": str(exc)}, 500)

    do_GET = do_POST = respond


def already_running(port, editor):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/api/catalog")
        response = connection.getresponse()
        return response.status == 200 and json.loads(response.read()) == editor.catalog()
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description="WormTracer 中心线手动校正")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--output", type=Path, help="校正记录和导出文件的根目录")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="打开默认浏览器")
    args = parser.parse_args()
    output = args.output or args.results.with_name(args.results.name + "_manual")
    editor = Editor(args.results, args.images, output)
    if args.open and args.port and already_running(args.port, editor):
        webbrowser.open(f"http://127.0.0.1:{args.port}/")
        return
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.editor = editor
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"WormTracer  {url}  ({len(editor.folders)} recordings)\n"
              f"Output  {editor.output}\nCtrl+C to stop", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
