from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import mimetypes
import re

import os
REPO_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_DIR / "demo"
TB_DIR = Path(os.environ.get("TROMPETBOX_DIR", str(REPO_DIR.parent / "TrompetBox")))
SAMPLES_DIR = TB_DIR / "assets" / "trumpet-samples"
SALAMANDER_DIR = Path(os.environ.get("SALAMANDER_DIR", str(REPO_DIR / "local_audio" / "salamander")))
AUBIER_MP3 = Path(os.environ.get("REFERENCE_TRUMPET_AUDIO", str(REPO_DIR / "local_audio" / "charlier2_reference.mp3")))
RENDERS_DIR = DEMO_DIR / "audio"
SAFE_WAV_RE = re.compile(r"^[a-z0-9_]+\.wav$")


class ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


class DemoHandler(BaseHTTPRequestHandler):
    def _send_file(self, path: Path, content_type: str | None = None, cache_control: str = "no-store") -> None:
        if not path.is_file():
            self.send_error(404, "Not Found")
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        if route in ("/", "/demo.html"):
            self._send_file(DEMO_DIR / "trumpet_synth_demo.html", "text/html; charset=utf-8")
            return
        if route == "/demo_data.json":
            res_json = REPO_DIR / "results" / "trumpet_demo_data.json"
            self._send_file(res_json if res_json.is_file() else DEMO_DIR / "trumpet_demo_data.json", "application/json; charset=utf-8")
            return
        if route == "/aubier_calibration.json":
            self._send_file(DEMO_DIR / "aubier_charlier2_calibration.json", "application/json; charset=utf-8")
            return
        if route == "/aubier_ddsp_atlas.json":
            self._send_file(DEMO_DIR / "aubier_ddsp_atlas.json", "application/json; charset=utf-8")
            return
        if route == "/aubier_neural_ddsp_weights.json":
            self._send_file(DEMO_DIR / "aubier_neural_ddsp_weights.json", "application/json; charset=utf-8")
            return
        if route == "/render_ab.html":
            self._send_file(DEMO_DIR / "render_ab.html", "text/html; charset=utf-8")
            return
        if route == "/trumpet-synth.js":
            self._send_file(TB_DIR / "trumpet-synth.js", "application/javascript; charset=utf-8")
            return
        if route == "/trumpet-synth-v2.js":
            self._send_file(DEMO_DIR / "trumpet-synth-v2.js", "application/javascript; charset=utf-8")
            return
        if route == "/trumpet-synth-v2b.js":
            self._send_file(DEMO_DIR / "trumpet-synth-v2b.js", "application/javascript; charset=utf-8")
            return
        if route == "/trumpet-synth-ddsp.js":
            self._send_file(DEMO_DIR / "trumpet-synth-ddsp.js", "application/javascript; charset=utf-8")
            return
        if route == "/trumpet-ddsp-worklet.js":
            self._send_file(DEMO_DIR / "trumpet-ddsp-worklet.js", "application/javascript; charset=utf-8")
            return
        if route == "/trumpet-synth-ddsp-v3b.js":
            self._send_file(DEMO_DIR / "trumpet-synth-ddsp-v3b.js", "application/javascript; charset=utf-8")
            return
        if route == "/trumpet-ddsp-neural-worklet.js":
            self._send_file(DEMO_DIR / "trumpet-ddsp-neural-worklet.js", "application/javascript; charset=utf-8")
            return
        if route == "/audio/aubier_charlier2.mp3":
            self._send_file(AUBIER_MP3, "audio/mpeg", cache_control="public, max-age=86400")
            return
        if route.startswith("/audio/salamander/"):
            rel = route[len("/audio/salamander/"):]
            safe_name = Path(rel).name
            if not safe_name or safe_name != rel or safe_name.startswith(".") or ".." in rel:
                self.send_error(400, "Invalid asset path")
                return
            self._send_file(SALAMANDER_DIR / safe_name, "audio/mpeg", cache_control="public, max-age=86400")
            return
        if route.startswith("/assets/trumpet-samples/"):
            rel = route[len("/assets/trumpet-samples/"):]
            safe_name = Path(rel).name
            if not safe_name or safe_name != rel or safe_name.startswith("."):
                self.send_error(400, "Invalid asset path")
                return
            self._send_file(SAMPLES_DIR / safe_name)
            return
        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        if route.startswith("/save_render/"):
            name = route[len("/save_render/"):]
            if not SAFE_WAV_RE.match(name):
                self.send_error(400, "Invalid render filename")
                return
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0 or length > 64 * 1024 * 1024:
                self.send_error(400, "Invalid payload size")
                return
            body = self.rfile.read(length)
            RENDERS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = RENDERS_DIR / name
            out_path.write_bytes(body)
            resp = f'{{"saved":"{name}","bytes":{len(body)}}}'.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            return
        self.send_error(404, "Not Found")

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    server = ReuseServer(("127.0.0.1", 8765), DemoHandler)
    print("Serving real trumpet-synth A/B demo at http://127.0.0.1:8765/demo.html", flush=True)
    server.serve_forever()
