import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from rpi.local_console.runtime import MAX_IMAGE_BYTES, Console, ConsoleError


STATIC = Path(__file__).resolve().with_name("static")
STATIC_ROUTES = {"/": ("index.html", "text/html; charset=utf-8"),
                 "/index.html": ("index.html", "text/html; charset=utf-8"),
                 "/console.js": ("console.js", "text/javascript; charset=utf-8"),
                 "/console.css": ("console.css", "text/css; charset=utf-8")}
SVG_ROUTE = re.compile(r"/assets/[a-f0-9]{5}\.svg")
MAX_JSON = (MAX_IMAGE_BYTES * 4 // 3) + 4096
MAX_CONTROL_JSON = 4096


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def log_message(self, *args):
        pass

    def _response(self, status, content, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, value, status=200):
        self._response(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                       "application/json; charset=utf-8")

    def _guard(self, require_origin=False):
        port = self.server.server_port
        accepted = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            accepted.update(("localhost", "127.0.0.1"))
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if (host not in accepted or self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")
                or (origin is not None or require_origin) and origin != f"http://{host}"):
            raise ConsoleError("Pi의 로컬 콘솔 주소로 접속해 주세요.", 403)

    def _body(self, path):
        limit = MAX_JSON if path == "/api/ocr" and self.server.console.demo else MAX_CONTROL_JSON
        numbers = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") or len(numbers) != 1 or len(numbers[0]) > 8
                or not numbers[0].isascii() or not numbers[0].isdigit()):
            raise ConsoleError("요청 본문의 크기가 올바르지 않습니다.")
        size = int(numbers[0])
        if not 0 < size <= limit:
            raise ConsoleError("요청이 너무 큽니다.", 413)
        if self.headers.get_content_type() != "application/json":
            raise ConsoleError("JSON 요청만 지원합니다.", 415)
        try:
            payload = self.rfile.read(size)
            if len(payload) != size:
                raise ValueError("Incomplete request")
            value = json.loads(payload.decode("utf-8"))
        except (ValueError, OSError):
            raise ConsoleError("요청 JSON 형식이 올바르지 않습니다.") from None
        if not isinstance(value, dict):
            raise ConsoleError("요청 JSON 형식이 올바르지 않습니다.")
        return value

    def _get(self, path, query):
        console = self.server.console
        queries = {"/api/students": console.students,
                   "/api/status": console.status,
                   "/api/ocr/templates": console.list_templates}
        if path in queries:
            self._json(queries[path]())
        elif path in ("/camera.jpg", "/api/ocr/preview.jpg", "/api/ocr/photo.jpg"):
            if path == "/camera.jpg":
                jpeg = console.preview()
            elif path == "/api/ocr/preview.jpg":
                jpeg = console.ocr_preview()
            else:
                capture_id = parse_qs(query, max_num_fields=20).get("captureId", [None])[0]
                jpeg = console.get_ocr_photo(capture_id)
            if jpeg is None:
                raise ConsoleError("카메라 미리보기를 준비하고 있습니다.", 404)
            self._response(200, jpeg, "image/jpeg")
        elif path in STATIC_ROUTES or SVG_ROUTE.fullmatch(path):
            filename, media_type = STATIC_ROUTES.get(path, (path[1:], "image/svg+xml"))
            try:
                content = (self.server.static / filename).read_bytes()
            except OSError:
                raise ConsoleError("콘솔 화면 파일을 찾을 수 없습니다.", 404) from None
            self._response(200, content, media_type)
        else:
            raise ConsoleError("요청한 화면을 찾을 수 없습니다.", 404)

    def _post(self, path):
        console = self.server.console
        actions = {"/api/attention/start": console.start_attention,
                   "/api/attention/stop": console.stop_attention,
                   "/api/attention/resume": console.resume_attention,
                   "/api/attention/complete": console.complete_attention,
                   "/api/attention/retry": console.retry_attention,
                   "/api/ocr/preview/start": console.start_ocr_preview,
                   "/api/ocr/preview/stop": console.stop_ocr_preview,
                   "/api/ocr/capture": console.capture_ocr,
                   "/api/ocr": console.grade_ocr,
                   "/api/ocr/retry": console.retry_ocr}
        if path not in actions:
            raise ConsoleError("요청한 작업을 찾을 수 없습니다.", 404)
        self._json(actions[path](self._body(path)))

    def _dispatch(self, post=False):
        try:
            self._guard(require_origin=post)
            target = urlsplit(self.path)
            if post:
                self._post(target.path)
            else:
                self._get(target.path, target.query)
        except ConsoleError as error:
            self._json({"error": str(error)}, error.status)
        except ValueError:
            self._json({"error": "요청을 읽을 수 없습니다."}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch(post=True)


def make_server(port, console, static=STATIC):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.console = console
    server.static = static
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pi 안에서만 제공하는 아이루트 OCR·집중도 콘솔")
    parser.add_argument("--port", type=int, default=8765, help="Pi 로컬 포트 (기본 8765)")
    parser.add_argument("--camera-index", type=int, default=0, help="USB 카메라 장치 번호 (기본 0)")
    parser.add_argument("--template-dir", type=Path, default=Path.home() / ".config/iroute/templates",
                        help="OCR 문항 JSON 폴더. 각 파일은 question_id/bbox/expected 문항 배열 "
                             "또는 {name, questions, imageSize:[가로, 세로]} 형식입니다. "
                             "파일명은 영문·숫자·밑줄·하이픈만 사용합니다.")
    parser.add_argument("--demo", action="store_true", help="카메라 촬영 외에 로컬 JPG/PNG 파일 선택 허용")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.camera_index < 0:
        parser.error("포트는 1~65535, 카메라 번호는 0 이상이어야 합니다.")
    console = Console(args.template_dir.resolve(), args.camera_index, demo=args.demo)
    with make_server(args.port, console) as server:
        print(f"아이루트 콘솔: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
