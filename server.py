"""GeoPipe 工具箱与工具编排智能体 —— Python 标准库 HTTP 服务。

启动：python server.py
访问：http://127.0.0.1:8000
"""

import base64
import json
import os
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from app import batch, benchmark, cpp_kernels, executor, imageio, native, planner, samples, store, tools

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = store.DATA_DIR / "uploads"
MAX_BODY = 10 * 1024 * 1024


def _resolve_image(spec: dict | None, default: str = "scene-rgb.png") -> imageio.ImageData:
    if not spec:
        return samples.get_sample_image(default)
    if spec.get("sample"):
        return samples.get_sample_image(str(spec["sample"]))
    if spec.get("image_id"):
        path = UPLOADS_DIR / (Path(str(spec["image_id"])).stem + ".png")
        if not path.is_file():
            raise ValueError(f"影像不存在：{spec['image_id']}")
        return imageio.load_image(path.read_bytes(), path.stem)
    if spec.get("data"):
        return imageio.load_image(imageio.decode_data_url(str(spec["data"])), spec.get("name", "upload.png"))
    raise ValueError("影像描述需包含 sample / image_id / data 之一")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.is_file():
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        mime = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
        }.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            raise ValueError("请求体为空或超过 10MB")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            self._send_json({
                "status": "ok",
                "tools": len(tools.TOOLS),
                "samples": len(samples.ensure_samples()),
                "uploads": len(list(UPLOADS_DIR.glob("*.png"))) if UPLOADS_DIR.is_dir() else 0,
                "capabilities": {
                    "rule_planner": True,
                    "pipeline_dsl": True,
                    "opencv": imageio.cv2 is not None,
                    "native_cpp": native.available(),
                    "llm_planner": bool(os.environ.get("GEOTOOL_LLM_API_KEY")),
                },
                "native": native.status(),
                "native_tools": sorted(cpp_kernels.NATIVE_TOOLS),
            })
            return
        if path == "/api/native":
            self._send_json({"native": native.status(), "native_tools": sorted(cpp_kernels.NATIVE_TOOLS)})
            return
        if path == "/api/tools":
            self._send_json({"tools": tools.public_tools()})
            return
        if path == "/api/samples":
            self._send_json({"samples": samples.ensure_samples()})
            return
        if path == "/api/images":
            items = []
            if UPLOADS_DIR.is_dir():
                for p in sorted(UPLOADS_DIR.glob("*.png"), reverse=True):
                    img = imageio.load_image(p.read_bytes(), p.stem)
                    items.append({
                        "image_id": p.stem, "title": p.stem,
                        "preview": imageio.preview(img.array),
                        "width": img.width, "height": img.height, "bands": img.bands,
                    })
            self._send_json({"images": items})
            return
        if path == "/api/history":
            self._send_json({"history": executor.load_history()})
            return
        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html")
            return
        if path.startswith("/static/"):
            target = (STATIC_DIR / path[len("/static/"):]).resolve()
            if target.is_relative_to(STATIC_DIR.resolve()):
                self._send_file(target)
            else:
                self._send_json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/images":
                raw = imageio.decode_data_url(data.get("data", ""))
                img = imageio.load_image(raw, data.get("name", "upload.png"))
                UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                iid = "img_" + uuid.uuid4().hex[:10]
                (UPLOADS_DIR / f"{iid}.png").write_bytes(
                    base64.b64decode(imageio.encode_png(img.array).split(",", 1)[1])
                )
                self._send_json({
                    "image_id": iid, "title": img.name, "preview": imageio.preview(img.array),
                    "width": img.width, "height": img.height, "bands": img.bands,
                }, HTTPStatus.CREATED)
                return

            if path == "/api/plan":
                self._send_json(planner.plan(data.get("query", ""), data.get("steps")))
                return

            if path == "/api/bench":
                self._send_json(benchmark.run(
                    size=data.get("size", 512),
                    repeats=data.get("repeats", 3),
                    tool=data.get("tool"),
                ))
                return

            if path == "/api/run":
                primary = _resolve_image(data.get("primary"), default="scene-rgb.png")
                secondary = _resolve_image(data["secondary"]) if data.get("secondary") else None
                plan = planner.plan(data.get("query", ""), data.get("steps"))
                result = executor.execute(plan, primary, secondary)
                self._send_json(result)
                return

            if path == "/api/batch":
                directory = data.get("directory", "")
                if not directory:
                    raise ValueError("缺少 directory（待处理影像目录）")
                result = batch.run_directory(
                    data.get("query", ""), directory,
                    pattern=data.get("pattern", "*"),
                    steps=data.get("steps"),
                    secondary_dir=data.get("secondary_dir"),
                    out_dir=data.get("out_dir"),
                    save_images=bool(data.get("save_images")),
                )
                result["csv"] = batch.to_csv(result)
                result["markdown"] = batch.to_markdown(result)
                self._send_json(result)
                return

            if path.startswith("/api/tools/"):
                name = path.split("/")[-1]
                if name not in tools.TOOLS:
                    self._send_json({"error": "未知工具"}, HTTPStatus.NOT_FOUND)
                    return
                primary = _resolve_image(data.get("primary"), default="scene-rgb.png")
                secondary = _resolve_image(data["secondary"]) if data.get("secondary") else None
                plan = {"query": f"直接调用 {name}", "source": "explicit",
                        "steps": [{"tool": name, "params": data.get("params", {})}]}
                self._send_json(executor.execute(plan, primary, secondary))
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError, KeyError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": f"服务异常：{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    samples.ensure_samples()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"GeoPipe 工具编排智能体已启动：http://{host}:{port}")
    print("按 Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
