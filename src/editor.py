"""Local browser editor for subtitle cues (python -m src VIDEO --edit).

Serves editor.html, the video (with HTTP Range support so seeking works) and a small
JSON API. Only listens on 127.0.0.1.
"""

from __future__ import annotations

import json
import mimetypes
import re
import subprocess
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from openai import OpenAI

from .cli import MODES, STYLE_KEYS, cues_path, layout, render, save_style, save_cues, video_size, with_overrides
from .translate import translate

HTML = Path(__file__).with_name("editor.html")


class _State:
    def __init__(self, args, client: OpenAI, video: Path, out_dir: Path, language: str):
        self.args, self.client, self.video, self.out_dir, self.language = args, client, video, out_dir, language
        self.path = cues_path(out_dir, args.target_lang)
        self.lock = threading.Lock()
        self.job = {"running": False, "log": "", "output": None, "error": None}
        self.size = video_size(video)

    def load(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))["cues"]

    def style(self) -> dict:
        """Computed pixel layout for the preview plus the raw settings for the style panel."""
        a = self.args
        return {**layout(a, *self.size), "secondaryScale": a.secondary_scale,
                "color": a.color, "translationColor": a.translation_color,
                "bold": a.bold, "translationBold": a.translation_bold, "font": a.font,
                "translationFirst": a.translation_first, "box": a.box, "outline": a.outline,
                "boxColor": a.box_color, "boxOpacity": a.box_opacity,
                "settings": {k: getattr(a, k) for k in STYLE_KEYS}}

    def update_style(self, settings: dict) -> None:
        clean = {}
        for k, v in settings.items():
            if k not in STYLE_KEYS:
                continue
            if k in ("font_size", "margin_v", "margin_h"):
                v = None if v in (None, "") else max(0, int(float(v)))
            elif k in ("box_padding", "box_padding_x"):
                v = None if v in (None, "") else max(0.0, float(v))
            elif k in ("secondary_scale", "outline", "box_opacity"):
                v = float(v)
            elif k in ("bold", "translation_bold", "translation_first", "douyin", "box"):
                v = bool(v)
            else:
                v = str(v).strip()
                if k.endswith("color") and not re.fullmatch(r"#[0-9A-Fa-f]{6}", v):
                    raise ValueError(f"bad colour {v!r}")
            clean[k] = v
        if clean.get("font_size") == 0:
            raise ValueError("font size must be > 0")
        self.args = with_overrides(self.args, **clean)
        save_style(self.out_dir, self.args)


def _clean(cues: list) -> list[dict]:
    out = []
    for c in cues:
        start, end = float(c["start"]), float(c["end"])
        if end <= start:
            raise ValueError(f"cue at {start:.2f}s ends before it starts")
        out.append({"start": round(start, 3), "end": round(end, 3),
                    "text": str(c.get("text", "")).strip(), "translation": str(c.get("translation", "")).strip()})
    return sorted(out, key=lambda c: c["start"])


COMMON_FONTS = ["PingFang SC", "Hiragino Sans GB", "Heiti SC", "Songti SC", "Kaiti SC", "Yuanti SC",
                "STSong", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "Arial", "Helvetica"]


def list_fonts() -> list[str]:
    """Common CJK fonts first, then whatever fontconfig reports (if installed)."""
    found = []
    try:
        out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=10).stdout
        found = sorted({line.split(",")[0].replace("\\", "").strip() for line in out.splitlines()
                        if line.strip() and not line.startswith(".")})
    except (OSError, subprocess.SubprocessError):
        pass
    return COMMON_FONTS + [f for f in found if f not in COMMON_FONTS]


def make_handler(state: _State):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):  # keep the terminal quiet
            pass

        # ---- helpers
        def _json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _file(self, path: Path, ctype: str | None = None):
            size = path.stat().st_size
            ctype = ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            start, end = 0, size - 1
            m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:  # suffix range: last N bytes
                    start = max(0, size - int(m.group(2)))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # browser cancelled the request while seeking

        # ---- routes
        def do_GET(self):
            route = self.path.split("?")[0]
            if route == "/":
                self._file(HTML, "text/html; charset=utf-8")
            elif route == "/video":
                self._file(state.video)
            elif route.startswith("/output/"):
                p = (state.out_dir / route.removeprefix("/output/")).resolve()
                if p.parent != state.out_dir or not p.exists():
                    return self._json({"error": "not found"}, 404)
                self._file(p)
            elif route == "/api/cues":
                with state.lock:
                    cues = state.load()
                self._json({"cues": cues, "language": state.language, "target": state.args.target_lang,
                            "mode": state.args.mode, "modes": MODES, "video": state.video.name,
                            "style": state.style()})
            elif route == "/api/render":
                self._json(state.job)
            elif route == "/api/fonts":
                self._json({"fonts": list_fonts()})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            route = self.path.split("?")[0]
            try:
                body = self._body()
                if route == "/api/cues":
                    cues = _clean(body["cues"])
                    with state.lock:
                        save_cues(state.path, cues, state.language, state.args.target_lang)
                    self._json({"ok": True, "cues": cues})
                elif route == "/api/style":
                    state.update_style(body.get("settings", {}))
                    self._json({"style": state.style()})
                elif route == "/api/translate":
                    a = state.args
                    result = translate(state.client, a.translate_model, a.target_lang, body["texts"],
                                       a.batch_size, context=body.get("context", ""))
                    self._json({"translations": result})
                elif route == "/api/render":
                    self._start_render(body)
                else:
                    self._json({"error": "not found"}, 404)
            except Exception as e:  # report to the page instead of dropping the connection
                traceback.print_exc()
                self._json({"error": str(e)}, 400)

        def _start_render(self, body):
            if state.job["running"]:
                return self._json({"error": "a render is already running"}, 409)
            mode = body.get("mode", state.args.mode)
            if mode not in MODES:
                return self._json({"error": f"unknown mode {mode}"}, 400)
            args = with_overrides(state.args, mode=mode, soft=bool(body.get("soft")), subs_only=False)
            with state.lock:
                cues = state.load()
            state.job = {"running": True, "log": f"Rendering {mode} ...", "output": None, "error": None}

            def run():
                try:
                    out = render(args, state.video, state.out_dir, cues, state.language)
                    state.job.update(output=out.name if out else None, log=f"Done: {out}")
                except Exception as e:
                    traceback.print_exc()
                    state.job.update(error=str(e))
                finally:
                    state.job["running"] = False

            threading.Thread(target=run, daemon=True).start()
            self._json(state.job)

    return Handler


def serve(args, client: OpenAI, video: Path, out_dir: Path, language: str) -> None:
    state = _State(args, client, video, out_dir, language)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Subtitle editor running at {url}  (Ctrl+C to stop)")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
