"""Audio extraction and speech-to-text via an OpenAI-compatible Whisper endpoint."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from openai import OpenAI


@dataclass
class Segment:
    start: float
    end: float
    text: str


def extract_audio(video: Path, out: Path) -> Path:
    """Extract a small mono 16 kHz mp3 (Whisper's native rate; keeps upload small)."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn", "-ac", "1",
         "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k", str(out)],
        check=True,
    )
    return out


def transcribe(client: OpenAI, audio: Path, model: str, language: str | None) -> tuple[list[Segment], str]:
    """Return (segments, detected_language)."""
    kwargs = {"model": model, "response_format": "verbose_json",
              "timestamp_granularities": ["segment"]}
    if language:
        kwargs["language"] = language
    with audio.open("rb") as f:
        resp = client.audio.transcriptions.create(file=f, **kwargs)
    data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
    segments = [
        Segment(float(s["start"]), float(s["end"]), s["text"].strip())
        for s in data.get("segments") or []
        if s.get("text", "").strip()
    ]
    if not segments and data.get("text"):
        segments = [Segment(0.0, float(data.get("duration") or 0), data["text"].strip())]
    return segments, data.get("language") or language or "unknown"


def save_segments(path: Path, segments: list[Segment], language: str) -> None:
    path.write_text(json.dumps({"language": language, "segments": [asdict(s) for s in segments]},
                               ensure_ascii=False, indent=2), encoding="utf-8")


def load_segments(path: Path) -> tuple[list[Segment], str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Segment(**s) for s in data["segments"]], data["language"]
