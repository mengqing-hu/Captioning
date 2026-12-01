"""Command line entry point: python -m src VIDEO [options]."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .segment import split_segments
from .subtitles import Box, Cue, Style, write_ass, write_srt
from .transcribe import extract_audio, load_segments, save_segments, transcribe
from .translate import translate

MODES = ("original", "bilingual", "translation")
CJK_LANGS = {"zh", "chinese", "ja", "japanese", "ko", "korean"}
ISO639_2 = {"zh": "chi", "zh-tw": "chi", "en": "eng", "english": "eng", "de": "ger", "german": "ger",
            "fr": "fre", "es": "spa", "ja": "jpn", "ko": "kor", "ru": "rus", "it": "ita", "pt": "por"}


# Style options that the editor can change and that are saved in output/<video>/style.json.
STYLE_KEYS = ("font", "font_size", "secondary_scale", "color", "translation_color", "bold", "translation_bold",
              "translation_first", "margin_v", "margin_h", "douyin", "outline",
              "box", "box_color", "box_opacity", "box_padding", "box_padding_x")


def output_dir(args) -> Path:
    return (args.out_dir or Path("output") / args.video.resolve().stem).resolve()


def style_path(out_dir: Path) -> Path:
    return out_dir / "style.json"


def save_style(out_dir: Path, args) -> None:
    style_path(out_dir).write_text(json.dumps({k: getattr(args, k) for k in STYLE_KEYS}, ensure_ascii=False, indent=2),
                                   encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = build_parser()
    args = p.parse_args(argv)
    # Saved style (from the editor) replaces the built-in defaults; flags given on the command line still win.
    saved = style_path(output_dir(args))
    if saved.exists():
        data = json.loads(saved.read_text(encoding="utf-8"))
        p.set_defaults(**{k: v for k, v in data.items() if k in STYLE_KEYS})
        args = p.parse_args(argv)
        print(f"Using saved style from {saved}")
    return args


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src", description="Transcribe, translate and burn subtitles into a video.")
    p.add_argument("video", type=Path)
    p.add_argument("--mode", choices=MODES, default="bilingual",
                   help="original: source language only; bilingual: source + translation; "
                        "translation: translation only (default: bilingual)")
    p.add_argument("--target-lang", default="zh", help="translation language code, e.g. zh, en, de (default: zh)")
    p.add_argument("--source-lang", default=None, help="spoken language hint for Whisper, e.g. en (default: auto-detect)")
    p.add_argument("--out-dir", type=Path, default=None, help="output folder (default: output/<video name>)")
    p.add_argument("--edit", action="store_true", help="open the browser subtitle editor instead of rendering directly")
    p.add_argument("--port", type=int, default=8765, help="editor port (default: 8765)")

    m = p.add_argument_group("models")
    m.add_argument("--stt-model", default="openai/whisper-large-v3-turbo")
    m.add_argument("--translate-model", default="openai/gpt-oss-120b",
                   help="e.g. openai/gpt-oss-120b or deepseek-ai/DeepSeek-V4.1-Flash")
    m.add_argument("--batch-size", type=int, default=40, help="cues per translation request")

    s = p.add_argument_group("segmentation")
    s.add_argument("--max-chars", type=int, default=None,
                   help="max characters per cue (default: 42, or 18 for Chinese/Japanese/Korean speech)")
    s.add_argument("--max-duration", type=float, default=6.0, help="split segments longer than this many seconds")

    st = p.add_argument_group("style")
    st.add_argument("--font", default="PingFang SC", help="font family (must contain CJK glyphs for Chinese)")
    st.add_argument("--font-size", type=int, default=None, help="main font size in video pixels (default: 5.5%% of the shorter side)")
    st.add_argument("--secondary-scale", type=float, default=0.75,
                    help="bilingual: size of the original-language line relative to the translation line")
    st.add_argument("--color", default="#FFFFFF", help="text colour of the original-language line")
    st.add_argument("--translation-color", default="#FFE34D", help="text colour of the translated line")
    st.add_argument("--translation-first", action=argparse.BooleanOptionalAction, default=False, help="bilingual: put the translation above the original")
    st.add_argument("--margin-v", type=int, default=None,
                    help="distance from bottom edge in pixels (default: 6%% of height, 25%% with --douyin)")
    st.add_argument("--margin-h", type=int, default=None,
                    help="left/right margin in pixels (default: 5%% of width, 15%% with --douyin)")
    st.add_argument("--douyin", action=argparse.BooleanOptionalAction, default=False,
                    help="Douyin/TikTok safe area: keep subtitles above the caption bar and clear of the side buttons")
    st.add_argument("--bold", action=argparse.BooleanOptionalAction, default=False, help="bold original-language text")
    st.add_argument("--translation-bold", action=argparse.BooleanOptionalAction, default=False, help="bold translated text")
    st.add_argument("--outline", type=float, default=2.0, help="outline thickness")
    st.add_argument("--box", action=argparse.BooleanOptionalAction, default=False, help="put the text on a semi-transparent plate instead of an outline")
    st.add_argument("--box-color", default="#000000", help="plate colour (default: black)")
    st.add_argument("--box-opacity", type=float, default=0.6, help="plate opacity 0-1 (default: 0.6)")
    st.add_argument("--box-padding", type=float, default=None,
                    help="space above/below the text inside the plate in pixels (default: 40%% of font size)")
    st.add_argument("--box-padding-x", type=float, default=None,
                    help="space left/right of the text inside the plate in pixels (default: 100%% of font size)")

    o = p.add_argument_group("output")
    o.add_argument("--soft", action="store_true", help="add a selectable subtitle track instead of burning in (no re-encode)")
    o.add_argument("--subs-only", action="store_true", help="only write .srt/.ass files, do not render video")
    o.add_argument("--crf", type=int, default=20, help="x264 quality when burning in (lower = better, default 20)")
    o.add_argument("--preset", default="medium", help="x264 preset when burning in")
    o.add_argument("--retranscribe", action="store_true", help="call Whisper again (discards edited cues)")
    o.add_argument("--retranslate", action="store_true", help="translate all cues again (keeps edited source text)")
    o.add_argument("--reset", action="store_true", help="discard edited cues and rebuild them from the transcript")
    return p


def client_from_env() -> OpenAI:
    load_dotenv()
    url, key = os.getenv("SCADS_API_URL"), os.getenv("SCADS_API_KEY")
    if not url or not key:
        sys.exit("SCADS_API_URL and SCADS_API_KEY must be set (see .env.example)")
    return OpenAI(base_url=url, api_key=key, timeout=600)


def video_size(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(video)], check=True, capture_output=True, text=True).stdout
    st = json.loads(out)["streams"][0]
    return int(st["width"]), int(st["height"])


# ---------------------------------------------------------------- cues file
# The editable source of truth: output/<video>/cues.<target>.json
# {"language": "en", "target_lang": "zh", "cues": [{"start", "end", "text", "translation"}]}

def cues_path(out_dir: Path, target: str) -> Path:
    return out_dir / f"cues.{target}.json"


def save_cues(path: Path, cues: list[dict], language: str, target: str) -> None:
    path.write_text(json.dumps({"language": language, "target_lang": target, "cues": cues},
                               ensure_ascii=False, indent=2), encoding="utf-8")


def fill_translations(args, client: OpenAI, cues: list[dict]) -> bool:
    """Translate cues that have no translation yet. Returns True if anything changed."""
    missing = [i for i, c in enumerate(cues) if not c.get("translation")]
    if not missing:
        return False
    if len(missing) == len(cues):
        texts = [c["text"] for c in cues]
        print(f"Translating {len(texts)} cues to {args.target_lang} with {args.translate_model} ...")
        for c, t in zip(cues, translate(client, args.translate_model, args.target_lang, texts, args.batch_size)):
            c["translation"] = t
    else:
        print(f"Translating {len(missing)} new/cleared cues ...")
        texts = [cues[i]["text"] for i in missing]
        for i, t in zip(missing, translate(client, args.translate_model, args.target_lang, texts, args.batch_size)):
            cues[i]["translation"] = t
    return True


def prepare_cues(args, client: OpenAI, video: Path, out_dir: Path) -> tuple[list[dict], str]:
    path = cues_path(out_dir, args.target_lang)
    if path.exists() and not (args.reset or args.retranscribe):
        data = json.loads(path.read_text(encoding="utf-8"))
        cues, language = data["cues"], data["language"]
        print(f"Using cues from {path.name} ({len(cues)} cues; edit it or pass --reset to rebuild)")
    else:
        transcript = out_dir / "transcript.json"
        if transcript.exists() and not args.retranscribe:
            segments, language = load_segments(transcript)
            print(f"Using cached transcript ({language}, {len(segments)} segments)")
        else:
            print(f"Transcribing with {args.stt_model} ...")
            audio = extract_audio(video, out_dir / "audio.mp3")
            segments, language = transcribe(client, audio, args.stt_model, args.source_lang)
            save_segments(transcript, segments, language)
            print(f"  detected language: {language}, {len(segments)} segments")
        max_chars = args.max_chars or (18 if language.lower() in CJK_LANGS else 42)
        cues = [{"start": s.start, "end": s.end, "text": s.text, "translation": ""}
                for s in split_segments(segments, max_chars, args.max_duration)]

    if args.retranslate:
        for c in cues:
            c["translation"] = ""
    # The editor always shows the translation column, so translate there too.
    if args.mode != "original" or args.edit:
        fill_translations(args, client, cues)
    save_cues(path, cues, language, args.target_lang)
    return cues, language


# ---------------------------------------------------------------- rendering

def layout(args, width: int, height: int) -> dict:
    """Pixel sizes for the subtitle layout (shared by the renderer and the editor preview)."""
    base = args.font_size or round(min(width, height) * 0.055)
    pick = lambda value, default: value if value is not None else default
    return {
        "width": width, "height": height, "base": base,
        "origSize": round(base * args.secondary_scale) if args.mode == "bilingual" else base,
        "marginV": pick(args.margin_v, round(height * (0.25 if args.douyin else 0.06))),
        "marginH": pick(args.margin_h, round(width * (0.15 if args.douyin else 0.05))),
        "boxPaddingX": pick(args.box_padding_x, round(base * 1.0)),
        "boxPaddingY": pick(args.box_padding, round(base * 0.4)),
    }


def render(args, video: Path, out_dir: Path, cues: list[dict], language: str) -> Path | None:
    """Write .srt/.ass for args.mode and (unless --subs-only) the output video. Returns the video path."""
    mode = args.mode
    if mode != "original" and any(not c.get("translation") for c in cues):
        raise ValueError("some cues have no translation; translate them first")
    if mode == "original":
        line_sets = [[("Orig", c["text"])] for c in cues]
    elif mode == "translation":
        line_sets = [[("Trans", c["translation"])] for c in cues]
    else:
        line_sets = [([("Trans", c["translation"]), ("Orig", c["text"])] if args.translation_first
                      else [("Orig", c["text"]), ("Trans", c["translation"])]) for c in cues]
    sub_cues = [Cue(c["start"], c["end"], lines) for c, lines in zip(cues, line_sets)]

    width, height = video_size(video)
    lay = layout(args, width, height)
    styles = [Style("Orig", args.font, lay["origSize"], args.color, args.bold),
              Style("Trans", args.font, lay["base"], args.translation_color, args.translation_bold)]

    name = f"{video.stem}.{mode}" + ("" if mode == "original" else f".{args.target_lang}")
    srt, ass = out_dir / f"{name}.srt", out_dir / f"{name}.ass"
    write_srt(srt, sub_cues)
    box = Box(args.box_color, args.box_opacity, lay["boxPaddingX"], lay["boxPaddingY"]) if args.box else None
    write_ass(ass, sub_cues, styles, width, height, lay["marginV"], lay["marginH"], args.outline, box)
    print(f"Wrote {srt}\nWrote {ass}")
    if args.subs_only:
        return None

    # Run inside out_dir so the filter argument is a plain relative name (no escaping needed).
    out_video = out_dir / f"{name}{'.soft' if args.soft else ''}.mp4"
    if args.soft:
        lang = language if mode == "original" else args.target_lang
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(video), "-i", srt.name,
               "-map", "0:v", "-map", "0:a?", "-map", "1:0", "-c:v", "copy", "-c:a", "copy",
               "-c:s", "mov_text", "-metadata:s:s:0", f"language={ISO639_2.get(lang.lower(), lang)}",
               out_video.name]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(video), "-vf", f"ass={ass.name}",
               "-c:v", "libx264", "-crf", str(args.crf), "-preset", args.preset,
               "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", out_video.name]
    print("Rendering:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=out_dir)
    print(f"Done: {out_video}")
    return out_video


def with_overrides(args, **kw) -> argparse.Namespace:
    new = copy.copy(args)
    for k, v in kw.items():
        setattr(new, k, v)
    return new


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    video = args.video.resolve()
    if not video.exists():
        sys.exit(f"video not found: {video}")
    out_dir = output_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client_from_env()

    cues, language = prepare_cues(args, client, video, out_dir)
    if args.edit:
        from .editor import serve
        serve(args, client, video, out_dir, language)
    else:
        render(args, video, out_dir, cues, language)


if __name__ == "__main__":
    main()
