"""Write SRT and styled ASS subtitle files."""

from __future__ import annotations

import math
import re

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    lines: list[tuple[str, str]]  # (style name, text), top to bottom


def _srt_time(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def _ass_time(t: float) -> str:
    cs = round(t * 100)
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def write_srt(path: Path, cues: list[Cue]) -> None:
    blocks = []
    for i, c in enumerate(cues, 1):
        text = "\n".join(t for _, t in c.lines)
        blocks.append(f"{i}\n{_srt_time(c.start)} --> {_srt_time(c.end)}\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


def _color(hex_rgb: str, opacity: float = 1.0) -> str:
    """'#RRGGBB' -> ASS '&HAABBGGRR' (ASS alpha: 00 = opaque, FF = transparent)."""
    h = hex_rgb.lstrip("#")
    alpha = round((1 - max(0.0, min(1.0, opacity))) * 255)
    return f"&H{alpha:02X}{h[4:6]}{h[2:4]}{h[0:2]}".upper()


@dataclass
class Style:
    name: str
    font: str
    size: int
    color: str = "#FFFFFF"
    bold: bool = False


@dataclass
class Box:
    """Semi-transparent background plate behind the text."""
    color: str = "#000000"
    opacity: float = 0.6
    padding_x: float = 24  # pixels left/right of the text
    padding_y: float = 10  # pixels above/below the text


# ---------------------------------------------------------------- line wrapping
# libass only wraps at spaces, so Chinese/Japanese lines would run off screen.
# Wrap by estimated display width instead. libass scales fonts so the line height equals the
# font size, which makes glyphs narrower than 1 em: measured with PingFang SC, a CJK glyph is
# ~0.71 x font size and Latin text averages ~0.34 x (bold adds ~2%). Small safety margin added.
_CJK_EM, _OTHER_EM = 0.74, 0.38

_WIDE = re.compile(r"[\u1100-\u115f\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe30-\ufe4f\uff00-\uff60\uffe0-\uffe6]")
_NO_LINE_START = set("，。！？、；：）」』】》,.!?;:)%")
_TOKEN = re.compile(r"[A-Za-z0-9'’\-.]+|\s+|.", re.S)


def _width(text: str) -> float:
    return sum(_CJK_EM if _WIDE.match(ch) else _OTHER_EM for ch in text)


def wrap(text: str, size: int, max_px: float) -> str:
    """Insert line breaks so each line fits max_px, with balanced line lengths.

    Line breaks already in the text (typed in the editor) are kept; only lines that are
    still too long get wrapped further.
    """
    if "\n" in text:
        return "\n".join(wrap(part, size, max_px) for part in text.split("\n") if part.strip())
    max_em = max_px / size
    if _width(text) <= max_em:
        return text
    tokens = _TOKEN.findall(text)
    n = math.ceil(_width(text) / max_em)
    target = _width(text) / n
    lines, cur = [], ""
    for tok in tokens:
        if tok.isspace() and not cur:
            continue
        new = cur + tok
        breakable = cur.strip() and not tok.isspace() and tok[0] not in _NO_LINE_START
        if breakable and (_width(new) > max_em or (len(lines) < n - 1 and
                          abs(_width(cur) - target) < abs(_width(new) - target))):
            lines.append(cur.rstrip())
            cur = tok
        else:
            cur = new
    if cur.strip():
        lines.append(cur.rstrip())
    return "\n".join(lines)


def write_ass(path: Path, cues: list[Cue], styles: list[Style], width: int, height: int,
              margin_v: int, margin_h: int, outline: float, box: Box | None = None) -> None:
    if box:
        # BorderStyle 4 (libass >= 0.17): one plate behind the whole event, coloured by BackColour.
        # Unlike style 3, multi-line text gets a single plate, not overlapping per-line boxes.
        # The plate is padded by the border size (set per event with \xbord/\ybord); the glyph
        # outline itself is made fully transparent so it does not darken the plate around the text.
        plate = _color(box.color, box.opacity)
        fmt = lambda s: (f"{_color(s.color)},&H000000FF,&HFF000000,{plate},"
                         f"{-1 if s.bold else 0},0,0,0,100,100,0,0,4,{box.padding_y},0")
        tags = f"\\xbord{box.padding_x:g}\\ybord{box.padding_y:g}"
    else:
        fmt = lambda s: (f"{_color(s.color)},&H000000FF,&H00000000,&H80000000,"
                         f"{-1 if s.bold else 0},0,0,0,100,100,0,0,1,{outline},1")
        tags = ""
    style_lines = [f"Style: {s.name},{s.font},{s.size},{fmt(s)},2,{margin_h},{margin_h},{margin_v},1"
                   for s in styles]
    sizes = {s.name: s.size * (1.03 if s.bold else 1) for s in styles}  # bold glyphs are a bit wider
    # Text stays inside the margins; the plate may extend into them, but never past the frame edge.
    max_px = width - 2 * max(margin_h, (box.padding_x if box else outline) + width * 0.02)
    events = []
    for c in cues:
        # One event per cue; switch style per line with {\r<Style>} so lines stack together.
        parts = [f"{{\\r{name}{tags}}}" + wrap(text.replace("{", "(").replace("}", ")"), sizes[name], max_px)
                 .replace("\n", "\\N") for name, text in c.lines]
        first_style = c.lines[0][0]
        events.append(f"Dialogue: 0,{_ass_time(c.start)},{_ass_time(c.end)},{first_style},,0,0,0,,"
                      + "\\N".join(parts))
    path.write_text(
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        + "\n".join(style_lines) + "\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events) + "\n",
        encoding="utf-8",
    )
