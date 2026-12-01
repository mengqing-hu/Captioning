"""Split long Whisper segments into readable subtitle cues.

The ScaDS Whisper endpoint only returns segment-level timestamps (a segment can be
~30 s long), so long segments are split at punctuation and the segment's time span
is distributed over the pieces proportionally to their length.
"""

from __future__ import annotations

import re

from .transcribe import Segment

_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
# Sentence end, then clause boundaries, as split points (keep the punctuation).
_SENTENCE = re.compile(r"(?<=[.!?。！？])\s*")
_CLAUSE = re.compile(r"(?<=[,;:，；：、])\s*")


def _is_cjk(text: str) -> bool:
    return len(_CJK.findall(text)) > len(text) / 3


def _split_words(text: str, max_chars: int) -> list[str]:
    """Split into roughly equal parts on spaces (or characters for CJK), avoiding orphan words."""
    n = -(-len(text) // max_chars)  # ceil
    target = len(text) / n
    if _is_cjk(text):
        size = -(-len(text) // n)
        return [text[i:i + size] for i in range(0, len(text), size)]
    out, cur = [], ""
    for w in text.split():
        new = f"{cur} {w}".strip()
        # Break before w if it overflows, or if stopping now lands closer to the target length.
        if cur and (len(new) > max_chars
                    or (len(out) < n - 1 and abs(len(cur) - target) < abs(len(new) - target))):
            out.append(cur)
            cur = w
        else:
            cur = new
    if cur:
        out.append(cur)
    return out


def _split_text(text: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    for sent in filter(None, (s.strip() for s in _SENTENCE.split(text))):
        if len(sent) <= max_chars:
            pieces.append(sent)
            continue
        # Pack clauses into chunks up to max_chars; wrap any clause still too long.
        cur = ""
        for clause in filter(None, (c.strip() for c in _CLAUSE.split(sent))):
            sep = "" if _is_cjk(clause) else " "
            if cur and len(cur) + len(sep) + len(clause) <= max_chars:
                cur = f"{cur}{sep}{clause}"
                continue
            if cur:
                pieces.append(cur)
            if len(clause) <= max_chars:
                cur = clause
            else:
                *full, cur = _split_words(clause, max_chars)
                pieces.extend(full)
        if cur:
            pieces.append(cur)
    return pieces


def split_segments(segments: list[Segment], max_chars: int = 42, max_duration: float = 6.0) -> list[Segment]:
    cues: list[Segment] = []
    for seg in segments:
        dur = seg.end - seg.start
        if len(seg.text) <= max_chars and dur <= max_duration:
            cues.append(seg)
            continue
        pieces = _split_text(seg.text, max_chars) or [seg.text]
        weights = [max(len(p), 1) for p in pieces]
        total, t = sum(weights), seg.start
        for p, w in zip(pieces, weights):
            end = t + dur * w / total
            cues.append(Segment(round(t, 3), round(end, 3), p))
            t = end
    return cues
