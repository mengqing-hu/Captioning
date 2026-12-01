"""Translate subtitle cues with a chat LLM, keeping a 1:1 mapping to the cues."""

from __future__ import annotations

import json
import re

from openai import OpenAI

LANG_NAMES = {
    "zh": "Simplified Chinese", "zh-tw": "Traditional Chinese", "en": "English",
    "de": "German", "fr": "French", "es": "Spanish", "ja": "Japanese",
    "ko": "Korean", "ru": "Russian", "it": "Italian", "pt": "Portuguese",
}

SYSTEM = (
    "You are a professional subtitle translator. Translate each subtitle line into {lang}. "
    "Use the surrounding lines as context so the translation reads naturally, but keep a "
    "strict one-to-one mapping: every input id must appear exactly once in the output, "
    "translated on its own. Keep proper names consistent. Keep lines concise like subtitles. "
    'Reply with JSON only: {{"translations": [{{"id": <int>, "text": "<translation>"}}, ...]}}'
)


def lang_name(code: str) -> str:
    return LANG_NAMES.get(code.lower(), code)


def _parse(content: str) -> dict[int, str]:
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        raise ValueError("no JSON object in model reply")
    items = json.loads(match.group(0))["translations"]
    return {int(i["id"]): str(i["text"]).strip() for i in items}


def _translate_batch(client: OpenAI, model: str, lang: str, lines: list[str], context: str) -> list[str]:
    payload = [{"id": i, "text": t} for i, t in enumerate(lines)]
    user = (f"Context (earlier lines, do not translate):\n{context}\n\n" if context else "")
    user += "Lines to translate:\n" + json.dumps({"lines": payload}, ensure_ascii=False)
    last_err: Exception | None = None
    for _ in range(3):
        resp = client.chat.completions.create(
            model=model, temperature=0.2,
            messages=[{"role": "system", "content": SYSTEM.format(lang=lang)},
                      {"role": "user", "content": user}],
        )
        try:
            got = _parse(resp.choices[0].message.content or "")
            if all(i in got and got[i] for i in range(len(lines))):
                return [got[i] for i in range(len(lines))]
            last_err = ValueError(f"expected {len(lines)} lines, got ids {sorted(got)}")
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last_err = e
    raise RuntimeError(f"translation failed after 3 attempts: {last_err}")


def translate(client: OpenAI, model: str, target: str, lines: list[str], batch_size: int = 40,
              context: str = "") -> list[str]:
    """`context`: preceding text (not translated) to help the first batch."""
    lang = lang_name(target)
    out: list[str] = []
    for start in range(0, len(lines), batch_size):
        context = "\n".join(lines[max(0, start - 5):start]) if start else context
        out += _translate_batch(client, model, lang, lines[start:start + batch_size], context)
        print(f"  translated {len(out)}/{len(lines)}")
    return out
