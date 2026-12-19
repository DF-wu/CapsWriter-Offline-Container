"""Cohere Transcribe 2 language and native word-timing conventions."""
from __future__ import annotations

from fork_server.http_api.runtime_config import ConfigError, parse_int_range
from fork_server.http_api.transcription_tasks import LANGUAGE_ALIASES, TEXT_UNIT, normalize_language_hint


_LANGUAGES = {LANGUAGE_ALIASES[code]: code for code in "ar de el en es fr it ja ko nl pl pt vi zh".split()}


def cohere_options(env) -> dict:
    mode = env.get("CAPSWRITER_COHERE_TRANSCRIPT_MODE", "").strip().lower() or "verbatim"
    if mode not in {"clean", "verbatim"}:
        raise ConfigError("CAPSWRITER_COHERE_TRANSCRIPT_MODE must be clean or verbatim")
    threads = parse_int_range(env, "CAPSWRITER_NUM_THREADS", 4, minimum=1, maximum=256)
    return {"transcript_mode": mode, "threads": threads}


def cohere_language(hint: str | None) -> str:
    name = normalize_language_hint(hint)
    if name == "auto":
        return name
    if "-" in name:
        name = normalize_language_hint(name.partition("-")[0])
    if name not in _LANGUAGES:
        raise ValueError("Cohere Transcribe 2 supports auto or " + ", ".join(_LANGUAGES.values()))
    return _LANGUAGES[name]


def word_timings(payload: dict, duration: float) -> tuple[list[str], list[float]]:
    """Preserve the transcript's whitespace when joining native word spans.

    Alignment can be absent even on a successful decode. Incomplete alignments
    must never replace the transcript with a subset of its words.
    """
    text = payload["text"]
    tokens, starts = [], []
    cursor = 0
    segments = payload.get("segments")
    if not isinstance(segments, list):
        return [], []
    for segment in segments:
        words = segment.get("words") if isinstance(segment, dict) else None
        if not isinstance(words, list):
            return [], []
        for item in words:
            if not isinstance(item, dict):
                return [], []
            word, start = item.get("word"), item.get("start")
            if (not isinstance(word, str) or not word.strip()
                    or type(start) not in (int, float) or not 0 <= start <= duration
                    or (starts and start < starts[-1])):
                return [], []
            word = word.strip()
            index = text.find(word, cursor)
            if index < 0 or text[cursor:index].strip():
                return [], []
            end = index + len(word)
            tokens.append(text[cursor:end])
            starts.append(float(start))
            cursor = end
    if text[cursor:].strip():
        return [], []
    return tokens, starts


def estimated_timings(text: str, duration: float) -> tuple[list[str], list[float]]:
    """Estimate only the unaligned chunk, in segment-local time."""
    # Keep whitespace with the following word. Split unspaced CJK text into
    # individual characters so an overlap can be joined inside a sentence.
    tokens = TEXT_UNIT.findall(text.rstrip())
    return tokens, [duration * i / len(tokens) for i in range(len(tokens))]
