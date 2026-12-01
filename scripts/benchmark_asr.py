"""Compare transcription quality and request latency on a local JSONL corpus."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import unicodedata
import wave

from client.cli.capswriter_cli import (
    ApiConfig,
    ApiError,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    normalize_base_url,
    positive_float,
    transcribe_file,
)


METRICS = ("cer", "wer", "mer")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


@dataclass(frozen=True)
class Case:
    name: str
    audio: Path
    metric: str | None
    reference: tuple[str, ...]
    language: str = ""
    duration: float | None = None

    @property
    def case_type(self) -> str:
        return "speech" if self.metric is not None else "silence"


@dataclass(frozen=True)
class Endpoint:
    name: str
    config: ApiConfig
    model: str


@dataclass(frozen=True)
class Trial:
    seconds: float
    errors: int | None = None
    failure: str | None = None
    classification: str | None = None


def tokenize(text: str, metric: str) -> tuple[str, ...]:
    """Normalize punctuation and case, preserving script and spoken numbers."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    if metric == "cer":
        return tuple(
            char for char in normalized
            if char.isalnum() or unicodedata.category(char).startswith("M")
        )

    tokens = []
    word = []
    for index, char in enumerate(normalized):
        if metric == "mer" and unicodedata.name(char, "").startswith("CJK UNIFIED IDEOGRAPH-"):
            if word:
                tokens.append("".join(word))
                word.clear()
            tokens.append(char)
        elif char.isalnum() or (word and unicodedata.category(char).startswith("M")):
            word.append(char)
        elif char == "'" and word and normalized[index + 1:index + 2].isalpha():
            word.append(char)
        elif word:
            tokens.append("".join(word))
            word.clear()
    if word:
        tokens.append("".join(word))
    return tuple(tokens)


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, start=1):
        current = [index]
        for column, actual in enumerate(hypothesis, start=1):
            deletion = previous[column] + 1
            insertion = current[-1] + 1
            substitution = previous[column - 1] + (expected != actual)
            current.append(min(deletion, insertion, substitution))
        previous = current
    return previous[-1]


def wav_duration(path: Path) -> float | None:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as audio:
            length = audio.getnframes() / audio.getframerate()
            return length if length > 0 else None
    except (EOFError, OSError, wave.Error):
        return None


def parse_case(payload: object, root: Path) -> Case:
    if not isinstance(payload, dict):
        raise ValueError("each line must be a JSON object")
    name = payload.get("id")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError("id must contain 1–64 ASCII letters, digits, periods, underscores or hyphens")
    audio = payload.get("audio")
    if not isinstance(audio, str) or not audio.strip():
        raise ValueError("audio must be a local file path")
    path = root / audio
    if not path.is_file():
        raise ValueError("audio file does not exist")
    case_type = payload.get("case_type", "speech")
    if case_type not in ("speech", "silence"):
        raise ValueError("case_type must be speech or silence")
    metric = payload.get("metric")
    reference_text = payload.get("reference", "" if case_type == "silence" else None)
    if not isinstance(reference_text, str):
        raise ValueError("reference must be a string")
    if case_type == "silence":
        if metric is not None:
            raise ValueError("omit metric for a silence case")
        if reference_text.strip():
            raise ValueError("silence requires an empty or omitted reference")
        reference = ()
    else:
        if metric not in METRICS:
            raise ValueError("metric must be cer, wer or mer")
        reference = tokenize(reference_text, metric)
        if not reference:
            raise ValueError("reference must contain at least one scored token")
    language = payload.get("language", "")
    if not isinstance(language, str):
        raise ValueError("language must be a string")
    duration = payload.get("duration_seconds")
    if duration is not None:
        if type(duration) not in (int, float) or not 0 < duration <= sys.float_info.max:
            raise ValueError("duration_seconds must be a positive finite number")
        duration = float(duration)
    else:
        duration = wav_duration(path)
    return Case(name, path, metric, reference, language, duration)


def load_manifest(path: Path) -> list[Case]:
    cases = []
    seen = set()
    with path.open(encoding="utf-8-sig") as manifest:
        for number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            try:
                case = parse_case(json.loads(line), path.parent)
                if case.name in seen:
                    raise ValueError("duplicate case id")
            except OSError:
                raise ValueError(f"manifest line {number}: unable to inspect audio file") from None
            except ValueError as error:
                reason = "invalid JSON" if isinstance(error, json.JSONDecodeError) else str(error)
                raise ValueError(f"manifest line {number}: {reason}") from None
            cases.append(case)
            seen.add(case.name)
    if not cases:
        raise ValueError("manifest has no cases")
    return cases


def transcribe_trial(endpoint: Endpoint, case: Case) -> Trial:
    start = perf_counter()
    try:
        result = transcribe_file(
            endpoint.config,
            case.audio,
            response_format="verbose_json",
            model=endpoint.model,
            language=case.language,
        )
        payload = result.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return Trial(perf_counter() - start, failure="invalid_response")
    except ApiError as error:
        return Trial(perf_counter() - start, failure=f"http_{error.status}")
    except TimeoutError:
        return Trial(perf_counter() - start, failure="timeout")
    except (OSError, HTTPException, OverflowError):
        return Trial(perf_counter() - start, failure="request_failed")
    except ValueError:
        return Trial(perf_counter() - start, failure="invalid_response")
    seconds = perf_counter() - start
    text = payload["text"].strip()
    if case.metric is None:
        return Trial(seconds, classification="false_activation" if text else "correct_silence")
    hypothesis = tokenize(text, case.metric)
    return Trial(seconds, errors=edit_distance(case.reference, hypothesis),
                 classification="speech_text" if text else "blank_speech")


def distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "samples": len(ordered),
        "p50": round(ordered[math.ceil(len(ordered) * 0.50) - 1], 6),
        "p95": round(ordered[math.ceil(len(ordered) * 0.95) - 1], 6),
    }


def classified_rate(trials: list[dict], case_type: str, classification: str) -> dict:
    cases = [trial for trial in trials if trial["case_type"] == case_type]
    count = sum(trial["classification"] == classification for trial in cases)
    return {"count": count, "matched_trials": len(cases), "rate": count / len(cases) if cases else None}


def evaluate(endpoints: list[Endpoint], cases: list[Case], *, repeat: int, warmup: int) -> dict:
    """Run serial, alternating requests with quality scored on shared successes."""
    summaries = []
    for endpoint in endpoints:
        failures = []
        for index in range(warmup):
            trial = transcribe_trial(endpoint, cases[index % len(cases)])
            if trial.failure:
                failures.append(trial.failure)
        summaries.append({
            "endpoint": endpoint.name,
            "warmup_failures": failures,
            "trials": [],
        })

    matched = 0
    for round_index in range(repeat):
        for case_index, case in enumerate(cases):
            start = (round_index * len(cases) + case_index) % len(endpoints)
            observed = {}
            for index in range(start, start + len(endpoints)):
                endpoint_index = index % len(endpoints)
                observed[endpoint_index] = transcribe_trial(endpoints[endpoint_index], case)

            comparable = all(trial.failure is None for trial in observed.values())
            matched += comparable
            for index, summary in enumerate(summaries):
                trial = observed[index]
                rtf = None
                if case.duration and trial.failure is None:
                    ratio = trial.seconds / case.duration
                    if math.isfinite(ratio):
                        rtf = ratio
                summary["trials"].append({
                    "id": case.name,
                    "round": round_index + 1,
                    "metric": case.metric,
                    "case_type": case.case_type,
                    "classification": trial.classification,
                    "reference_tokens": len(case.reference),
                    "errors": trial.errors,
                    "comparable": comparable,
                    "latency_seconds": trial.seconds,
                    "rtf": rtf,
                    "failure": trial.failure,
                })

    for summary in summaries:
        trials = summary["trials"]
        delivered = [trial for trial in trials if trial["failure"] is None]
        summary["failed"] = len(trials) - len(delivered)
        summary["latency_seconds"] = distribution([trial["latency_seconds"] for trial in delivered])
        summary["rtf"] = distribution([trial["rtf"] for trial in delivered if trial["rtf"] is not None])
        comparable_trials = [trial for trial in delivered if trial["comparable"]]
        summary["blank_speech"] = classified_rate(comparable_trials, "speech", "blank_speech")
        summary["silence_false_activations"] = classified_rate(comparable_trials, "silence", "false_activation")
        quality = {}
        for metric in METRICS:
            scored = [trial for trial in comparable_trials if trial["metric"] == metric]
            if scored:
                errors = sum(trial["errors"] for trial in scored)
                tokens = sum(trial["reference_tokens"] for trial in scored)
                quality[metric] = {"errors": errors, "reference_tokens": tokens, "rate": errors / tokens}
        summary["quality"] = quality

    return {
        "schema_version": 2,
        "cases": len(cases),
        "repeat": repeat,
        "warmup_per_endpoint": warmup,
        "matched_trials": matched,
        "endpoints": summaries,
    }


def assignments(values: list[str], label: str) -> dict[str, str]:
    result = {}
    for assignment in values:
        name, sep, value = assignment.partition("=")
        if not sep or not NAME.fullmatch(name) or not value.strip():
            raise ValueError(f"{label} requires NAME=VALUE")
        if name in result:
            raise ValueError(f"duplicate name in {label}")
        result[name] = value
    return result


def read_endpoints(args: argparse.Namespace) -> list[Endpoint]:
    urls = assignments(args.endpoint, "--endpoint")
    keys = assignments(args.key_env, "--key-env")
    models = assignments(args.model, "--model")
    if set(keys).union(models).difference(urls):
        raise ValueError("--key-env and --model names must match an --endpoint")
    endpoints = []
    for name, url in urls.items():
        try:
            base_url = normalize_base_url(url)
        except ValueError:
            raise ValueError(f"invalid API URL for endpoint {name}") from None
        api_key = os.environ.get(keys[name], "") if name in keys else ""
        if name in keys and not api_key.strip():
            raise ValueError(f"API key environment variable is empty or unset for endpoint {name}")
        config = ApiConfig(base_url, api_key=api_key.strip(), timeout=args.timeout)
        endpoints.append(Endpoint(name, config, models.get(name, DEFAULT_MODEL)))
    return endpoints


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="UTF-8 JSONL manifest")
    parser.add_argument(
        "--endpoint", required=True, action="append", metavar="NAME=URL",
        help="API root with optional /v1 (repeat for each server)",
    )
    parser.add_argument(
        "--key-env", action="append", default=[], metavar="NAME=VARIABLE",
        help="read this endpoint's Bearer credential from an environment variable",
    )
    parser.add_argument("--model", action="append", default=[], metavar="NAME=ID", help="override the endpoint's wire model ID")
    parser.add_argument("--repeat", type=int, default=1, help="measured rounds through the corpus")
    parser.add_argument("--warmup", type=int, default=0, help="unmeasured requests per endpoint before scoring")
    parser.add_argument("--timeout", type=positive_float, default=DEFAULT_TIMEOUT_SECONDS, help="request deadline in seconds")
    args = parser.parse_args(argv)
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    try:
        endpoints = read_endpoints(args)
        cases = load_manifest(args.manifest)
    except UnicodeError:
        parser.error("manifest must use UTF-8")
    except OSError:
        parser.error("unable to read manifest")
    except ValueError as error:
        parser.error(str(error))
    report = evaluate(endpoints, cases, repeat=args.repeat, warmup=args.warmup)
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(any(endpoint["failed"] or endpoint["warmup_failures"] for endpoint in report["endpoints"]))


if __name__ == "__main__":
    raise SystemExit(main())
