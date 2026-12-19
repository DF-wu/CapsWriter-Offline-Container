"""Summarize matched trials without publishing audio, speakers or transcripts."""
import json
from pathlib import Path
import statistics

import numpy as np
from opencc import OpenCC

from scripts.benchmark_asr import edit_distance, tokenize


def load(name):
    return json.loads(Path(name + ".json").read_text())


def latency(values):
    return [round(float(np.percentile(values, p)) * 1000, 1) for p in (50, 95)]


cases = {c["name"]: c for c in load("cases")}
cc = OpenCC("t2s")
quants = ("q8_0", "q6_k", "q4_k")


def normalized(name, text):
    case = cases[name]
    metric = {"mix": "mer", "en": "wer"}.get(case["group"], "cer")
    return tokenize(cc.convert(text), metric)


def score(name, text):
    reference = normalized(name, cases[name]["ref"])
    hypothesis = normalized(name, text)
    return [edit_distance(reference, hypothesis), len(reference)]


def summary(rows):
    errors = sum(row[0] for row in rows)
    total = sum(row[1] for row in rows)
    return dict(errors=errors, tokens=total, rate=round(100 * errors / total, 2) if total else None,
                exact=sum(row[0] == 0 for row in rows), n=len(rows))


def paired(a, b):
    # Positive delta means more errors than baseline. Resample aligned recordings, not characters.
    assert len(a) == len(b)
    assert all(x[1] == y[1] for x, y in zip(a, b))
    rng = np.random.default_rng(20261218)
    diff = np.array([x[0] - y[0] for x, y in zip(a, b)])
    counts = np.array([x[1] for x in a])
    sample = rng.integers(0, len(diff), (10000, len(diff)))
    deltas = 100 * diff[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return dict(better=int(sum(diff < 0)), equal=int(sum(diff == 0)), worse=int(sum(diff > 0)),
                delta_pp=round(float(100 * diff.sum() / counts.sum()), 2),
                ci95_pp=np.percentile(deltas, [2.5, 97.5]).round(2).tolist())


def timing(d):
    times = d["timed"]
    duration = sum(cases[t["name"]]["seconds"] for t in times)
    return dict(load_s=round(d["load"], 3), first_s=round(d["cold"]["seconds"], 3),
                short_ms=latency([t["seconds"] for t in times]),
                short_rtf=round(sum(t["seconds"] for t in times) / duration, 4),
                short_mib=d["short"]["gpu_mib"], file_mib=d["file"]["gpu_mib"],
                max_rss_mib=round(d["file"]["hwm_kib"] / 1024),
                long_s=[round(t["seconds"], 3) for t in d["long"]],
                long_rtf=round(statistics.median(t["seconds"] for t in d["long"]) /
                               cases["long-0000"]["seconds"], 4),
                long_cer=summary([score(t["name"], t["text"]) for t in d["long"][:1]])["rate"])


def combined(a, b):
    short = a["timed"] + b["timed"]
    long = a["long"] + b["long"]
    return dict(short_ms=latency([t["seconds"] for t in short]),
                short_rtf=round(sum(t["seconds"] for t in short) /
                                sum(cases[t["name"]]["seconds"] for t in short), 4),
                long_s=round(statistics.median(t["seconds"] for t in long), 3))


def paired_language(trials, forced, group):
    names = [k for k in forced if cases[k]["group"] == group]
    auto = [score(k, trials[k]["text"]) for k in names]
    zh = [score(k, forced[k]["text"]) for k in names]
    return dict(auto=summary(auto), zh=summary(zh), vs_auto=paired(zh, auto),
                empty_auto=sum(not trials[k]["text"].strip() for k in names),
                empty_zh=sum(not forced[k]["text"].strip() for k in names))


def analyze():
    models = {}
    groups = ("tw", "mix", "en", "noise", "number", "silence")
    baseline = {}
    for q in quants:
        if not Path(f"cuda-{q}.json").exists():
            continue
        d = load("cuda-" + q)
        result = dict(size=d["size"], gpu=timing(d))
        if Path(f"cpu-{q}.json").exists():
            result["cpu"] = timing(load("cpu-" + q))
        trials = {t["name"]: t for t in d["trials"]}
        assert len(trials) == len(cases) - 1
        result["matched_clean"] = summary([score(k, trials[k]["text"]) for k in trials
                                           if k.startswith("tw-") and cases[k]["index"] < 24])
        for backend in ("cpu", "cuda"):
            if Path(f"repeat-{backend}-{q}.json").exists():
                repeat = load(f"repeat-{backend}-{q}")
                result[backend + "_repeat"] = timing(repeat)
                result[backend + "_combined"] = combined(load(backend + "-" + q), repeat)
                if backend == "cuda":
                    result["telemetry"] = repeat["telemetry"]
                    forced = {t["name"]: t for t in repeat["forced"]}
                    result["forced"] = {g: paired_language(trials, forced, g) for g in ("tw", "mix")}
        for group in groups:
            keys = [k for k in cases if cases[k]["group"] == group]
            rows = [score(k, trials[k]["text"]) for k in keys]
            stats = summary(rows)
            stats["empty"] = sum(not trials[k]["text"].strip() for k in keys)
            stats["ms"] = latency([trials[k]["seconds"] for k in keys])
            stats["rtf"] = round(sum(trials[k]["seconds"] for k in keys) /
                                 sum(cases[k]["seconds"] for k in keys), 4)
            if q == "q8_0":
                baseline[group] = rows
            elif group != "silence":
                stats["vs_q8"] = paired(rows, baseline[group])
            result[group] = stats
        for replay in ("ws", "fixed", "cpu-ws"):
            if not Path(f"{replay}-{q}.json").exists():
                continue
            records = load(f"{replay}-{q}")
            segmented = [r for r in records if r["preview"]]
            direct = [r for r in records if not r["preview"]]
            assert len(segmented) == len(direct) == (4 if replay == "cpu-ws" else 24)
            assert [r["name"] for r in segmented] == [r["name"] for r in direct]
            result[replay] = dict(
                same_final=sum(normalized(a["name"], a["parts"][-1]["text"]) ==
                               normalized(b["name"], b["parts"][-1]["text"])
                               for a, b in zip(segmented, direct)),
                first_ms=latency([r["parts"][0]["latency"] for r in segmented]),
                nonempty=sum(bool(r["parts"][0]["text"].strip()) for r in segmented),
                paced_first_s=[round(r["parts"][0]["elapsed"], 3) for r in segmented if r["paced"]],
                preview_before_release=sum(
                    r["parts"][0]["elapsed"] < cases[r["name"]]["seconds"]
                    for r in segmented if r["paced"]
                ),
                release_ms=latency([r["parts"][-1]["latency"] for r in segmented]),
                direct_ms=latency([r["parts"][-1]["latency"] for r in direct]),
            )
            for group in ("tw", "mix"):
                for key, rows in (("preview", segmented), ("direct", direct)):
                    result[replay][group + "_" + key] = summary([
                        score(r["name"], r["parts"][-1]["text"]) for r in rows if r["name"].startswith(group)
                    ])
        models[q] = result
    return models


if __name__ == "__main__":
    results = analyze()
    assert len(results) == 3
    Path("summary.json").write_text(json.dumps(results, indent=2) + "\n")
