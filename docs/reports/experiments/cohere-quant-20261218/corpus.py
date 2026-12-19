"""Build public evaluation audio in an empty working directory. Never writes user recordings."""
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import soxr


def audio(table, index):
    samples, rate = sf.read(io.BytesIO(table["audio"][index].as_py()["bytes"]), dtype="float32")
    assert samples.ndim == 1
    return soxr.resample(samples, rate, 16000) if rate != 16000 else samples


def add(group, index, samples, text, speaker=""):
    name = f"{group}-{index:04d}"
    sf.write(f"{name}.wav", samples, 16000, subtype="PCM_16")
    cases.append(dict(name=name, group=group, index=index, ref=text, seconds=len(samples) / 16000,
                      speaker=speaker))


cases = []
rng = np.random.default_rng(20261218)
tw = pq.read_table("tw.parquet")
names = tw["sentence"].to_pylist()
digits = [167, 286, 309, 327, 350, 375, 482, 552, 732, 767, 774, 894]
for i in [*range(120), *digits]:
    x = audio(tw, i)
    add("tw" if i < 120 else "number", i, x, names[i], tw["client_id"][i].as_py())
    if i < 24:
        noise = rng.standard_normal(len(x))
        noisy = x + noise * np.sqrt(np.mean(x ** 2) / (10 * np.mean(noise ** 2)))
        add("noise", i, noisy, names[i])
mix = pq.read_table("mix.parquet")
mixed = [i for i, t in enumerate(mix["transcription"].to_pylist())
         if re.search("[a-zA-Z]{2}", t) and re.search("[一-鿿]", t) and "[" not in t]
# Evenly sample across the remaining eligible rows after the four earlier CapsWriter clips.
indices = [mixed[j] for j in np.linspace(4, len(mixed) - 1, 76, dtype=int)]
for i in [*mixed[:4], *indices]:
    add("mix", i, audio(mix, i), mix["transcription"][i].as_py(), mix["original_speaker_id"][i].as_py())
en = pq.read_table("en.parquet")
seen = set()
for i, speaker in enumerate(en["speaker_id"].to_pylist()):
    if speaker in seen:
        continue
    x = audio(en, i)
    if 3 <= len(x) / 16000 <= 9:
        seen.add(speaker)
        add("en", i, x, en["text"][i].as_py(), speaker)
        if len(seen) == 32:
            break
for i, seconds in enumerate([2, 5, 10, 20]):
    add("silence", i, np.zeros(seconds * 16000), "")
# Distinct consecutive utterances, 250 ms pauses, no repeated speech.
long_ids = list(range(16))
long = np.concatenate([np.concatenate([audio(tw, i), np.zeros(4000)]) for i in long_ids])
add("long", 0, long, "".join(names[i] for i in long_ids))
for group in dict.fromkeys(c["group"] for c in cases):
    batch = [c for c in cases if c["group"] == group]
    print(group, len(batch), len({c["speaker"] for c in batch}), round(sum(c["seconds"] for c in batch), 3))
assert len({c["name"] for c in cases}) == len(cases)
Path("cases.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf8")
