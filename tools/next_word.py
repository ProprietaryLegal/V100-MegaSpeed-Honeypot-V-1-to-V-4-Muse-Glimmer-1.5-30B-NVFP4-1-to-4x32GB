#!/usr/bin/env python3
"""next_word.py ask URL OUT.json [TEXTS]   the likeliest next words after so many public texts (120) of 60 to 10,000 tokens, with their scores, and the 64 that follow at temperature 0
next_word.py table OLD.json NEW.json       how often two servers name the same next word and write the same 64, and how far their scores lie apart

The texts are cut from the sources of Python's standard library at fixed places: two servers get the same ones on the same machine."""
from __future__ import annotations

import json
import random
import statistics
import sys
import sysconfig
import urllib.request
from pathlib import Path


def complete(url: str, body: dict) -> dict:
    request = urllib.request.Request(url.rstrip("/") + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as r:
        return json.load(r)


def ask(url: str, out: str, texts: int) -> None:
    folder = Path(sysconfig.get_path("stdlib"))
    files = sorted(p for p in folder.rglob("*.py") if "site-packages" not in p.parts and "test" not in p.parts)
    everything = "\n".join(p.read_text(errors="replace") for p in files)
    dice, rows = random.Random(1), []
    for _ in range(texts):
        length = int(60 * (10000 / 60) ** dice.random()) * 3
        start = dice.randrange(len(everything) - length)
        body = {"model": "muse-glimmer", "prompt": everything[start:start + length], "temperature": 0}
        d = complete(url, body | {"max_tokens": 1, "logprobs": 5})
        written = complete(url, body | {"max_tokens": 64, "ignore_eos": True})
        rows.append({"tokens": d["usage"]["prompt_tokens"], "best": d["choices"][0]["logprobs"]["top_logprobs"][0], "written": written["choices"][0]["text"]})
    Path(out).write_text(json.dumps(rows))
    print(f"{len(rows)} texts of {min(r['tokens'] for r in rows):,} to {max(r['tokens'] for r in rows):,} tokens")


def table(old: str, new: str) -> None:
    a, b = (json.loads(Path(p).read_text()) for p in (old, new))
    if len(a) != len(b) or not a or any(x["tokens"] != y["tokens"] for x, y in zip(a, b)):
        raise SystemExit("not the same texts")
    first = lambda row: max(row["best"], key=row["best"].get)
    other = [sorted(x["best"].values())[-1] - sorted(x["best"].values())[-2] for x, y in zip(a, b) if first(x) != first(y)]
    apart = sorted(abs(x["best"][w] - y["best"][w]) for x, y in zip(a, b) for w in sorted(x["best"], key=x["best"].get)[-2:] if w in y["best"])
    print(f"the same next word {len(a) - len(other)} of {len(a)}; in the others the first server's own two best lay at most {max(other, default=0):.3f} apart; "
          f"scores of the two best words differ by {statistics.median(apart):.4f} in the middle, {apart[int(0.95 * (len(apart) - 1))]:.4f} at the 95th percentile")
    print(f"the same 64 words after it {sum(x['written'] == y['written'] for x, y in zip(a, b))} of {len(a)}")


if len(sys.argv) >= 4 and sys.argv[1] == "ask":
    ask(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 120)
elif len(sys.argv) == 4 and sys.argv[1] == "table":
    table(sys.argv[2], sys.argv[3])
else:
    sys.exit(__doc__)
