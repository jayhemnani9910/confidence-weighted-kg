"""Phase 0, step 1 (CPU): assemble a small passage sample to extract triples from.

Pulls a handful of passages from SQuAD's validation split, at most PER_TITLE
per Wikipedia article so the sample spans many topics. Falls
back to a tiny bundled sample if `datasets` or the network is unavailable, so the
pipeline is always runnable for a smoke test.

Output: data/sample_passages.jsonl  ({"id": ..., "text": ..., "title": ...} per line)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# About 100 passages give ~450 triples, and at ~89% correct that is ~50 incorrect
# rows, the least for a usable AUROC interval. 40 passages gave only 20.
N_PASSAGES = 100
# SQuAD groups contexts by article, so the first 40 are all one article (the
# first labeled sheet was all Super Bowl 50). Cap passages per article.
PER_TITLE = 3  # SQuAD dev has 48 articles, so 3 per article allows up to 144

FALLBACK = [
    {"id": "fallback::obama",
     "text": "Barack Obama was born in Honolulu, Hawaii, in 1961. He served as "
             "the 44th President of the United States and is married to Michelle Obama."},
    {"id": "fallback::curie",
     "text": "Marie Curie was a physicist and chemist born in Warsaw. She won the "
             "Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911."},
    {"id": "fallback::everest",
     "text": "Mount Everest is the highest mountain above sea level, located in the "
             "Himalayas on the border between Nepal and the Tibet region of China."},
]


def from_squad(n: int, per_title: int = PER_TITLE) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split="validation", streaming=True)
    passages: dict[str, tuple[str, str]] = {}
    seen: set[str] = set()
    taken: dict[str, int] = {}
    for ex in ds:
        ctx = ex["context"].strip()
        title = ex.get("title", "")
        if not ctx or ctx in seen or taken.get(title, 0) >= per_title:
            continue
        seen.add(ctx)
        taken[title] = taken.get(title, 0) + 1
        passages[ex["id"]] = (ctx, title)
        if len(passages) >= n:
            break
    return [{"id": k, "text": text, "title": title} for k, (text, title) in passages.items()]


def main() -> None:
    DATA.mkdir(exist_ok=True)
    try:
        passages = from_squad(N_PASSAGES)
        source = "rajpurkar/squad/validation"
    except Exception as e:  # noqa: BLE001 - any failure falls back to bundled text
        print(f"[warn] could not load SQuAD ({e}); using bundled fallback sample",
              file=sys.stderr)
        passages = FALLBACK
        source = "bundled fallback"

    out = DATA / "sample_passages.jsonl"
    with out.open("w") as f:
        for p in passages:
            f.write(json.dumps(p) + "\n")
    print(f"wrote {len(passages)} passages from {source} -> {out}")


if __name__ == "__main__":
    main()
