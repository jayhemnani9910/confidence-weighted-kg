"""Phase 0, step 1 (CPU): assemble a small passage sample to extract triples from.

Pulls a handful of passages from HotpotQA's distractor validation split. Falls
back to a tiny bundled sample if `datasets` or the network is unavailable, so the
pipeline is always runnable for a smoke test.

Output: data/sample_passages.jsonl  ({"id": ..., "text": ...} per line)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
N_PASSAGES = 40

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


def from_squad(n: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split="validation", streaming=True)
    passages: dict[str, str] = {}
    seen: set[str] = set()
    for ex in ds:
        ctx = ex["context"].strip()
        if not ctx or ctx in seen:
            continue
        seen.add(ctx)
        passages[ex["id"]] = ctx
        if len(passages) >= n:
            break
    return [{"id": k, "text": v} for k, v in passages.items()]


def main() -> None:
    DATA.mkdir(exist_ok=True)
    try:
        passages = from_squad(N_PASSAGES)
        source = "rajpurkar/squad/validation"
    except Exception as e:  # noqa: BLE001 - any failure falls back to bundled text
        print(f"[warn] could not load HotpotQA ({e}); using bundled fallback sample",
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
