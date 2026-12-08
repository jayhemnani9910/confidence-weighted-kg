"""Phase 0, step 2 (GPU: Kaggle/Colab T4): extract triples with logprob confidence.

Reads data/sample_passages.jsonl, runs the local model, and writes every triple
with its mean/min logprob confidence and P(True) self-evaluation.

Run on a GPU runtime after: pip install vllm
Output: data/triples_raw.jsonl, plus data/generations.jsonl (raw token streams)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

from src.extract import DEFAULT_MODEL, add_ptrue, load_llm, run_extraction


def main() -> None:
    passages = [json.loads(l) for l in (DATA / "sample_passages.jsonl").open()]
    passages_by_id = {p["id"]: p["text"] for p in passages}
    print(f"loaded {len(passages)} passages; loading model {DEFAULT_MODEL} ...")

    llm = load_llm()
    generations: list[dict] = []
    triples = run_extraction(llm, passages, generations)
    print(f"extracted {len(triples)} triples; scoring P(True) ...")
    add_ptrue(llm, triples, passages_by_id)

    _write_jsonl(DATA / "triples_raw.jsonl", [t.to_dict() for t in triples])
    print(f"wrote {len(triples)} scored triples -> {DATA / 'triples_raw.jsonl'}")
    _write_jsonl(DATA / "generations.jsonl", generations)
    print(f"wrote {len(generations)} raw generations -> {DATA / 'generations.jsonl'}")


def _write_jsonl(out: Path, rows: list[dict]) -> None:
    # Write via a temp file and rename, so a crash part way through leaves any
    # previous good run intact instead of a truncated file that still parses.
    tmp = out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    main()
