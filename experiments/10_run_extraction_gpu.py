"""Phase 0, step 2 (GPU: Kaggle/Colab T4): extract triples with logprob confidence.

Reads data/sample_passages.jsonl, runs the local model, and writes every triple
with its mean/min logprob confidence and P(True) self-evaluation.

Run on a GPU runtime after: pip install vllm
Output: data/triples_raw.jsonl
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
    triples = run_extraction(llm, passages)
    print(f"extracted {len(triples)} triples; scoring P(True) ...")
    add_ptrue(llm, triples, passages_by_id)

    out = DATA / "triples_raw.jsonl"
    # Write via a temp file and rename, so a crash part way through leaves any
    # previous good run intact instead of a truncated file that still parses.
    tmp = out.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for t in triples:
            f.write(json.dumps(t.to_dict()) + "\n")
    tmp.replace(out)
    print(f"wrote {len(triples)} scored triples -> {out}")


if __name__ == "__main__":
    main()
