"""Phase 0, step 3 (CPU): turn scored triples into a CSV for human labeling.

Reads data/triples_raw.jsonl and data/sample_passages.jsonl, writes a CSV with
the triple, its confidence signals, the source passage text for reference, and an
empty `label` column. You fill `label` with 1 (triple is correct per the passage)
or 0 (incorrect). Label until there are at least ~50 incorrect rows (about 450
rows at the ~89% correct rate seen so far); fewer gives a uselessly wide AUROC
interval.

Output: data/to_label.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main() -> None:
    triples = [json.loads(l) for l in (DATA / "triples_raw.jsonl").open()]
    passages = {p["id"]: p for p in map(json.loads, (DATA / "sample_passages.jsonl").open())}

    rows = []
    for t in triples:
        rows.append({
            "label": "",  # <- you fill this: 1 correct, 0 incorrect
            "subject": t["subject"],
            "relation": t["relation"],
            "object": t["object"],
            "conf_mean": t.get("conf_mean"),
            "conf_min": t.get("conf_min"),
            "p_true": t.get("p_true"),
            "passage_id": t["passage_id"],
            "title": passages.get(t["passage_id"], {}).get("title", ""),
            "passage_text": passages.get(t["passage_id"], {}).get("text", ""),
        })
    df = pd.DataFrame(rows)
    out = DATA / "to_label.csv"
    if out.exists():
        existing = pd.read_csv(out, dtype=str)
        if existing["label"].fillna("").str.strip().ne("").any():
            sys.exit(f"{out} already has labels in it. Refusing to overwrite and lose "
                      "hand-applied work. Move or rename the existing file first if you "
                      "really want a fresh sheet.")
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}")
    print("Open it, fill the `label` column with 1/0 until ~50 rows are 0, save, "
          "then run 30_score_crux.py")


if __name__ == "__main__":
    main()
