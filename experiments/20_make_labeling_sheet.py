"""Phase 0, step 3 (CPU): turn scored triples into a blind sheet for human labeling.

Reads data/triples_raw.jsonl and data/sample_passages.jsonl and writes two files:
- data/to_label.csv: row_id, an empty `label` column, the triple and its source
  passage. No model scores, so they cannot sway the labels.
- data/to_label.scores.csv: row_id, the triple and its confidence signals. 30_score_crux.py
  joins it back by row_id.
You fill `label` with 1 (triple is correct per the passage) or 0 (incorrect).
Label until there are at least ~50 incorrect rows (about 450 rows at the ~89%
correct rate seen so far); fewer gives a uselessly wide AUROC interval.

To relabel an old sheet that showed the scores, blind it first:
    python experiments/20_make_labeling_sheet.py --blind data/to_label_v1.csv data/relabel
writes data/relabel/to_label.csv (labels emptied) and data/relabel/to_label.scores.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TRIPLE = ["subject", "relation", "object"]
SCORES = ["conf_mean", "conf_min", "p_true"]
SHEET_COLUMNS = ["row_id", "label", *TRIPLE, "passage_id", "title", "passage_text"]
SCORE_COLUMNS = ["row_id", *TRIPLE, "passage_id", *SCORES]


def split_sheet(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One table with triples and scores -> (blind sheet with empty labels, scores)."""
    df = df.reset_index(drop=True).copy()
    df["row_id"] = range(len(df))
    df["label"] = ""
    for col in SHEET_COLUMNS + SCORE_COLUMNS:
        if col not in df:
            df[col] = ""
    return df[SHEET_COLUMNS], df[SCORE_COLUMNS]


def has_labels(path: Path) -> bool:
    if not path.exists():
        return False
    return pd.read_csv(path, dtype=str)["label"].fillna("").str.strip().ne("").any()


def write_pair(df: pd.DataFrame, out_dir: Path) -> None:
    sheet_path = out_dir / "to_label.csv"
    if has_labels(sheet_path):
        sys.exit(f"{sheet_path} already has labels in it. Refusing to overwrite and lose "
                 "hand-applied work. Move or rename it, together with its .scores.csv, "
                 "first if you really want a fresh sheet.")
    scores_path = sheet_path.with_suffix(".scores.csv")
    if scores_path.exists() and not sheet_path.exists():
        # Its sheet was moved away (as the message above asks) but the scores
        # were not: they belong to that labeled sheet, so do not overwrite them.
        sys.exit(f"{scores_path} exists without its sheet. If you moved to_label.csv, "
                 "move its .scores.csv with it under the same new name first.")
    sheet, scores = split_sheet(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(scores_path, index=False)
    sheet.to_csv(sheet_path, index=False)
    print(f"wrote {len(sheet)} rows -> {sheet_path} (blind) and {scores_path}")


def main() -> None:
    triples = [json.loads(l) for l in (DATA / "triples_raw.jsonl").open()]
    passages = {p["id"]: p for p in map(json.loads, (DATA / "sample_passages.jsonl").open())}

    rows = []
    for t in triples:
        p = passages.get(t["passage_id"], {})
        rows.append({**{k: t[k] for k in TRIPLE}, **{k: t.get(k) for k in SCORES},
                     "passage_id": t["passage_id"], "title": p.get("title", ""),
                     "passage_text": p.get("text", "")})
    write_pair(pd.DataFrame(rows), DATA)
    print("Open to_label.csv, fill the `label` column with 1/0 until ~50 rows are 0, "
          "save, then run 30_score_crux.py")


def blind(src: Path, out_dir: Path) -> None:
    """Split an old sheet that shows the scores into a blind sheet and scores."""
    # As text: "NA" or "001" must reach the labeler exactly as the model wrote it.
    write_pair(pd.read_csv(src, dtype=str, keep_default_na=False), out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blind", nargs=2, metavar=("OLD_SHEET", "OUT_DIR"), type=Path,
                    help="blind an existing sheet instead of building one from triples")
    args = ap.parse_args()
    blind(*args.blind) if args.blind else main()
