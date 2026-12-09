"""Phase 0, step 4 (CPU): the go/no-go gate.

Reads the labeled CSV and reports, for each confidence signal, how well it
separates correct from incorrect triples (AUROC) and how calibrated it is
(ECE, Brier, AURC). Prints the verdict from SPEC.md:
  AUROC >= 0.70 -> GO; 0.60-0.70 -> MARGINAL; < 0.60 -> NO-GO.

    python experiments/30_score_crux.py [SHEET]   (default data/to_label.csv)
Output: prints a table + verdict, saves crux_result.json next to the sheet
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

from src.metrics import auroc, auroc_ci, crux_report, gate

MIN_INCORRECT = 50

CANDIDATE_SIGNALS = {
    "mean_logprob": "conf_mean",
    "min_logprob": "conf_min",
    "p_true": "p_true",
}
# SPEC.md's hypothesis is about extraction-time logprobs. P(True) is a separate
# verifier that costs one more model pass per triple. The overall verdict takes
# the best signal of either kind, so report each kind on its own too.
SIGNAL_KINDS = {
    "extraction-time logprobs (the SPEC hypothesis)": ["mean_logprob", "min_logprob"],
    "P(True) verifier (one extra pass per triple)": ["p_true"],
}


def object_in_passage(df: pd.DataFrame) -> pd.Series:
    """Free baseline: 1 if the object text appears in the passage, else 0. Not a
    gate candidate; a confidence signal worth its cost should beat it."""
    return pd.Series([float(str(o).strip().lower() in str(p).lower())
                      for o, p in zip(df["object"], df["passage_text"])], index=df.index)


def _finite_or_null(x):
    """NaN and inf are not JSON; write them as null."""
    if isinstance(x, dict):
        return {k: _finite_or_null(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite_or_null(v) for v in x]
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    return x


def manifest(sheet: Path) -> dict:
    """What this result was computed from, so it can be replayed and checked."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {
        "input": sheet.name,
        "input_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(),
        "git_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
    }


def join_scores(df: pd.DataFrame, scores_path: Path) -> pd.DataFrame:
    """A blind sheet has no score columns: join them from its .scores.csv by row_id,
    and stop if the triple text disagrees (scores from a different run). An old
    sheet that carries its own scores is returned as is."""
    if any(col in df for col in CANDIDATE_SIGNALS.values()):
        return df
    if "row_id" not in df or not scores_path.exists():
        sys.exit(f"The sheet has no score columns and there is no {scores_path} to join.")
    scores = pd.read_csv(scores_path)
    merged = df.merge(scores, on="row_id", how="left", suffixes=("", "_scores"),
                      validate="one_to_one")
    for col in ("subject", "relation", "object", "passage_id"):
        a = merged[col].astype(str).str.strip()
        b = merged[f"{col}_scores"].astype(str).str.strip()
        bad = merged.loc[a != b, "row_id"].tolist()
        if bad:
            first = merged.loc[a != b].iloc[0]
            sys.exit(f"{scores_path} does not match the sheet: `{col}` differs on row_id "
                     f"{bad[:5]}. First: sheet {first[col]!r}, scores "
                     f"{first[f'{col}_scores']!r}. Scores from another run, or a "
                     "spreadsheet app reformatted a cell (dates, money)? Fix the cell "
                     "back, or save the sheet without type conversion.")
    return merged


def main(argv: list[str] | None = None) -> None:
    sheet = Path(argv[0]) if argv else DATA / "to_label.csv"
    if not sheet.exists():
        sys.exit(f"No labeling sheet at {sheet}. Make it with 20_make_labeling_sheet.py "
                 "(or colab_phase0.py) and fill the `label` column first.")
    scores_path = sheet.with_suffix(".scores.csv")
    df = join_scores(pd.read_csv(sheet), scores_path)
    df = df[df["label"].apply(lambda x: str(x).strip() in {"0", "1", "0.0", "1.0"})].copy()
    if df.empty:
        sys.exit("No labeled rows found. Fill the `label` column with 1/0 first.")
    # Through float: a column with a note like "?" is read as strings, and int("1.0") fails.
    labels = df["label"].astype(str).str.strip().astype(float).astype(int).to_numpy()
    n_wrong = int((labels == 0).sum())
    if n_wrong < MIN_INCORRECT:
        print(f"[warn] only {n_wrong} incorrect rows; under {MIN_INCORRECT} the AUROC "
              "interval is too wide to trust a gate call either way", file=sys.stderr)

    signals = {}
    for name, col in CANDIDATE_SIGNALS.items():
        if col in df and df[col].notna().any():
            # Fill any missing confidences with 0 (treated as least confident).
            signals[name] = df[col].fillna(0.0).to_numpy()

    groups = df["passage_id"].to_numpy() if "passage_id" in df else None
    report = crux_report(signals, labels, groups)

    print(f"\nlabeled triples: {report['n']}   "
          f"correct rate: {report['base_rate_correct']:.2f}\n")
    print(f"{'signal':14s} {'AUROC':>7s} {'95% CI':>13s} {'gate':>8s} "
          f"{'ECE':>7s} {'ECE cal':>7s} {'Brier':>7s} {'Br cal':>7s} {'AURC':>7s}")
    print("-" * 86)
    for name, m in report["per_signal"].items():
        lo, hi = m["auroc_ci95"]
        print(f"{name:14s} {m['auroc']:7.3f} {f'[{lo:.2f}, {hi:.2f}]':>13s} "
              f"{m['gate']:>8s} {m['ece']:7.3f} {m['ece_platt_cv']:7.3f} "
              f"{m['brier']:7.3f} {m['brier_platt_cv']:7.3f} {m['aurc']:7.3f}")
    print("-" * 86)
    if groups is not None:
        print("95% CI: bootstrap over passages, since triples from one passage are not independent.")
    print("cal = after Platt scaling fitted out-of-fold (up to 5 folds"
          f"{', by passage' if groups is not None else ''}; nan when no fold split "
          "has both classes). Always guessing "
          f"the base rate (also out-of-fold) gives Brier {report['brier_base_rate_cv']:.3f}.")
    print(f"best signal: {report['best_signal']}  "
          f"(AUROC {report['best_auroc']:.3f})")
    if report["best_minus_other_auroc_ci95"]:
        print("  paired differences (exploratory: the best signal was picked on these "
              "same labels, and the intervals are not adjusted for that):")
    for name, (d, lo, hi) in report["best_minus_other_auroc_ci95"].items():
        sure = "interval above 0" if lo > 0 else "interval includes 0"
        print(f"  {report['best_signal']} - {name}: {d:+.3f} [{lo:+.2f}, {hi:+.2f}] ({sure})")
    for name, m in report["per_signal"].items():
        lo, hi = m["auroc_ci95"]
        lines = [x for x in (0.60, 0.70) if lo < x <= hi]
        if lines:
            word = "lines" if len(lines) > 1 else "line"
            print(f"  note: {name}'s interval crosses the {' and '.join(map(str, lines))} "
                  f"gate {word}, so its gate could flip with more labels")
    report["by_kind"] = {}
    for kind, names in SIGNAL_KINDS.items():
        scored = {n: report["per_signal"][n]["auroc"] for n in names if n in report["per_signal"]}
        if not scored:
            continue
        best = max(scored, key=scored.get)
        report["by_kind"][kind] = {"best_signal": best, "auroc": scored[best],
                                   "gate": gate(scored[best])}
        print(f"  {kind}: {gate(scored[best])} ({best}, AUROC {scored[best]:.3f})")
    if {"object", "passage_text"} <= set(df.columns):
        base = object_in_passage(df).to_numpy()
        a, (lo, hi) = auroc(base, labels), auroc_ci(base, labels, groups)
        report["baselines"] = {"object_in_passage": {"auroc": a, "auroc_ci95": (lo, hi)}}
        print(f"  baseline, object text appears in passage (free, not gated): "
              f"AUROC {a:.3f} [{lo:.2f}, {hi:.2f}]")
    gates = {k: v["gate"] for k, v in report["by_kind"].items()}
    passed = [k.split(" (")[0] for k, g in gates.items() if g == "GO"]
    if passed and len(passed) < len(gates):
        # The overall gate takes any signal; say which kind it rests on.
        failed = [f"{k.split(' (')[0]} {g}" for k, g in gates.items() if g != "GO"]
        report["verdict"] += (f" (on {' and '.join(passed)} only; "
                              f"{'; '.join(failed)} on this sample)")
    print(f"VERDICT: {report['verdict']}\n")

    report["manifest"] = manifest(sheet)
    if not any(col in pd.read_csv(sheet, nrows=0) for col in CANDIDATE_SIGNALS.values()):
        # Blind sheet: the scores came from the sidecar, so it decides the verdict too.
        report["manifest"]["scores"] = scores_path.name
        report["manifest"]["scores_sha256"] = hashlib.sha256(scores_path.read_bytes()).hexdigest()
    out = sheet.with_name("crux_result.json")
    out.write_text(json.dumps(_finite_or_null(report), indent=2, allow_nan=False))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
