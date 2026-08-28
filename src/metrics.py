"""Metrics for the Phase 0 crux test: does a confidence signal separate correct
extractions from incorrect ones, and is it calibrated?

All functions take ``confidences`` in [0, 1] and binary ``labels`` (1 = correct).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


def auroc(confidences: Sequence[float], labels: Sequence[int]) -> float:
    """Probability a random correct triple outranks a random incorrect one.

    0.5 = no signal, >0.7 = meaningful, >0.8 = strong. Returns NaN if only one
    class is present (AUROC is undefined there)."""
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(confidences, dtype=float)))


def ece(confidences: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error over equal-width confidence bins. 0 = perfect."""
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    lab = np.asarray(labels, dtype=float)
    n = len(lab)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # Include the right edge only in the last bin so [0.9, 1.0] is covered.
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        m = int(mask.sum())
        if m == 0:
            continue
        acc = lab[mask].mean()
        avg_conf = conf[mask].mean()
        total += (m / n) * abs(acc - avg_conf)
    return float(total)


def brier(confidences: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error of confidence vs outcome. Lower is better; 0.25 is the
    score of predicting 0.5 for everything."""
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    return float(brier_score_loss(np.asarray(labels), conf))


def risk_coverage_curve(
    confidences: Sequence[float], labels: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep a confidence threshold from accept-all to accept-most-confident.

    Returns (coverage, risk) where coverage[k] is the fraction answered and
    risk[k] is the error rate among those answered, accepting the top-k most
    confident triples."""
    order = np.argsort(-np.asarray(confidences, dtype=float))
    lab = np.asarray(labels, dtype=float)[order]
    k = np.arange(1, len(lab) + 1)
    coverage = k / len(lab)
    accuracy = np.cumsum(lab) / k
    risk = 1.0 - accuracy
    return coverage, risk


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral of y over x. Hand-rolled so it works on both
    numpy < 2 (np.trapz) and numpy >= 2 (np.trapezoid)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


def aurc(confidences: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the risk-coverage curve. Lower is better: a good confidence
    signal keeps risk low even as coverage grows."""
    coverage, risk = risk_coverage_curve(confidences, labels)
    return _trapezoid(risk, coverage)


def crux_report(signals: dict[str, Sequence[float]], labels: Sequence[int]) -> dict:
    """Score every candidate confidence signal and apply the go/no-go gate.

    ``signals`` maps a signal name (e.g. "mean_logprob") to its [0, 1]
    confidences. Returns per-signal metrics plus the best AUROC and a verdict.
    """
    lab = np.asarray(labels)
    base_rate = float(lab.mean()) if len(lab) else float("nan")
    rows = {}
    for name, conf in signals.items():
        rows[name] = {
            "auroc": auroc(conf, lab),
            "ece": ece(conf, lab),
            "brier": brier(conf, lab),
            "aurc": aurc(conf, lab),
        }

    finite = {n: r["auroc"] for n, r in rows.items() if np.isfinite(r["auroc"])}
    best_name = max(finite, key=finite.get) if finite else None
    best_auroc = finite[best_name] if best_name else float("nan")

    if not np.isfinite(best_auroc):
        verdict = "undefined (need both correct and incorrect labels)"
    elif best_auroc >= 0.70:
        verdict = "GO: signal is real, proceed to the full pipeline"
    elif best_auroc >= 0.60:
        verdict = "MARGINAL: proceed with tempered expectations"
    else:
        verdict = "NO-GO: pivot the confidence source or report the negative result"

    return {
        "n": int(len(lab)),
        "base_rate_correct": base_rate,
        "per_signal": rows,
        "best_signal": best_name,
        "best_auroc": best_auroc,
        "verdict": verdict,
    }
