"""Metrics for the Phase 0 crux test: does a confidence signal separate correct
extractions from incorrect ones, and is it calibrated?

All functions take ``confidences`` in [0, 1] and binary ``labels`` (1 = correct).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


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


def _resample_weights(labels, groups, n_boot: int, seed: int):
    """Yield (correct-row counts, incorrect-row counts) for each bootstrap draw.

    With ``groups`` (e.g. passage ids) whole groups are resampled, because
    triples from one passage are not independent: an easy passage yields many
    correct triples at once. Without groups, correct and incorrect rows are
    resampled separately. Draws with one class only are skipped."""
    lab = np.asarray(labels)
    pos, neg = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
    rng = np.random.default_rng(seed)
    if groups is not None:
        _, gid = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        n_groups = gid.max() + 1
    for _ in range(n_boot):
        if groups is None:
            wp = np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos))
            wn = np.bincount(rng.integers(0, len(neg), len(neg)), minlength=len(neg))
        else:
            drawn = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
            wp, wn = drawn[gid[pos]], drawn[gid[neg]]
            if wp.sum() == 0 or wn.sum() == 0:
                continue
        yield wp, wn


def _pair_wins(confidences, labels) -> np.ndarray:
    """AUROC = mean over (correct, incorrect) pairs of 1 if the correct row scores
    higher, 0.5 on a tie. A resample only reweights rows, so score every pair
    once; each draw is then two matrix products."""
    conf = np.asarray(confidences, dtype=float)
    lab = np.asarray(labels)
    cp, cn = conf[lab == 1][:, None], conf[lab == 0][None, :]
    return (cp > cn) + 0.5 * (cp == cn)


def _weighted_auroc(wins: np.ndarray, wp: np.ndarray, wn: np.ndarray) -> float:
    return wp @ wins @ wn / (wp.sum() * wn.sum())


def auroc_ci(
    confidences: Sequence[float], labels: Sequence[int],
    groups: Optional[Sequence] = None,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap (1 - alpha) interval for AUROC, resampling ``groups``
    (passages) when given. With few incorrect rows (the Phase 0 sheet has 20)
    the interval is wide, and that width is the point."""
    lab = np.asarray(labels)
    if lab.min() == lab.max():
        return float("nan"), float("nan")
    wins = _pair_wins(confidences, lab)
    stats = [_weighted_auroc(wins, wp, wn)
             for wp, wn in _resample_weights(lab, groups, n_boot, seed)]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def auroc_diff_ci(
    conf_a: Sequence[float], conf_b: Sequence[float], labels: Sequence[int],
    groups: Optional[Sequence] = None,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> tuple[float, float, float]:
    """AUROC(a) - AUROC(b) with a paired bootstrap interval: both signals are
    scored on the same draws, so the shared luck of the sample cancels out.
    Returns (difference, low, high)."""
    lab = np.asarray(labels)
    if lab.min() == lab.max():
        return float("nan"), float("nan"), float("nan")
    wa, wb = _pair_wins(conf_a, lab), _pair_wins(conf_b, lab)
    diffs = [_weighted_auroc(wa, wp, wn) - _weighted_auroc(wb, wp, wn)
             for wp, wn in _resample_weights(lab, groups, n_boot, seed)]
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(auroc(conf_a, lab) - auroc(conf_b, lab)), float(lo), float(hi)


def gate(auroc_value: float) -> str:
    """SPEC.md gate on one AUROC: GO, MARGINAL, NO-GO, or undefined (NaN)."""
    if not np.isfinite(auroc_value):
        return "undefined"
    if auroc_value >= 0.70:
        return "GO"
    if auroc_value >= 0.60:
        return "MARGINAL"
    return "NO-GO"


def _cv_folds(labels, groups, k: int, seed: int):
    """Stratified folds (grouped by passage when ``groups`` is given), or None
    when no valid split exists: too few rows of a class, too few passages, or a
    training fold left with one class only."""
    lab = np.asarray(labels)
    k = min(k, int(np.bincount(lab, minlength=2).min()))
    if groups is not None:
        k = min(k, len(np.unique(np.asarray(groups).astype(str))))
    if k < 2:
        return None
    x = np.zeros((len(lab), 1))
    if groups is None:
        folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(x, lab))
    else:
        folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed)
                     .split(x, lab, groups))
    if any(len(np.unique(lab[train])) < 2 for train, _ in folds):
        return None
    return folds


def platt_cv(
    confidences: Sequence[float], labels: Sequence[int],
    groups: Optional[Sequence] = None, k: int = 5, seed: int = 0,
) -> np.ndarray:
    """Out-of-fold Platt scaling: each row's calibrated confidence comes from a
    logistic fit on the other folds, so ECE on the result is not scored on the
    rows it was fitted to. With ``groups`` (passages) no passage is split across
    folds, so the fit never sees a sibling of the row it scores. Fits on the
    logit of the clipped confidence, which keeps a raw signal that is already
    calibrated unchanged (slope 1, bias 0). All NaN when no valid split exists."""
    conf = np.clip(np.asarray(confidences, dtype=float), 1e-6, 1 - 1e-6)
    lab = np.asarray(labels)
    x = np.log(conf / (1 - conf)).reshape(-1, 1)
    folds = _cv_folds(lab, groups, k, seed)
    if folds is None:
        return np.full(len(lab), np.nan)
    out = np.empty(len(lab))
    for train, test in folds:
        model = LogisticRegression(C=1e6).fit(x[train], lab[train])
        out[test] = model.predict_proba(x[test])[:, 1]
    return out


def base_rate_cv(
    labels: Sequence[int], groups: Optional[Sequence] = None, k: int = 5, seed: int = 0,
) -> np.ndarray:
    """The fair constant baseline for ``platt_cv``: each row is predicted with the
    correct rate of the other folds (same folds), not with a rate that has
    already seen its own label."""
    lab = np.asarray(labels)
    folds = _cv_folds(lab, groups, k, seed)
    if folds is None:
        return np.full(len(lab), np.nan)
    out = np.empty(len(lab))
    for train, test in folds:
        out[test] = lab[train].mean()
    return out


def crux_report(signals: dict[str, Sequence[float]], labels: Sequence[int],
                groups: Optional[Sequence] = None) -> dict:
    """Score every candidate confidence signal and apply the go/no-go gate.

    ``signals`` maps a signal name (e.g. "mean_logprob") to its [0, 1]
    confidences. ``groups`` (passage ids) makes the AUROC interval resample
    passages instead of rows. Returns per-signal metrics plus the best AUROC and
    a verdict.
    """
    lab = np.asarray(labels)
    base_rate = float(lab.mean()) if len(lab) else float("nan")
    oof_rate = base_rate_cv(lab, groups)
    rows = {}
    for name, conf in signals.items():
        rows[name] = {
            "auroc": auroc(conf, lab),
            "auroc_ci95": auroc_ci(conf, lab, groups),
            "ece": ece(conf, lab),
            "brier": brier(conf, lab),
            "aurc": aurc(conf, lab),
        }
        # Calibrated ECE alone flatters a useless signal (always predicting the
        # base rate scores ~0), so report calibrated Brier next to it.
        calibrated = platt_cv(conf, lab, groups)
        ok = np.isfinite(calibrated).all()
        rows[name]["ece_platt_cv"] = ece(calibrated, lab) if ok else float("nan")
        rows[name]["brier_platt_cv"] = brier(calibrated, lab) if ok else float("nan")
        rows[name]["gate"] = gate(rows[name]["auroc"])

    finite = {n: r["auroc"] for n, r in rows.items() if np.isfinite(r["auroc"])}
    best_name = max(finite, key=finite.get) if finite else None
    best_auroc = finite[best_name] if best_name else float("nan")

    # Is the winner really better, or is that noise? Paired against each other.
    vs_best = {}
    if best_name:
        for name in rows:
            if name != best_name:
                vs_best[name] = auroc_diff_ci(signals[best_name], signals[name], lab, groups)

    verdict = {
        "undefined": "undefined (need both correct and incorrect labels)",
        "GO": "GO: signal is real, proceed to the full pipeline",
        "MARGINAL": "MARGINAL: proceed with tempered expectations",
        "NO-GO": "NO-GO: pivot the confidence source or report the negative result",
    }[gate(best_auroc)]

    return {
        "n": int(len(lab)),
        "base_rate_correct": base_rate,
        "brier_base_rate": base_rate * (1 - base_rate),
        "brier_base_rate_cv": brier(oof_rate, lab) if np.isfinite(oof_rate).all() else float("nan"),
        "per_signal": rows,
        "best_signal": best_name,
        "best_auroc": best_auroc,
        "best_minus_other_auroc_ci95": vs_best,
        "verdict": verdict,
    }
