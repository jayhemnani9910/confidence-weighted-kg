import math

import numpy as np

from src.metrics import (
    aurc,
    auroc,
    auroc_ci,
    auroc_diff_ci,
    base_rate_cv,
    brier,
    crux_report,
    ece,
    gate,
    platt_cv,
)


def test_auroc_perfect_reversed_and_one_class():
    labels = [0, 0, 1, 1]
    assert auroc([0.1, 0.2, 0.8, 0.9], labels) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], labels) == 0.0
    assert math.isnan(auroc([0.1, 0.9], [1, 1]))


def test_ece_zero_when_calibrated_and_known_value():
    # 10 rows at 0.8 confidence, 8 correct: perfectly calibrated.
    conf = [0.8] * 10
    assert ece(conf, [1] * 8 + [0] * 2) == 0.0
    # All confident at 1.0, half wrong -> gap 0.5.
    assert ece([1.0] * 4, [1, 1, 0, 0]) == 0.5


def test_brier_matches_definition():
    conf, lab = [0.9, 0.2, 0.6], [1, 0, 0]
    expected = np.mean([(0.9 - 1) ** 2, 0.2 ** 2, 0.6 ** 2])
    assert abs(brier(conf, lab) - expected) < 1e-12


def test_aurc_lower_for_better_ranking():
    labels = [1, 1, 1, 0]
    good = aurc([0.9, 0.8, 0.7, 0.1], labels)
    bad = aurc([0.1, 0.8, 0.7, 0.9], labels)
    # Risk is 0 until the wrong row enters at full coverage: one trapezoid of
    # width 0.25 rising from 0 to 0.25.
    assert good == 0.03125
    assert bad > good


def test_crux_report_gate_thresholds():
    labels = [0, 0, 1, 1, 1, 1]
    perfect = [0.1, 0.2, 0.7, 0.8, 0.9, 0.95]
    r = crux_report({"perfect": perfect}, labels)
    assert r["best_signal"] == "perfect"
    assert r["verdict"].startswith("GO")
    # AUROC 0.5: each negative ties-out half the positives.
    flat = [0.5] * 6
    assert crux_report({"flat": flat}, labels)["verdict"].startswith("NO-GO")
    assert crux_report({"x": [0.5, 0.5]}, [1, 1])["verdict"].startswith("undefined")


def test_auroc_ci_brackets_point_and_narrows_with_more_data():
    rng = np.random.default_rng(1)
    def sample(n):
        lab = rng.integers(0, 2, n)
        conf = np.clip(0.5 + 0.2 * (lab - 0.5) + rng.normal(0, 0.15, n), 0, 1)
        return conf, lab
    c_small, l_small = sample(60)
    c_big, l_big = sample(2000)
    lo, hi = auroc_ci(c_small, l_small)
    assert lo <= auroc(c_small, l_small) <= hi
    lo_b, hi_b = auroc_ci(c_big, l_big, n_boot=300)
    assert (hi_b - lo_b) < (hi - lo)
    assert all(math.isnan(v) for v in auroc_ci([0.1, 0.9], [1, 1]))


def test_auroc_ci_is_reproducible():
    conf, lab = [0.2, 0.4, 0.6, 0.8, 0.3, 0.7], [0, 0, 1, 1, 1, 0]
    assert auroc_ci(conf, lab) == auroc_ci(conf, lab)


def test_gate_per_signal():
    assert [gate(x) for x in (0.85, 0.70, 0.65, 0.59, float("nan"))] == [
        "GO", "GO", "MARGINAL", "NO-GO", "undefined"]
    r = crux_report({"good": [0.1, 0.2, 0.8, 0.9], "bad": [0.9, 0.8, 0.2, 0.1]},
                    [0, 0, 1, 1])
    assert r["per_signal"]["good"]["gate"] == "GO"
    assert r["per_signal"]["bad"]["gate"] == "NO-GO"
    assert r["verdict"].startswith("GO")


def test_platt_cv_fixes_overconfidence_out_of_fold():
    rng = np.random.default_rng(2)
    n = 2000
    p = rng.uniform(0.3, 0.9, n)          # true correctness probability
    lab = (rng.random(n) < p).astype(int)
    overconfident = np.clip(p + 0.09, 0, 1)
    cal = platt_cv(overconfident, lab)
    assert ece(cal, lab) < ece(overconfident, lab) / 2
    assert np.isnan(platt_cv([0.2, 0.9, 0.8], [1, 1, 0])).all()  # one negative: no folds


def test_auroc_ci_by_group_is_wider_when_groups_are_clustered():
    # 10 passages; whole passages are easy (all correct, high conf) or hard.
    rng = np.random.default_rng(4)
    conf, lab, grp = [], [], []
    for g in range(10):
        easy = g % 2 == 0
        for _ in range(15):
            lab.append(int(rng.random() < (0.95 if easy else 0.6)))
            conf.append(float(np.clip((0.8 if easy else 0.5) + rng.normal(0, 0.1), 0, 1)))
            grp.append(f"p{g}")
    lo_r, hi_r = auroc_ci(conf, lab)
    lo_g, hi_g = auroc_ci(conf, lab, grp)
    assert lo_g <= auroc(conf, lab) <= hi_g
    assert (hi_g - lo_g) > (hi_r - lo_r)


def test_auroc_diff_ci_zero_for_identical_and_positive_for_better():
    rng = np.random.default_rng(5)
    lab = rng.integers(0, 2, 300)
    good = np.clip(0.5 + 0.3 * (lab - 0.5) + rng.normal(0, 0.15, 300), 0, 1)
    noise = rng.random(300)
    assert auroc_diff_ci(good, good, lab, n_boot=200) == (0.0, 0.0, 0.0)
    d, lo, hi = auroc_diff_ci(good, noise, lab, n_boot=300)
    assert lo > 0 and lo <= d <= hi
    groups = np.arange(300) // 10
    d_g, lo_g, hi_g = auroc_diff_ci(good, noise, lab, groups, n_boot=300)
    assert d_g == d and lo_g <= d_g <= hi_g


def test_platt_cv_by_group_keeps_passages_out_of_their_own_fit(monkeypatch):
    import src.metrics as metrics
    fits = []
    real_fit, real_predict = (metrics.LogisticRegression.fit,
                              metrics.LogisticRegression.predict_proba)

    def fit(self, x, y):
        fits.append({"train": set(np.round(x[:, 0], 9))})
        return real_fit(self, x, y)

    def predict(self, x):
        fits[-1]["test"] = set(np.round(x[:, 0], 9))
        return real_predict(self, x)

    monkeypatch.setattr(metrics.LogisticRegression, "fit", fit)
    monkeypatch.setattr(metrics.LogisticRegression, "predict_proba", predict)
    # One distinct confidence per passage, so a row's value names its passage.
    groups = np.repeat(np.arange(20), 5)
    conf = np.repeat(np.linspace(0.05, 0.95, 20), 5)
    lab = np.tile([1, 1, 1, 0, 1], 20)
    assert np.isfinite(platt_cv(conf, lab, groups)).all()
    assert len(fits) == 5
    for f in fits:
        assert f["test"] and not (f["train"] & f["test"])


def test_platt_cv_returns_nan_instead_of_crashing_on_infeasible_groups():
    conf = [.1, .2, .3, .4, .5, .6, .7, .8, .9, .15, .25, .35]
    three_groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    assert np.isfinite(platt_cv(conf, [1, 0] * 6, three_groups)).all()  # k capped to 3
    # Each passage is all one class, so every training fold has one class.
    assert np.isnan(platt_cv([.1, .2, .8, .9], [0, 0, 1, 1], ["a", "a", "b", "b"])).all()
    r = crux_report({"x": [.1, .2, .8, .9]}, [0, 0, 1, 1], ["a", "a", "b", "b"])
    assert r["per_signal"]["x"]["auroc"] == 1.0
    assert math.isnan(r["per_signal"]["x"]["brier_platt_cv"])


def test_base_rate_cv_uses_only_other_folds():
    lab = np.array([1] * 8 + [0] * 2 + [1] * 5 + [0] * 5)
    groups = np.repeat(["a", "b"], 10)
    oof = base_rate_cv(lab, groups, k=2)
    # Passage a is predicted with b's rate and the other way round.
    assert np.allclose(oof[:10], 0.5) and np.allclose(oof[10:], 0.8)


def test_blank_group_id_does_not_crash():
    groups = ["p1", "p1", float("nan"), "p2", "p2", "p3"]
    lo, hi = auroc_ci([.9, .8, .3, .2, .7, .1], [1, 1, 0, 0, 1, 0], groups, n_boot=200)
    assert lo <= hi
