import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "30_score_crux.py"
_spec = importlib.util.spec_from_file_location("score_crux", _path)
score_crux = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score_crux)


def test_scores_only_labeled_rows(tmp_path, monkeypatch, capsys):
    df = pd.DataFrame({
        "label": ["1", "1", "0", "0", "", "1"],
        "conf_mean": [0.9, 0.8, 0.3, 0.2, 0.5, 0.95],
        "conf_min": [0.7, 0.6, 0.1, 0.2, 0.5, 0.9],
        "p_true": [0.99, 0.9, 0.1, None, 0.5, 0.97],
    })
    df.to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    result = json.loads((tmp_path / "crux_result.json").read_text())
    assert result["n"] == 5
    assert result["per_signal"]["mean_logprob"]["auroc"] == 1.0
    assert result["verdict"].startswith("GO")
    assert result["by_kind"]["P(True) verifier (one extra pass per triple)"]["gate"] == "GO"
    assert "VERDICT: GO" in capsys.readouterr().out


def test_reports_each_kind_on_its_own(tmp_path, monkeypatch, capsys):
    # Logprobs carry no signal, P(True) separates perfectly.
    df = pd.DataFrame({
        "label": [1, 1, 0, 0],
        "conf_mean": [0.2, 0.9, 0.2, 0.9],
        "conf_min": [0.5, 0.5, 0.5, 0.5],
        "p_true": [0.9, 0.8, 0.1, 0.2],
    })
    df.to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    out = capsys.readouterr().out
    assert "extraction-time logprobs (the SPEC hypothesis): NO-GO" in out
    assert "P(True) verifier (one extra pass per triple): GO" in out
    assert "VERDICT: GO" in out
    assert ("(on P(True) verifier only; extraction-time logprobs NO-GO on this sample)"
            in out.splitlines()[-3])


def test_float_style_labels_next_to_notes(tmp_path, monkeypatch):
    # A "?" note makes pandas read the column as strings, including "1.0".
    (tmp_path / "to_label.csv").write_text(
        "label,conf_mean,conf_min,p_true\n"
        "1.0,0.9,0.8,0.9\n0.0,0.2,0.1,0.1\n?,0.5,0.5,0.5\n1,0.8,0.7,0.95\n0,0.3,0.2,0.2\n")
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    result = json.loads((tmp_path / "crux_result.json").read_text())
    assert result["n"] == 4
    assert result["per_signal"]["p_true"]["auroc"] == 1.0


def test_warns_on_few_incorrect_rows(tmp_path, monkeypatch, capsys):
    pd.DataFrame({"label": [1, 1, 0], "conf_mean": [0.9, 0.8, 0.1],
                  "conf_min": [0.9, 0.8, 0.1], "p_true": [0.9, 0.8, 0.1]}
                 ).to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    assert "only 1 incorrect rows" in capsys.readouterr().err


def test_missing_sheet_is_one_clear_message(tmp_path, monkeypatch):
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="No labeling sheet"):
        score_crux.main()


def test_result_records_input_hash_and_versions(tmp_path, monkeypatch):
    import hashlib
    pd.DataFrame({"label": [1, 0], "conf_mean": [0.9, 0.1], "conf_min": [0.9, 0.1],
                  "p_true": [0.9, 0.1]}).to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    m = json.loads((tmp_path / "crux_result.json").read_text())["manifest"]
    assert m["input_sha256"] == hashlib.sha256((tmp_path / "to_label.csv").read_bytes()).hexdigest()
    assert m["numpy"] and m["pandas"] and m["scikit-learn"]


def test_string_match_baseline_is_reported_but_not_gated(tmp_path, monkeypatch, capsys):
    pd.DataFrame({
        "label": [1, 1, 0, 0],
        "object": ["Hawaii", "1961", "Kenya", "Paris"],
        "passage_text": ["Born in Hawaii in 1961."] * 4,
        "conf_mean": [0.4, 0.3, 0.9, 0.8], "conf_min": [0.4, 0.3, 0.9, 0.8],
        "p_true": [0.4, 0.3, 0.9, 0.8],
    }).to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    result = json.loads((tmp_path / "crux_result.json").read_text())
    assert result["baselines"]["object_in_passage"]["auroc"] == 1.0
    assert result["verdict"].startswith("NO-GO")  # the baseline cannot make a GO
    assert "object text appears in passage" in capsys.readouterr().out


def test_result_json_has_no_nan(tmp_path, monkeypatch):
    # One incorrect row: AUROC is defined, calibration is not.
    pd.DataFrame({"label": [1, 1, 1, 0], "conf_mean": [0.9, 0.8, 0.7, 0.1],
                  "conf_min": [0.9, 0.8, 0.7, 0.1], "p_true": [0.9, 0.8, 0.7, 0.1]}
                 ).to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    text = (tmp_path / "crux_result.json").read_text()
    assert "NaN" not in text
    assert json.loads(text)["per_signal"]["p_true"]["brier_platt_cv"] is None


def test_scores_sheet_given_on_command_line(tmp_path, monkeypatch):
    run = tmp_path / "run2"
    run.mkdir()
    pd.DataFrame({
        "label": ["1", "1", "0", "0"],
        "conf_mean": [0.9, 0.8, 0.3, 0.2],
        "conf_min": [0.7, 0.6, 0.1, 0.2],
        "p_true": [0.99, 0.9, 0.1, 0.2],
    }).to_csv(run / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main([str(run / "to_label.csv")])
    assert json.loads((run / "crux_result.json").read_text())["n"] == 4
    assert not (tmp_path / "crux_result.json").exists()
