import importlib.util
import json
from pathlib import Path

import pandas as pd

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
    assert "VERDICT: GO" in capsys.readouterr().out
