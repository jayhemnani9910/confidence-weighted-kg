import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "20_make_labeling_sheet.py"
_spec = importlib.util.spec_from_file_location("make_sheet", _path)
make_sheet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_sheet)


def _inputs(d):
    (d / "sample_passages.jsonl").write_text(
        json.dumps({"id": "p1", "text": "Obama was born in Hawaii.", "title": "Obama"}) + "\n")
    (d / "triples_raw.jsonl").write_text(json.dumps({
        "subject": "Obama", "relation": "born in", "object": "Hawaii",
        "conf_mean": 0.9, "conf_min": 0.8, "p_true": 0.95, "passage_id": "p1"}) + "\n")


def test_sheet_has_passage_and_title(tmp_path, monkeypatch):
    _inputs(tmp_path)
    monkeypatch.setattr(make_sheet, "DATA", tmp_path)
    make_sheet.main()
    row = pd.read_csv(tmp_path / "to_label.csv").iloc[0]
    assert row["title"] == "Obama"
    assert row["passage_text"] == "Obama was born in Hawaii."


def test_refuses_to_overwrite_labels(tmp_path, monkeypatch):
    _inputs(tmp_path)
    (tmp_path / "to_label.csv").write_text("label,subject\n1,x\n")
    monkeypatch.setattr(make_sheet, "DATA", tmp_path)
    with pytest.raises(SystemExit):
        make_sheet.main()
    assert (tmp_path / "to_label.csv").read_text() == "label,subject\n1,x\n"
