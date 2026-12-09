import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "25_label_sheet.py"
_spec = importlib.util.spec_from_file_location("label_ui", _path)
label_ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(label_ui)


def _sheet(d):
    p = d / "to_label.csv"
    pd.DataFrame({
        "row_id": ["0", "1"], "label": ["", "1"],
        "subject": ["NA", "001"], "relation": ["is", "code"], "object": ["x", "y"],
        "passage_id": ["p1", "p1"], "title": ["T", "T"], "passage_text": ["a, \"b\"", "c"],
    }).to_csv(p, index=False)
    return p


def test_label_saves_only_label_column(tmp_path):
    p = _sheet(tmp_path)
    before = p.read_text()
    df = label_ui.load(p)
    label_ui.set_label(df, "0", "0")
    label_ui.save(df, p)
    after = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert after["label"].tolist() == ["0", "1"]
    assert after["subject"].tolist() == ["NA", "001"]
    assert after.drop(columns="label").equals(
        pd.read_csv(pd.io.common.StringIO(before), dtype=str, keep_default_na=False).drop(columns="label"))
    assert not (tmp_path / "to_label.csv.tmp").exists()


def test_counts_and_clear(tmp_path):
    df = label_ui.load(_sheet(tmp_path))
    label_ui.set_label(df, "0", "0")
    assert label_ui.counts(df)["labeled"] == 2 and label_ui.counts(df)["wrong"] == 1
    label_ui.set_label(df, "0", "")
    assert label_ui.counts(df)["labeled"] == 1 and label_ui.counts(df)["wrong"] == 0


def test_rejects_bad_label_and_unknown_row(tmp_path):
    df = label_ui.load(_sheet(tmp_path))
    with pytest.raises(ValueError):
        label_ui.set_label(df, "0", "2")
    with pytest.raises(KeyError):
        label_ui.set_label(df, "9", "1")


def test_refuses_sheet_without_passage(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame({"label": ["1"], "subject": ["a"]}).to_csv(p, index=False)
    with pytest.raises(SystemExit):
        label_ui.load(p)
