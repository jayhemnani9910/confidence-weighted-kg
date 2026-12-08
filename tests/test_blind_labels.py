import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_sheet = _load("make_sheet", "20_make_labeling_sheet.py")
score_crux = _load("score_crux", "30_score_crux.py")
colab = _load("colab_phase0", "colab_phase0.py")

SCORE_COLS = {"conf_mean", "conf_min", "p_true"}


def _old_sheet():
    return pd.DataFrame({
        "label": [1, 1, 0, 0, 1, 0],
        "subject": ["A", "B", "C", "D", "E", "F"], "relation": ["r"] * 6,
        "object": ["x", "y", "z", "w", "v", "u"],
        "conf_mean": [0.9, 0.7, 0.4, 0.2, 0.8, 0.3],
        "conf_min": [0.8, 0.6, 0.5, 0.1, 0.7, 0.2],
        "p_true": [0.99, 0.95, 0.1, 0.3, 0.9, 0.05],
        "passage_id": ["p1", "p1", "p2", "p2", "p3", "p3"],
        "passage_text": ["t1", "t1", "t2", "t2", "t3", "t3"],
    })


def test_sheet_from_triples_shows_no_scores(tmp_path, monkeypatch):
    import json
    (tmp_path / "sample_passages.jsonl").write_text(
        json.dumps({"id": "p1", "text": "t", "title": "T"}) + "\n")
    (tmp_path / "triples_raw.jsonl").write_text(json.dumps({
        "subject": "A", "relation": "r", "object": "x", "conf_mean": 0.9,
        "conf_min": 0.8, "p_true": 0.95, "passage_id": "p1"}) + "\n")
    monkeypatch.setattr(make_sheet, "DATA", tmp_path)
    make_sheet.main()
    sheet = pd.read_csv(tmp_path / "to_label.csv")
    assert not SCORE_COLS & set(sheet.columns)
    assert SCORE_COLS <= set(pd.read_csv(tmp_path / "to_label.scores.csv").columns)


def test_blinding_an_old_sheet_then_relabeling_gives_the_same_scores(tmp_path, monkeypatch):
    old = _old_sheet()
    old.to_csv(tmp_path / "old.csv", index=False)
    out = tmp_path / "relabel"
    make_sheet.blind(tmp_path / "old.csv", out)
    sheet = pd.read_csv(out / "to_label.csv", dtype=str)
    assert not SCORE_COLS & set(sheet.columns)
    assert sheet["label"].isna().all()
    # Put the old labels back by row_id, as a relabeler would.
    sheet["label"] = old["label"].astype(str).to_numpy()[sheet["row_id"].astype(int)]
    sheet.to_csv(out / "to_label.csv", index=False)

    monkeypatch.setattr(score_crux, "DATA", out)
    score_crux.main()
    blind_result = pd.read_json(out / "crux_result.json", typ="series")
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    old.to_csv(tmp_path / "to_label.csv", index=False)
    score_crux.main()
    old_result = pd.read_json(tmp_path / "crux_result.json", typ="series")
    for name in ("mean_logprob", "min_logprob", "p_true"):
        assert blind_result["per_signal"][name]["auroc"] == old_result["per_signal"][name]["auroc"]


def test_scores_from_another_run_are_refused(tmp_path, monkeypatch):
    _old_sheet().to_csv(tmp_path / "old.csv", index=False)
    make_sheet.blind(tmp_path / "old.csv", tmp_path)
    scores = pd.read_csv(tmp_path / "to_label.scores.csv")
    scores.loc[2, "object"] = "something else"
    scores.to_csv(tmp_path / "to_label.scores.csv", index=False)
    sheet = pd.read_csv(tmp_path / "to_label.csv")
    sheet["label"] = 1
    sheet.loc[0, "label"] = 0
    sheet.to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="does not match the sheet: `object` differs on row_id"):
        score_crux.main()


def test_blind_refuses_to_overwrite_labels(tmp_path):
    (tmp_path / "to_label.csv").write_text("label,subject\n1,x\n")
    _old_sheet().to_csv(tmp_path / "old.csv", index=False)
    with pytest.raises(SystemExit):
        make_sheet.blind(tmp_path / "old.csv", tmp_path)


def test_colab_writes_the_same_blind_layout(tmp_path):
    rows = [{"subject": "A", "relation": "r", "object": "x", "conf_mean": 0.9,
             "conf_min": 0.8, "p_true": 0.95, "passage_id": "p1", "title": "T",
             "passage_text": "t"}]
    colab.write_blind(rows, str(tmp_path / "to_label.csv"))
    ours_sheet, ours_scores = make_sheet.split_sheet(pd.DataFrame(rows))
    assert list(pd.read_csv(tmp_path / "to_label.csv").columns) == list(ours_sheet.columns)
    assert list(pd.read_csv(tmp_path / "to_label.scores.csv").columns) == list(ours_scores.columns)


def test_scores_with_other_passage_ids_are_refused(tmp_path, monkeypatch):
    _old_sheet().to_csv(tmp_path / "old.csv", index=False)
    make_sheet.blind(tmp_path / "old.csv", tmp_path)
    scores = pd.read_csv(tmp_path / "to_label.scores.csv")
    scores.loc[0, "passage_id"] = "other-run"
    scores.to_csv(tmp_path / "to_label.scores.csv", index=False)
    sheet = pd.read_csv(tmp_path / "to_label.csv")
    sheet["label"] = [1, 1, 0, 0, 1, 0]
    sheet.to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="`passage_id` differs on row_id \\[0\\]"):
        score_crux.main()


def test_manifest_hashes_the_scores_file_of_a_blind_sheet(tmp_path, monkeypatch):
    import hashlib
    import json
    _old_sheet().to_csv(tmp_path / "old.csv", index=False)
    make_sheet.blind(tmp_path / "old.csv", tmp_path)
    sheet = pd.read_csv(tmp_path / "to_label.csv")
    sheet["label"] = [1, 1, 0, 0, 1, 0]
    sheet.to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    score_crux.main()
    m = json.loads((tmp_path / "crux_result.json").read_text())["manifest"]
    sidecar = (tmp_path / "to_label.scores.csv").read_bytes()
    assert m["scores_sha256"] == hashlib.sha256(sidecar).hexdigest()


def test_blind_keeps_triple_text_exactly(tmp_path):
    old = _old_sheet()
    old["object"] = ["NA", "001", "z", "w", "v", "u"]
    old.to_csv(tmp_path / "old.csv", index=False)
    make_sheet.blind(tmp_path / "old.csv", tmp_path / "out")
    sheet = pd.read_csv(tmp_path / "out" / "to_label.csv", dtype=str, keep_default_na=False)
    assert sheet["object"].tolist()[:2] == ["NA", "001"]


def test_colab_second_out_in_same_folder_keeps_first_scores(tmp_path):
    row = {"subject": "A", "relation": "r", "object": "x", "conf_mean": 0.9,
           "conf_min": 0.8, "p_true": 0.95, "passage_id": "p1", "title": "T",
           "passage_text": "t"}
    colab.write_blind([row], str(tmp_path / "to_label.csv"))
    first = (tmp_path / "to_label.scores.csv").read_text()
    colab.write_blind([{**row, "p_true": 0.1}], str(tmp_path / "second.csv"))
    assert (tmp_path / "to_label.scores.csv").read_text() == first
    assert (tmp_path / "second.scores.csv").exists()


def test_colab_writes_empty_tables_when_nothing_parsed(tmp_path):
    colab.write_blind([], str(tmp_path / "to_label.csv"))
    assert list(pd.read_csv(tmp_path / "to_label.csv").columns)[:2] == ["row_id", "label"]


def test_moving_a_labeled_sheet_alone_does_not_lose_its_scores(tmp_path):
    _old_sheet().to_csv(tmp_path / "old.csv", index=False)
    make_sheet.blind(tmp_path / "old.csv", tmp_path)
    (tmp_path / "to_label.csv").rename(tmp_path / "run1.csv")
    before = (tmp_path / "to_label.scores.csv").read_text()
    with pytest.raises(SystemExit, match="exists without its sheet"):
        make_sheet.blind(tmp_path / "old.csv", tmp_path)
    assert (tmp_path / "to_label.scores.csv").read_text() == before


def test_mismatch_message_shows_both_values(tmp_path, monkeypatch):
    _old_sheet().to_csv(tmp_path / "old.csv", index=False)
    make_sheet.blind(tmp_path / "old.csv", tmp_path)
    sheet = pd.read_csv(tmp_path / "to_label.csv")
    sheet["label"] = [1, 1, 0, 0, 1, 0]
    sheet.loc[1, "object"] = "7-Feb-16"
    sheet.to_csv(tmp_path / "to_label.csv", index=False)
    monkeypatch.setattr(score_crux, "DATA", tmp_path)
    with pytest.raises(SystemExit, match="sheet '7-Feb-16', scores 'y'"):
        score_crux.main()
