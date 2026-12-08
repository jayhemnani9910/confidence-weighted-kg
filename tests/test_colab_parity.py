"""colab_phase0.py copies the parser and confidence math so it can run as one
uploaded file. These tests catch the two copies drifting apart."""

import importlib.util
from pathlib import Path

import pytest

from src.confidence import align_span_logprobs, confidence
from src.extract import parse_and_score

_path = Path(__file__).resolve().parents[1] / "experiments" / "colab_phase0.py"
_spec = importlib.util.spec_from_file_location("colab_phase0", _path)
colab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(colab)

LPS = [-0.05, -0.4, -1.2, -0.01]


@pytest.mark.parametrize("method", ["mean", "min"])
def test_confidence_matches(method):
    assert colab.confidence(LPS, method) == pytest.approx(confidence(LPS, method))


def test_align_matches():
    toks = ["x ", "A", " | ", "b", " | ", "c", "\n"]
    lps = [-1.0, -0.1, -0.2, -0.3, -0.2, -0.4, -0.5]
    for start in (0, 2):
        assert colab.align_span_logprobs(toks, lps, "A | b | c", start) == \
            align_span_logprobs(toks, lps, "A | b | c", start)


def test_parsers_agree_on_the_same_triples():
    # Same content, each in its own separator format.
    tab = ["1. Obama\tborn in\tHawaii\n", "Curie\twon\tNobel\n"]
    pipe = ["1. Obama | born in | Hawaii\n", "Curie | won | Nobel\n"]
    lps = [-0.2, -0.9]
    a = [(t.subject, t.relation, t.object, t.conf_mean, t.conf_min)
         for t in parse_and_score(tab, lps)]
    b = [(t["subject"], t["relation"], t["object"], t["conf_mean"], t["conf_min"])
         for t in colab.parse_and_score(pipe, lps)]
    assert a == b


def test_has_labels_guards_hand_labels(tmp_path):
    sheet = tmp_path / "to_label.csv"
    assert not colab.has_labels(sheet)
    sheet.write_text("label,subject\n,a\n,b\n")
    assert not colab.has_labels(sheet)
    sheet.write_text("label,subject\n,a\n1,b\n")
    assert colab.has_labels(sheet)


def test_main_refuses_before_loading_anything(tmp_path, monkeypatch):
    sheet = tmp_path / "to_label.csv"
    sheet.write_text("label,subject\n0,a\n")
    monkeypatch.setattr("sys.argv", ["colab_phase0.py", "--out", str(sheet)])
    with pytest.raises(SystemExit, match="already has labels"):
        colab.main()
    assert sheet.read_text() == "label,subject\n0,a\n"


def test_both_parsers_skip_table_header_and_divider():
    pipe = ["| Subject | Relation | Object |\n", "| --- | :---: | --- |\n", "A | b | c\n"]
    tab = ["Subject\tRelation\tObject\n", "---\t---\t---\n", "A\tb\tc\n"]
    lps = [-0.1, -0.01, -0.2]
    assert [t["subject"] for t in colab.parse_and_score(pipe, lps)] == ["A"]
    assert [t.subject for t in parse_and_score(tab, lps)] == ["A"]


def test_both_parsers_reject_an_empty_field():
    pipe = ["A | | B | C\n", "| X | y | z |\n"]
    tab = ["A\t\tB\tC\n", "X\ty\tz\n"]
    lps = [-0.1, -0.2]
    assert [t["subject"] for t in colab.parse_and_score(pipe, lps)] == ["X"]
    assert [t.subject for t in parse_and_score(tab, lps)] == ["X"]


def test_has_labels_sees_through_an_excel_bom_and_unknown_files(tmp_path):
    sheet = tmp_path / "to_label.csv"
    sheet.write_bytes("﻿label,subject\n1,x\n".encode())
    assert colab.has_labels(sheet)
    sheet.write_text("something,else\n1,2\n")
    assert colab.has_labels(sheet)
