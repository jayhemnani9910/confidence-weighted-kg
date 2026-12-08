import math
from types import SimpleNamespace

import pytest

import src.extract as extract
from src.extract import Triple, add_ptrue, parse_and_score


def test_parses_tab_lines_and_skips_junk():
    toks = ["Here are triples:\n", "Obama", "\t", "born in", "\t", "Hawaii", "\n",
            "bad line\n", "Obama", "\t", "spouse", "\t", "Michelle", "\n"]
    lps = [-0.5] + [-0.05] * 6 + [-0.5] + [-0.05, -0.01, -2.5, -0.01, -3.0, -0.01]
    out = parse_and_score(toks, lps, passage_id="p")
    assert [(t.subject, t.relation, t.object) for t in out] == [
        ("Obama", "born in", "Hawaii"), ("Obama", "spouse", "Michelle")]
    assert out[0].conf_mean > out[1].conf_mean
    assert out[0].passage_id == "p"


def test_repeated_line_gets_its_own_span():
    toks = ["A\tb\tc\n", "A\tb\tc\n"]
    out = parse_and_score(toks, [-0.1, -3.0])
    assert [t.conf_mean for t in out] == pytest.approx([math.exp(-0.1), math.exp(-3.0)])


def test_list_markers_are_dropped():
    toks = ["1. ", "Obama", "\t", "born in", "\t", "Hawaii", "\n", "- Curie\tborn in\tWarsaw\n"]
    out = parse_and_score(toks, [-0.5, -0.05, -0.01, -0.1, -0.01, -0.04, -0.01, -0.2])
    assert [t.subject for t in out] == ["Obama", "Curie"]


def test_add_ptrue_sums_yes_variants(monkeypatch):
    def entry(tok, p):
        return SimpleNamespace(decoded_token=tok, logprob=math.log(p))

    gen = SimpleNamespace(logprobs=[{1: entry("Yes", 0.5), 2: entry(" Yes", 0.3),
                                     3: entry("No", 0.2)}])
    monkeypatch.setattr(extract, "_chat", lambda *a, **k: gen)
    t = Triple("a", "b", "c", passage_id="x")
    add_ptrue(None, [t], {"x": "passage"})
    assert t.p_true == pytest.approx(0.8)


def test_run_extraction_collects_raw_generations(monkeypatch):
    pieces = ["A", "\t", "b", "\t", "c", "\n"]
    lps = [-0.1, -0.2, -0.3, -0.2, -0.4, -0.5]
    entries = [{i: SimpleNamespace(decoded_token=t, logprob=lp)}
               for i, (t, lp) in enumerate(zip(pieces, lps))]
    gen = SimpleNamespace(token_ids=list(range(len(pieces))), logprobs=entries)
    monkeypatch.setattr(extract, "_chat", lambda *a, **k: gen)
    gens = []
    out = extract.run_extraction(None, [{"id": "p1", "text": "t"}], gens)
    assert [(t.subject, t.object) for t in out] == [("A", "c")]
    assert gens == [{"passage_id": "p1", "pieces": pieces, "logprobs": lps}]
    assert extract.run_extraction(None, [{"id": "p1", "text": "t"}]) == out
