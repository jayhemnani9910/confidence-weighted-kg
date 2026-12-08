import math

import pytest

from src.confidence import align_span_logprobs, confidence, mean_logprob, min_logprob


def test_mean_and_min():
    lps = [-0.1, -0.3, -2.0]
    assert mean_logprob(lps) == pytest.approx(-0.8)
    assert min_logprob(lps) == -2.0
    assert confidence(lps, "mean") == pytest.approx(math.exp(-0.8))
    assert confidence(lps, "min") == pytest.approx(math.exp(-2.0))


def test_empty_is_zero_confidence():
    assert confidence([], "mean") == 0.0
    assert mean_logprob([]) == float("-inf")


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        confidence([-0.1], "median")


def test_align_picks_tokens_covering_target_from_cursor():
    toks = ["A", "\t", "r", "\n", "A", "\t", "r", "\n"]
    lps = [-1.0, -1.0, -1.0, -1.0, -2.0, -2.0, -2.0, -2.0]
    assert align_span_logprobs(toks, lps, "A\tr") == [-1.0, -1.0, -1.0]
    assert align_span_logprobs(toks, lps, "A\tr", search_from_char=4) == [-2.0, -2.0, -2.0]
    assert align_span_logprobs(toks, lps, "missing") is None
