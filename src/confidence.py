"""Turn per-token logprobs into a single confidence score for an extracted triple.

The unit we work with is a list of token log-probabilities (natural log) for the
tokens that make up one triple's generated text. Every public scorer returns a
confidence in [0, 1] so the downstream metrics and graph weights are uniform.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence


def mean_logprob(logprobs: Sequence[float]) -> float:
    """Length-normalized sequence log-likelihood (geometric mean in log space)."""
    if not logprobs:
        return float("-inf")
    return sum(logprobs) / len(logprobs)


def min_logprob(logprobs: Sequence[float]) -> float:
    """Worst single token. A span is only as reliable as its weakest token."""
    if not logprobs:
        return float("-inf")
    return min(logprobs)


def seq_logprob(logprobs: Sequence[float]) -> float:
    """Raw sum of token logprobs. Biased toward shorter spans; use only to rank
    spans of equal length."""
    return sum(logprobs)


def perplexity(logprobs: Sequence[float]) -> float:
    """exp(-mean_logprob). Lower is more confident. Reported for interpretability."""
    return math.exp(-mean_logprob(logprobs))


def confidence(logprobs: Sequence[float], method: str = "mean") -> float:
    """Confidence in [0, 1] derived from token logprobs.

    method="mean": exp(mean_logprob), the geometric-mean token probability.
    method="min":  exp(min_logprob), the lowest token probability in the span.
    """
    if not logprobs:
        return 0.0
    if method == "mean":
        return min(1.0, math.exp(mean_logprob(logprobs)))
    if method == "min":
        return min(1.0, math.exp(min_logprob(logprobs)))
    raise ValueError(f"unknown confidence method: {method!r}")


def align_span_logprobs(
    token_texts: Sequence[str],
    token_logprobs: Sequence[float],
    target: str,
    search_from_char: int = 0,
) -> Optional[list[float]]:
    """Return the logprobs of the tokens that cover ``target`` in the generation.

    The model emits one generation (e.g. a JSON list of triples) as a stream of
    tokens. To score a single triple we need the logprobs of just the tokens that
    spell out that triple's text. We rebuild the full string from the token
    pieces, locate ``target`` as a substring, and collect every token whose
    character span overlaps the match.

    Returns None if the target cannot be located (caller should count the miss).
    ``search_from_char`` lets the caller scan left-to-right so repeated triples
    map to distinct, non-overlapping spans.
    """
    if not token_texts or not target:
        return None

    # Cumulative character offset at the start of each token.
    starts: list[int] = []
    pos = 0
    for piece in token_texts:
        starts.append(pos)
        pos += len(piece)
    full = "".join(token_texts)

    idx = full.find(target, search_from_char)
    if idx < 0:
        # Whitespace-insensitive fallback: collapse runs of spaces and retry.
        squashed_full = " ".join(full.split())
        squashed_target = " ".join(target.split())
        jdx = squashed_full.find(squashed_target)
        if jdx < 0:
            return None
        # Map back approximately by re-searching the first non-space token.
        anchor = squashed_target.split(" ")[0]
        idx = full.find(anchor, search_from_char)
        if idx < 0:
            return None
        target = full[idx : idx + len(target)]

    start_char = idx
    end_char = idx + len(target)

    out: list[float] = []
    for i, piece in enumerate(token_texts):
        tok_start = starts[i]
        tok_end = tok_start + len(piece)
        if tok_end > start_char and tok_start < end_char:
            out.append(token_logprobs[i])
    return out or None
