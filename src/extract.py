"""Extract (subject, relation, object) triples from a passage with a local LLM,
attaching a confidence score to each triple from the model's own token logprobs.

The vLLM dependency is imported lazily inside ``load_llm`` / ``run_extraction`` so
that the parsing and scoring logic (``parse_and_score``) can be unit-tested on a
CPU box with no GPU and no vLLM installed.

Confidence signals captured for the Phase 0 comparison:
- conf_mean : exp(mean token logprob) over the triple's generated tokens
- conf_min  : exp(min token logprob) over the triple's generated tokens
- p_true    : P("Yes") from a follow-up "is this correct?" prompt (Kadavath et al.)
- verbalized: the model's self-reported 0-100 rating, rescaled to [0, 1]
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict
from typing import Optional, Sequence

from src.confidence import align_span_logprobs, confidence

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"

EXTRACTION_SYSTEM = (
    "You extract factual knowledge-graph triples from a passage. "
    "Output one triple per line as: subject<TAB>relation<TAB>object. "
    "Use a literal tab between the three fields. Keep entities short and literal "
    "to the passage. Output only triples, no commentary, no numbering."
)

EXTRACTION_USER = "Passage:\n{passage}\n\nTriples:"

PTRUE_SYSTEM = (
    "You judge whether a single knowledge-graph triple is correct according to a "
    "passage. Answer with exactly one word: Yes or No."
)
PTRUE_USER = (
    "Passage:\n{passage}\n\nTriple: {subject} | {relation} | {object}\n"
    "Is this triple correct according to the passage? Answer Yes or No:"
)


@dataclass
class Triple:
    subject: str
    relation: str
    object: str
    conf_mean: Optional[float] = None
    conf_min: Optional[float] = None
    p_true: Optional[float] = None
    verbalized: Optional[float] = None
    passage_id: Optional[str] = None
    raw_line: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _is_table_chrome(fields: Sequence[str]) -> bool:
    """A table header ("subject relation object") or divider ("---") line, not a
    triple. Same check in colab_phase0.py."""
    low = [f.lower() for f in fields]
    return low == ["subject", "relation", "object"] or all(set(f) <= set("-:") for f in fields)


def parse_and_score(
    token_texts: Sequence[str],
    token_logprobs: Sequence[float],
    passage_id: Optional[str] = None,
) -> list[Triple]:
    """Turn a token-by-token generation into scored triples.

    ``token_texts`` and ``token_logprobs`` are the decoded piece and chosen-token
    logprob at each generated position (the alignment of vLLM output, see
    ``run_extraction``). We split the reconstructed text into lines, parse each
    ``subject<TAB>relation<TAB>object`` line, and score the triple by the logprobs
    of the tokens that spell out that line.
    """
    full = "".join(token_texts)
    triples: list[Triple] = []
    cursor = 0  # char offset, so repeated lines map to distinct token spans
    for line in full.splitlines(keepends=True):
        # Drop a leading list marker ("- ", "* ", "1. ", "2) "), as colab_phase0.py does.
        bare = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line.strip())
        line_len = len(line)
        if not bare or "\t" not in bare:
            cursor += line_len
            continue
        parts = [p.strip() for p in bare.split("\t")]
        if len(parts) < 3 or not all(parts[:3]) or _is_table_chrome(parts[:3]):
            cursor += line_len
            continue
        subject, relation, obj = parts[0], parts[1], parts[2]
        span_lps = align_span_logprobs(token_texts, token_logprobs, bare, cursor)
        cursor += line_len
        if not span_lps:
            continue
        triples.append(
            Triple(
                subject=subject,
                relation=relation,
                object=obj,
                conf_mean=confidence(span_lps, "mean"),
                conf_min=confidence(span_lps, "min"),
                passage_id=passage_id,
                raw_line=bare,
            )
        )
    return triples


def _chosen_token_stream(vllm_output) -> tuple[list[str], list[float]]:
    """Pull the decoded piece and chosen-token logprob at each generated step
    from one vLLM CompletionOutput."""
    token_texts: list[str] = []
    token_logprobs: list[float] = []
    for tok_id, lp_dict in zip(vllm_output.token_ids, vllm_output.logprobs):
        entry = lp_dict[tok_id]
        token_texts.append(entry.decoded_token)
        token_logprobs.append(entry.logprob)
    return token_texts, token_logprobs


def load_llm(model: str = DEFAULT_MODEL, max_model_len: int = 4096):
    """Construct a vLLM engine sized for a T4 (fp16, tight KV cache)."""
    from vllm import LLM  # lazy: only needed on the GPU runtime

    return LLM(
        model=model,
        dtype="float16",
        gpu_memory_utilization=0.90,
        max_model_len=max_model_len,
        enforce_eager=True,
    )


def _chat(llm, system: str, user: str, max_tokens: int, logprobs: int):
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=logprobs)
    return llm.generate([prompt], params)[0].outputs[0]


def run_extraction(llm, passages: list[dict],
                   generations: Optional[list[dict]] = None) -> list[Triple]:
    """passages: [{"id": str, "text": str}, ...] -> scored triples (mean/min only).

    Pass a list as ``generations`` to also collect each raw token stream
    ({"passage_id", "pieces", "logprobs"}), so other span scorings can be tried
    later without a GPU rerun."""
    out: list[Triple] = []
    for p in passages:
        gen = _chat(llm, EXTRACTION_SYSTEM, EXTRACTION_USER.format(passage=p["text"]),
                    max_tokens=512, logprobs=1)
        texts, lps = _chosen_token_stream(gen)
        if generations is not None:
            generations.append({"passage_id": p.get("id"), "pieces": texts, "logprobs": lps})
        out.extend(parse_and_score(texts, lps, passage_id=p.get("id")))
    return out


def add_ptrue(llm, triples: list[Triple], passages_by_id: dict[str, str]) -> None:
    """Fill in the p_true signal for each triple via a Yes/No follow-up prompt."""
    yes_tokens = {"Yes", " Yes", "yes", " yes", "YES"}
    for t in triples:
        passage = passages_by_id.get(t.passage_id, "")
        gen = _chat(
            llm, PTRUE_SYSTEM,
            PTRUE_USER.format(passage=passage, subject=t.subject,
                              relation=t.relation, object=t.object),
            max_tokens=1, logprobs=20,
        )
        # "Yes" and " Yes" are different tokens; P(yes) is their total mass.
        # Same as colab_phase0.py, which produced the labeled data.
        t.p_true = sum(math.exp(entry.logprob) for entry in gen.logprobs[0].values()
                       if entry.decoded_token in yes_tokens)


if __name__ == "__main__":
    # CPU self-test of the parser/scorer with a synthetic token stream.
    toks = ["Obama", "\t", "born in", "\t", "Hawaii", "\n",
            "Obama", "\t", "spouse", "\t", "Michelle", "\n"]
    lps = [-0.05, -0.01, -0.10, -0.01, -0.04, -0.01,
           -0.05, -0.01, -2.50, -0.01, -3.00, -0.01]
    parsed = parse_and_score(toks, lps, passage_id="demo")
    for tr in parsed:
        print(f"{tr.subject:8s} {tr.relation:10s} {tr.object:10s} "
              f"conf_mean={tr.conf_mean:.3f} conf_min={tr.conf_min:.3f}")
    assert len(parsed) == 2
    assert parsed[0].conf_mean > parsed[1].conf_mean  # confident vs uncertain triple
    print("OK: parsed 2 triples, confident one outranks the uncertain one")
