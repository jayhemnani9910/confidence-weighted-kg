"""Phase 0 extraction on a free GPU (Colab/Kaggle T4), self-contained.

Uses HuggingFace transformers (not vLLM) so it runs on Colab's preinstalled,
working CUDA instead of fighting vLLM's CUDA-version wheels. Model is
Qwen2.5-3B-Instruct in fp16 (~6GB, comfortable on a 16GB T4, no quantization
libraries needed).

In a fresh Colab/Kaggle cell (GPU runtime on). If you just hit a vLLM/CUDA
error, do Runtime -> Factory reset runtime first to get a clean environment:
    !pip install -q -U transformers accelerate datasets pandas
    # upload this file, then:
    !python colab_phase0.py

Produces `to_label.csv` (blind: no model scores shown), `to_label.scores.csv` (joined back
by row_id when scoring) and `to_label.generations.jsonl` (raw token pieces and
logprobs per passage, for scoring other spans later without the GPU). Download all three and send it back for labeling, then score
locally with `experiments/30_score_crux.py`.

The confidence math and parsing mirror src/confidence.py and src/extract.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

EXTRACTION_SYSTEM = (
    "You extract factual knowledge-graph triples from a passage. "
    "Output one triple per line in exactly this format:\n"
    "subject | relation | object\n"
    "Separate the three fields with the pipe character | . Keep entities short and "
    "literal to the passage. Output only triples: no commentary, no numbering, no headers."
)
EXTRACTION_USER = (
    "Example output:\n"
    "Marie Curie | born in | Warsaw\n"
    "Marie Curie | won | Nobel Prize in Physics\n\n"
    "Passage:\n{passage}\n\nTriples:"
)
PTRUE_SYSTEM = (
    "You judge whether a single knowledge-graph triple is correct according to a "
    "passage. Answer with exactly one word: Yes or No."
)
PTRUE_USER = (
    "Passage:\n{passage}\n\nTriple: {subject} | {relation} | {object}\n"
    "Is this triple correct according to the passage? Answer Yes or No:"
)


def align_span_logprobs(token_texts, token_logprobs, target, search_from_char=0):
    if not token_texts or not target:
        return None
    starts, pos = [], 0
    for piece in token_texts:
        starts.append(pos)
        pos += len(piece)
    full = "".join(token_texts)
    idx = full.find(target, search_from_char)
    if idx < 0:
        return None
    start_char, end_char = idx, idx + len(target)
    out = []
    for i, piece in enumerate(token_texts):
        ts = starts[i]
        if ts + len(piece) > start_char and ts < end_char:
            out.append(token_logprobs[i])
    return out or None


def confidence(logprobs, method="mean"):
    if not logprobs:
        return 0.0
    if method == "mean":
        return math.exp(sum(logprobs) / len(logprobs))
    if method == "min":
        return math.exp(min(logprobs))
    raise ValueError(method)


def is_table_chrome(fields):
    """A table header ("subject | relation | object") or divider ("---") line."""
    low = [f.lower() for f in fields]
    return low == ["subject", "relation", "object"] or all(set(f) <= set("-:") for f in fields)


def parse_and_score(token_texts, token_logprobs, passage_id=None):
    full = "".join(token_texts)
    triples, cursor = [], 0
    for line in full.splitlines(keepends=True):
        n = len(line)
        # Drop a leading list marker ("- ", "* ", "1. ", "2) ") if present.
        bare = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line.strip())
        if "|" not in bare:
            cursor += n
            continue
        # Outer pipes are table borders; an empty field inside means a bad line,
        # as in src/extract.py (dropping it would shift the fields).
        parts = [p.strip() for p in bare.strip("|").split("|")]
        if len(parts) < 3 or not all(parts[:3]) or is_table_chrome(parts[:3]):
            cursor += n
            continue
        span = align_span_logprobs(token_texts, token_logprobs, bare, cursor)
        cursor += n
        if not span:
            continue
        triples.append({
            "subject": parts[0], "relation": parts[1], "object": parts[2],
            "conf_mean": confidence(span, "mean"), "conf_min": confidence(span, "min"),
            "p_true": None, "passage_id": passage_id,
        })
    return triples


def incremental_pieces(tok, ids):
    """Per-token string contributions whose concatenation equals the decoded text.
    Robust to byte-level BPE: we decode cumulatively and take the new suffix."""
    pieces, prev = [], ""
    for i in range(len(ids)):
        cur = tok.decode(ids[: i + 1], skip_special_tokens=True)
        if cur.startswith(prev):
            pieces.append(cur[len(prev):])
        else:  # rare non-monotonic case
            pieces.append(tok.decode([ids[i]], skip_special_tokens=True))
        prev = cur
    return pieces


def has_labels(path):
    """True if the CSV at ``path`` exists and any row has a filled `label`, or it
    exists without a `label` column we can find."""
    if not Path(path).exists():
        return False
    # utf-8-sig: Excel's "CSV UTF-8" starts with a BOM that would hide the header.
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if "label" not in (reader.fieldnames or []):
            return True  # cannot tell, so treat it as hand work and refuse
        return any((row.get("label") or "").strip() for row in reader)


def write_blind(rows, out):
    """Blind sheet at ``out`` (no scores, so they cannot sway the labels) and
    its scores beside it (to_label.csv -> to_label.scores.csv, so another --out in
    the same folder never touches them). Same layout as 20_make_labeling_sheet.py."""
    import pandas as pd

    triple = ["subject", "relation", "object"]
    scores_cols = ["row_id", *triple, "passage_id", "conf_mean", "conf_min", "p_true"]
    sheet_cols = ["row_id", "label", *triple, "passage_id", "title", "passage_text"]
    df = pd.DataFrame(rows, columns=sorted(set(scores_cols + sheet_cols)))
    df["row_id"] = range(len(df))
    df["label"] = ""
    scores_out = Path(out).with_suffix(".scores.csv")
    df[scores_cols].to_csv(scores_out, index=False)
    df[sheet_cols].to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out} (blind) and {scores_out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_passages", type=int, default=120,
                    help="~120 passages give ~50 incorrect triples to label")
    ap.add_argument("--per_title", type=int, default=3,
                    help="max passages per Wikipedia article, for domain diversity")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="to_label.csv")
    args = ap.parse_args()
    # Checked before the GPU work, so a labeled sheet is never overwritten.
    if has_labels(args.out):
        raise SystemExit(f"{args.out} already has labels in it. Refusing to overwrite "
                         "hand-applied work. Pass a different --out.")
    if Path(args.out).with_suffix(".scores.csv").exists() and not Path(args.out).exists():
        raise SystemExit(f"{Path(args.out).with_suffix('.scores.csv')} exists without its "
                         "sheet; it may belong to a moved labeled sheet. Pass a different --out.")

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 1. sample passages across many DIFFERENT Wikipedia articles for domain
    #    diversity. SQuAD groups questions by article title and repeats each
    #    context; dedupe by text and cap how many we take per title.
    ds = load_dataset("rajpurkar/squad", split="validation", streaming=True)
    passages, seen, per_title = {}, set(), {}
    for ex in ds:
        ctx = ex["context"].strip()
        title = ex.get("title", "")
        if not ctx or ctx in seen or per_title.get(title, 0) >= args.per_title:
            continue
        seen.add(ctx)
        per_title[title] = per_title.get(title, 0) + 1
        passages[ex["id"]] = (ctx, title)
        if len(passages) >= args.n_passages:
            break
    print(f"{len(passages)} passages across {len(per_title)} articles")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16).to("cuda").eval()

    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0]
                      for w in [" Yes", "Yes", " yes", "yes"]
                      if tok.encode(w, add_special_tokens=False)})
    yes_ids_t = torch.tensor(yes_ids, device="cuda")

    def prompt_enc(system, user):
        # Render the chat template to text, then tokenize explicitly. Returns a
        # BatchEncoding (input_ids + attention_mask) that unpacks into generate().
        text = tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True, tokenize=False)
        return tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")

    # 2. extract triples with logprob confidence
    rows, gens = [], []
    for i, (pid, (text, title)) in enumerate(passages.items()):
        enc = prompt_enc(EXTRACTION_SYSTEM, EXTRACTION_USER.format(passage=text))
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False,
                                  output_scores=True, return_dict_in_generate=True,
                                  pad_token_id=tok.eos_token_id)
        gen_ids = out.sequences[0, enc.input_ids.shape[1]:].tolist()
        scores = model.compute_transition_scores(
            out.sequences, out.scores, normalize_logits=True)[0].tolist()
        texts = incremental_pieces(tok, gen_ids)
        if i == 0:
            print("---- sample raw generation (passage 0) ----")
            print("".join(texts)[:600])
            print("---- end sample ----")
        n = min(len(texts), len(scores))
        gens.append({"passage_id": pid, "pieces": texts[:n], "logprobs": scores[:n]})
        for t in parse_and_score(texts[:n], scores[:n], pid):
            t["passage_text"] = text
            t["title"] = title
            rows.append(t)
    print(f"{len(rows)} triples extracted")

    # 3. P(True) self-evaluation (one forward pass per triple)
    for t in rows:
        enc = prompt_enc(PTRUE_SYSTEM, PTRUE_USER.format(
            passage=t["passage_text"], subject=t["subject"],
            relation=t["relation"], object=t["object"]))
        with torch.no_grad():
            logits = model(**enc).logits[0, -1]
        probs = torch.softmax(logits.float(), dim=-1)
        t["p_true"] = float(probs[yes_ids_t].sum())

    # 4. raw generations first: they matter most when parsing found nothing
    gens_out = str(Path(args.out).with_suffix(".generations.jsonl"))
    with open(gens_out, "w") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")
    print(f"wrote {len(gens)} raw generations -> {gens_out}")
    # 5. the blind labeling sheet and its scores, joined later by row_id
    write_blind(rows, args.out)


if __name__ == "__main__":
    main()
