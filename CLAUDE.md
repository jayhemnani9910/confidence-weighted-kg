# confidence-weighted-kg

Research experiment: does a local LLM's token logprob, captured while it extracts a
knowledge-graph triple, predict whether the triple is correct? Only Phase 0 (the
go/no-go AUROC gate) is built. Design and later phases: `SPEC.md`. Solo project.

## Commands (verified)
- Setup: `uv venv .venv && uv pip install -r requirements.txt`
- Tests: `.venv/bin/python -m pytest -q` (CPU, a few seconds)
- Self-test (no GPU): `.venv/bin/python -m src.extract` -> "OK: parsed 2 triples"
- Label in the browser: `.venv/bin/python experiments/25_label_sheet.py SHEET`
  (127.0.0.1:8765, keys 1/0, saves every key; only the label column changes)
- Score the gate: `.venv/bin/python experiments/30_score_crux.py [SHEET]`
  needs `data/to_label.csv` (hand labels, gitignored; committed copy: `labels/phase0_v1.csv`)
- Lint: `uvx ruff check .` (about 20 hits, all style rules like UP045 `Optional`;
  the project keeps `typing.Optional`, leave them)
- Types: `uvx pyright --pythonpath .venv/bin/python src experiments`
- Do not run here: `10_run_extraction_gpu.py`, `colab_phase0.py` (GPU + model
  download), `00_prepare_sample.py` (network).

## Layout
- `src/confidence.py` logprobs -> [0,1] confidence, token-span alignment
- `src/metrics.py` AUROC, ECE, Brier, AURC, `crux_report` gate
- `src/extract.py` vLLM extraction (tab-separated triples) + P(True)
- `experiments/NN_*.py` pipeline steps in order 00, 10, 20, 25 (labeling page), 30
- `experiments/colab_phase0.py` self-contained HF transformers version (pipe-separated,
  Qwen2.5-3B). This is what produced the current labeled data, not `src/extract.py`.
- `tests/` pytest: metrics, confidence, parser, colab parity, scoring script
- `data/` generated and hand-labeled files, gitignored

## Conventions
- Every confidence signal is a float in [0,1]; metrics take (confidences, labels).
- GPU-only imports (vllm, torch, transformers) are lazy, inside functions.
- Scripts find the repo with `Path(__file__).resolve().parents[1]`.
- Plain prose docstrings, no type-checker strictness.

## Gotchas
- Labeling sheets are blind: `to_label.csv` has no scores, `to_label.scores.csv` next to it
  does, joined by `row_id` in 30_score_crux.py. Old all-in-one sheets still score.
- `data/to_label.csv` holds hand labels. Never overwrite it. Step 20 and
  `colab_phase0.py` both refuse to write over a sheet that has labels.
- Current labels: 178 rows, 20 negatives, all passages from one SQuAD article
  (Super Bowl 50). Treat AUROC numbers as small-sample. The next run needs ~50
  incorrect rows: ~100-120 passages, at most 3 per article (SQuAD dev has 48).
- `data/run2/` is that run (2026-12-09, Colab T4, Qwen2.5-3B): 699 triples, 119
  passages, 40 articles, blind sheet, 74 incorrect. Labeled by an LLM judge, not
  a human (`data/run2/LABELS.md`); say so wherever its numbers are quoted.
- Triples from one passage are not independent. Intervals and CV folds in
  `src/metrics.py` take `groups` (passage ids); keep passing them.
- GPU steps also save raw token streams (`data/generations.jsonl`,
  `to_label.generations.jsonl`), so new span scorings can run on CPU.
- `colab_phase0.py` duplicates the parser and confidence math (it must run as one
  uploaded file). A fix in `src/` must be mirrored there by hand;
  `tests/test_colab_parity.py` fails when they drift.

After a change that alters how to run it, the layout, or behaviour, update this file,
.claude/agents/ and README in the same commit.
