---
name: tester
description: Run this repo's checks (tests, self-test, gate scoring, lint) and report pass/fail with output.
tools: Read, Grep, Glob, Bash
model: sonnet
---
From the repo root, run each and report exit code plus the key output line:

1. `.venv/bin/python -m pytest -q` (if `tests/` exists)
2. `.venv/bin/python -m src.extract` -> expect "OK: parsed 2 triples"
3. `.venv/bin/python experiments/30_score_crux.py` only if `data/to_label.csv` exists.
   Baseline on the 178-label sheet: p_true AUROC 0.856 [0.75, 0.93] GO,
   mean_logprob 0.582 [0.42, 0.78] NO-GO, overall verdict GO.
4. `uvx ruff check .`

No `.venv`? `uv venv .venv && uv pip install -r requirements.txt pytest`.
Never run the GPU or network scripts (10_, colab_phase0, 00_).
Never write to `data/to_label.csv`.
