# Rehab notes

Written by `project-rehab` on 2026-08-28 because the repo had no REHAB.md.
The run command below was taken from the README's step 5. Correct this file if
it is wrong and later runs will use your version.

## Safe run command
```
python3 experiments/30_score_crux.py
```
CPU only. No network, no GPU, no model download. Reads the hand-labeled
`data/to_label.csv` and scores the Phase 0 go/no-go gate.

## What success looks like
Exits 0. Prints a 3-row table (mean_logprob, min_logprob, p_true) with AUROC,
ECE, Brier and AURC columns, then a best signal line and a VERDICT line.
On the hand labels in `data/to_label.csv` (gitignored; committed copy in `labels/phase0_v1.csv`):
178 labeled triples, correct rate 0.89, best signal `p_true` at AUROC
0.856, verdict "GO". Writes `data/crux_result.json` with those same numbers.

## Test command
`python3 -m pytest -q` from the repo root (CPU only, about a second). The
self-test at the bottom of `src/extract.py` still runs with `python3 -m src.extract`.

## Do not run
- `experiments/10_run_extraction_gpu.py` - needs a GPU and downloads a 4.5GB
  model from HuggingFace.
- `experiments/colab_phase0.py` - needs CUDA and downloads a 3B model. Written
  for Colab or Kaggle, not this machine.
- `experiments/00_prepare_sample.py` - streams the SQuAD validation split from
  HuggingFace over the network. It has a bundled fallback, but it tries the
  network first.
- `experiments/20_make_labeling_sheet.py` - overwrites `data/to_label.csv`,
  which is where the 178 hand labels live. It needs `data/triples_raw.jsonl`
  from the GPU step, so today it would fail before writing, but do not risk it.

## Needs credentials
None. Nothing in this project uses an API key. The GPU steps need a CUDA
machine and HuggingFace network access, so they cannot be checked here.

## Known broken, leave alone
Nothing declared.
