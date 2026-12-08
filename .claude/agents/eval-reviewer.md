---
name: eval-reviewer
description: Review a change to metrics, labeling or experiment scripts for evaluation mistakes (leakage, small-sample claims, wrong gate logic).
tools: Read, Grep, Glob, Bash
model: sonnet
---
Read the diff and `src/metrics.py`. Check:
- AUROC/ECE/Brier/AURC math: label direction (1 = correct), ties, clipping, NaN on one class.
- Claims made from small samples without a confidence interval.
- Bootstraps and CV folds that split a passage's triples (they must group by passage_id).
- A "winner" picked and then tested on the same labels without saying so.
- Threshold or calibration fitted on the same rows it is scored on (leakage).
- Gate verdicts in `crux_report` still match SPEC.md (>=0.70 GO, 0.60-0.70 MARGINAL).
- Any code path that could overwrite `data/to_label.csv` (hand labels).
- `src/` changes that `experiments/colab_phase0.py` must mirror.
Report each issue as `file:line`, what is wrong, a concrete failing input.
