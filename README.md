# Confidence-Weighted Knowledge Graph (local-LLM logprobs)

Use a local open-weight model's token logprobs, captured while it extracts each
knowledge-graph triple, as the confidence weight on that edge. Let contradictory
facts coexist as weighted alternatives instead of deleting one, and gate
multi-hop retrieval to abstain when no confident subgraph supports an answer.

See `SPEC.md` for the full design, the honest novelty framing, and the plan.

## Phase 0: does the signal even exist? (current focus)

Before building the pipeline, we check whether the model's extraction logprobs
actually predict whether a triple is correct. The gate (from `SPEC.md`):

- AUROC >= 0.70 -> GO, the signal is real
- 0.60 to 0.70 -> MARGINAL
- < 0.60 -> NO-GO, pivot the confidence source or report the negative result

### Result so far

**Run 2 (2026-12-09, the current result).** Same model and script
(`colab_phase0.py`, Qwen2.5-3B-Instruct on a Colab T4), new sample: 699 triples
from 119 passages across 40 SQuAD articles, blind sheet. 625 correct, 74
incorrect. **Labels are from an LLM judge, not a human**: Claude Opus 5.5 judged
each triple against its passage on the blind sheet, without seeing any score
(rule and raw labels kept in `data/run2/`). A human spot-check of the 0s would
make this stronger.

| signal | AUROC | 95% CI (by passage) | gate |
|---|---|---|---|
| mean token logprob | 0.675 | 0.60 to 0.75 | MARGINAL |
| min token logprob | 0.677 | 0.60 to 0.75 | MARGINAL |
| P(True) | 0.738 | 0.66 to 0.80 | GO |

- The extraction logprobs now carry a real signal (lower bound 0.60) but sit just
  under the 0.70 GO line; P(True) is only slightly better (+0.06, paired CI
  -0.05 to +0.15, includes 0).
- The free "object text appears in the passage" baseline scores 0.500: no signal.
- After Platt scaling, Brier is 0.089 (P(True)) and 0.092 (logprobs) against
  0.095 for always guessing the base rate: small gains.

**Run 1 (first sheet, superseded).** 178 hand-labeled triples, all from one
article (Super Bowl 50), 20 incorrect, labeled with scores visible. P(True)
0.856 [0.75, 0.93], mean logprob 0.582 [0.42, 0.78], min logprob 0.521
[0.38, 0.70]. Run 2's larger, more varied sample pulled P(True) down and the
logprobs up; run 1's gap between them did not hold.

### Run flow

1. CPU, local: build a small passage sample.
   ```
   pip install -r requirements.txt datasets   # without datasets it falls back to 3 bundled passages
   python experiments/00_prepare_sample.py
   ```
2. GPU, Kaggle/Colab T4: extract triples with logprob confidence + P(True).
   ```
   pip install vllm datasets
   python experiments/10_run_extraction_gpu.py
   ```
   (Default model: `Qwen/Qwen2.5-7B-Instruct-AWQ`, ~4.5GB, fits a 16GB T4.)
   Also writes `data/generations.jsonl`: the raw token pieces and logprobs per
   passage, so new span scorings can be tried later on CPU.
3. CPU, local: make the labeling sheet.
   ```
   python experiments/20_make_labeling_sheet.py
   ```
   The sheet `data/to_label.csv` is blind: it shows the triple and passage but
   no model scores, so they cannot sway the labels. The scores go to
   `data/to_label.scores.csv` and are joined back by `row_id` at scoring time; a scores
   file from another run is refused. To relabel an old sheet that showed the
   scores: `python experiments/20_make_labeling_sheet.py --blind OLD.csv OUT_DIR`.
4. Human: label each triple `1` (correct per its passage) or `0` (incorrect)
   until about 50 rows are `0` (about 450 rows at the ~89% correct rate seen so
   far). In the browser, one triple at a time, keys 1 / 0, saved on every key:
   ```
   python experiments/25_label_sheet.py data/to_label.csv   # open http://127.0.0.1:8765
   ```
   Or fill the `label` column in a spreadsheet.
5. CPU, local: score the gate (default sheet `data/to_label.csv`; the result is
   saved as `crux_result.json` next to the sheet).
   ```
   python experiments/30_score_crux.py [SHEET]
   ```

Each signal gets its own gate and a 95% bootstrap interval on its AUROC
(whole passages resampled, since triples from one passage are not independent). The overall verdict uses the best
signal and tells us whether to proceed to Phase 1 (the full graph pipeline).
The table also shows ECE and Brier after Platt scaling fitted out-of-fold, next
to the Brier of always guessing the base rate: a signal that cannot beat that
after calibration carries no usable information.
The best signal is also compared with each other signal by a paired bootstrap,
and the verdict line says which kind of signal it rests on.

## Layout

```
SPEC.md                       full design + plan
src/confidence.py             token logprobs -> [0,1] triple confidence
src/metrics.py                AUROC / ECE / Brier / risk-coverage (AURC) + gate
src/extract.py                vLLM extraction with logprob capture (parser is CPU-testable)
experiments/00_prepare_sample.py   build passage sample (CPU)
experiments/10_run_extraction_gpu.py  extract triples (GPU)
experiments/20_make_labeling_sheet.py  triples -> labeling CSV (CPU)
experiments/30_score_crux.py       labeled CSV -> go/no-go verdict (CPU)
tests/                        pytest suite for the CPU logic
```

The CPU logic is tested without a GPU: `python -m pytest -q`.
