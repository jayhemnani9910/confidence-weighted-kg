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

### Result so far (first sheet, not yet trusted)

Made with `experiments/colab_phase0.py` (Qwen2.5-3B-Instruct, fp16, HF
transformers), not the vLLM path below. 178 hand-labeled triples from 40
passages, all from one SQuAD article (Super Bowl 50); 158 correct, 20 incorrect.

| signal | AUROC | 95% CI (by passage) |
|---|---|---|
| mean token logprob | 0.582 | 0.42 to 0.78 |
| min token logprob | 0.521 | 0.38 to 0.70 |
| P(True) | 0.856 | 0.75 to 0.93 |

- P(True) beats mean logprob by +0.27 (paired CI +0.04 to +0.44).
- A free baseline, "object text appears in the passage", scores AUROC 0.640
  [0.50, 0.80], above both logprob signals.
- The extraction logprobs are "not shown", not "failed": their intervals still
  reach 0.70. 20 incorrect rows is too few to tell.
- Raw P(True) is badly calibrated (ECE 0.39); after Platt scaling its Brier is
  0.085 against 0.100 for always guessing the base rate. The logprobs, calibrated,
  do no better than that guess.
- The labels were made with the scores visible on the sheet. New sheets are
  blind (step 3).

Next: a larger run across many articles (step 1 now takes ~100 passages, at most
3 per article) aiming for ~50 incorrect rows.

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
