# Confidence-Weighted Knowledge Graph from Local-LLM Extraction Logprobs

## One line
Use a local open-weight model's token logprobs, captured while it extracts each
knowledge-graph triple, as the confidence weight on that edge; let contradictory
facts coexist as weighted alternatives instead of deleting one; and gate
multi-hop retrieval to abstain when no confident subgraph supports an answer.

## Problem and hypothesis
Standard GraphRAG builds a graph where every edge is a hard assertion,
contradictions get resolved by deletion, and no edge carries the model's own
uncertainty. These systems run on API models that expose nothing about how sure
the model was.

Hypothesis: the token logprobs a local model emits while generating a triple
carry usable information about whether that triple is correct. Propagating them
as edge weights yields better-calibrated multi-hop QA with honest abstention
than binary GraphRAG, at equal retrieval cost.

## Honest novelty (what the prior-art scan found)
Every building block already exists on its own: uncertain knowledge graphs
(UKGE, 2019 on), weighted multi-hop traversal, RAG abstention (SURE-RAG,
PassiveQA), KG-RAG conflict detection (TruthfulRAG, MemGraphRAG), and LLM
logprobs as a factuality signal (Fadeeva et al., 2024). The closest system,
Agents-K1, attaches "calibrated confidence" to edges, but derived from GRPO
training rewards, not inference-time logprobs.

What no single paper closes is the specific conjunction: extraction-time
logprobs as the edge-confidence source, non-destructive soft coexistence of
contradictory facts, and confidence-gated abstention, in one pipeline. A 2024
survey names "LLMs give no reliability information on extracted knowledge" as an
open obstacle; we treat that obstacle as the mechanism.

Consequence for framing: this is not "a new GraphRAG variant" (a reviewer would
say "just run UKGE on the extracted graph"). The defensible contribution is an
empirical finding: extraction logprobs are a better cheap confidence source for
KG edges than the alternatives, and that buys honest abstention on multi-hop QA
at equal cost. The system is the demonstration of that finding.

## Phase 0: the go/no-go crux
Before building the pipeline, test whether the signal exists at all.

1. Extract a few hundred triples from a small document sample.
2. Hand-label each triple correct or incorrect against its source passage.
3. Compute AUROC of each candidate confidence signal against correctness:
   mean-logprob, min-token-logprob, the model's verbalized 0-100 rating, and
   P(True) self-evaluation.

Gate:
- AUROC >= 0.70: signal is real, proceed to the full pipeline.
- 0.60 to 0.70: marginal, proceed with tempered expectations.
- < 0.60: pivot the confidence source (sampling-consistency or P(True)) or
  write up the negative result.

This protects a zero-budget project from funding a large build on a signal that
may not be there.

## Architecture (four stages)
1. Extraction: vLLM serving Qwen2.5-7B-Instruct-AWQ (4-bit, ~4.5GB, fits a free
   T4), structured triple prompt, per-token logprobs via
   `SamplingParams(logprobs=1)`. Edge confidence = mean log-prob over the
   triple's generated tokens; min-token-prob stored as a secondary feature. We
   run our own extraction step rather than nano-graphrag's Ollama path, because
   Ollama logprob support is the weak link.
2. Graph: NetworkX, reusing nano-graphrag extraction prompts and merge logic
   with our weights. Merge repeated edges by max or calibrated average, not sum
   (sum inflates confidence for frequently repeated facts). Contradictory
   (source, target) pairs coexist as separate weighted edges with a conflict
   flag; compute per-node conflict entropy over the soft distribution.
3. Retrieval: seed entities from the question, weighted multi-hop path search,
   path score = product (or min) of edge confidences, rank paths by score. Cap
   nodes visited identically across conditions so "equal retrieval cost" holds.
4. Abstention and reading: if best path score < threshold tau, or node conflict
   entropy is too high, return "insufficient evidence"; otherwise the same local
   model answers from the retrieved subgraph.

## Evaluation
- Primary dataset: MuSiQue-Full dev (4,834 questions, half deliberately
  unanswerable, which makes the abstention test honest). Secondary: a
  500-question HotpotQA distractor sample. Conflict corpus: WikiContradict
  (Wikipedia passages with real, human-annotated contradictions), because
  Wikipedia QA sets have few true conflicts to test conflict entropy on.
- Metrics: EM/F1 and supporting-paragraph F1 (accuracy); ECE plus reliability
  diagram (calibration); confidently-wrong rate at tau in {0.7, 0.8}; risk-
  coverage with AURC (selective answering). On the unanswerable half, abstaining
  counts as correct.
- Baselines: binary edges (weight = 1); binary path existence (abstain when no
  connected path links question to answer, no weights at all); verbalized
  confidence (nano-graphrag's native self-rating, nearly free); our logprob
  weights. Weighted abstention must beat path existence to count.
- Ablations, in priority order: weighted vs binary edges; with vs without
  abstention; soft vs binary conflict handling; logprob vs P(True) vs
  sampling-consistency as the confidence source.
- Equal retrieval cost: same node-visit cap or same retrieved-passage token
  budget across conditions; report mean nodes visited to confirm parity.

## Risks and mitigations
- Logprobs miscalibrated, especially on domain-shifted text: temperature scaling
  on a small in-domain labeled set; P(True)/sampling-consistency as fallback
  sources; OOD recalibration is itself a defensible mini-contribution.
- 7B extraction noisy on a T4: AWQ quantization; Qwen2.5-3B fallback.
- "Crowded neighborhood" reviewer reaction: lead with the comparative
  calibration study and the conflict-entropy abstention signal.
- MuSiQue unanswerables are built by swapping in a distractor paragraph. Triples
  extracted from it are faithful to that paragraph, so extraction confidence
  cannot flag them; abstention gains there may come from path existence alone.
  Mitigation: the path-existence baseline above, and report the conflict
  results on WikiContradict separately.
- Compute: MuSiQue-Full dev is small; the full ablation set is ~50 GPU-hours,
  inside Kaggle's 30/week over two weeks or a Colab Pro weekend.

## Stack (zero budget)
vLLM + Qwen2.5-7B-Instruct-AWQ, NetworkX, scikit-learn + netcal (metrics and
calibration), bge-small for entity dedup, on Kaggle or Colab T4.

## Phased plan
- Phase 0: crux AUROC gate (this is the current focus).
- Phase 1: extraction module (vLLM logprobs to triples + confidence).
- Phase 2: graph construction with weights and soft conflict.
- Phase 3: weighted retrieval and abstention.
- Phase 4: eval harness (metrics + baselines).
- Phase 5: full runs and ablations on MuSiQue-Full.
- Phase 6: write-up, including a negative result if the gate fails.
