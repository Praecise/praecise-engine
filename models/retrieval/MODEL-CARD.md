# Model card: Praecise retrieval embedding v1 (UNRELEASED: missed its pre-registered bar)

**What it is.** A `LoRA` adapter (rank 16, alpha 32, attention q, k, v, output) on Qwen3-Embedding-0.6B
(Apache-2.0), trained with Praecise Train's `InfoNce` objective (in-batch negatives, temperature 0.05) by
`praecise-runtime/examples/retrieval_model.rs train`: 300 steps x 16 pairs, AdamW lr 1e-4, seed 1211, one GB10
GPU, 15 min. Loss 0.835 -> 0.144. Data and licences: `DATA-LICENCES.md`. Not served, not published.

**Evaluation** (219 queries over 2,440 passages of Praecise's own docs; bootstrap 95 % intervals, 10,000
resamples):

| Model | nDCG@10 | Recall@5 | MRR@10 |
|---|---|---|---|
| Base Qwen3-Embedding-0.6B | 0.780 [0.736, 0.821] | 0.877 | 0.734 |
| Fine-tuned v1 | 0.691 [0.644, 0.739] | 0.804 | 0.633 |
| bge-base-en-v1.5 (strong open baseline) | 0.805 [0.758, 0.848] | 0.872 | 0.780 |

Fine-tuned minus base: -0.089 [-0.131, -0.048]. **All three bars MISSED: the fine-tune made retrieval worse.**
Likely cause: the training queries (section headings and cloze sentences) do not look like the questions people
ask, so the adapter learnt a different task. A reranker was not added: its bar is conditional on the fine-tune.

**Limits.** One judged passage per query (other relevant passages are unjudged, so scores are lower bounds);
queries written by one author who saw the passage; English only; Rivier docs are 80 % of the corpus.

**What would be needed for v2** (not done): training queries that look like real questions, written or collected
with consent over train-split documents, and the same bars, re-registered before the run.
