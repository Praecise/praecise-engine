# Pre-registered bars (written 11 Dec 2026, before any training run)

These bars were committed before the first training step of either model. A model that misses any
bar stays unreleased: its numbers are reported here and nowhere else, and no public claim is made.
Intervals are 95 percent: Wilson for single accuracies, exact McNemar (paired, one-sided) or a paired
bootstrap (10,000 resamples, seed 1211) for differences.

## 1. Praecise Decision fine-tune (`decision-4b`)

Base: Qwen3-4B-Instruct-2507, Q4_K_M GGUF (Apache-2.0), revision a06e946b. Training: `LoRA` with
Praecise Train (`praecise-runtime/examples/decide_train.rs`) on data in `decision-4b/DATA-LICENCES.md`.
Test: the 152 hand-written questions of `evals/decide/decide-eval-v1.json`, never used for training,
tuning or early stopping. Checked before training: no 8-word sequence of any test state or question
appears in the training data.

Measured with the same `decide_eval` run, flags and machine for all arms:
- B0: the base, unfine-tuned, generate-and-parse (the plain use of the base model).
- B1: the base, unfine-tuned, with Decide's current method (`rot_all`).
- FT: the fine-tuned model with `rot_all`.
- P: Decide's published figures, 94.1 % (4B class, 152 items) and 96.1 % (12B, 51 items).

The fine-tune meets its bar only if ALL hold:
1. FT accuracy >= max(B0, B1) + 3.0 points, and exact McNemar FT vs B1 one-sided p < 0.05.
2. FT accuracy >= 96.1 % (>= 146 of 152): at least 2 points above P's 94.1 % and not below P's 96.1 %.
3. No question kind (choice, yes/no, score) loses more than one item against B1.
4. FT order-flip rate (key order vs reversed) is not higher than B1's.

Also run: Praecise Train's ignored real-model test (`praecise-train/tests/real_model.rs`) on the
base GGUF; result recorded as measured (pass/fail, loss curve, served-vs-trained max difference).

## 2. Praecise retrieval embedding (`retrieval`)

Base: Qwen3-Embedding-0.6B f16 GGUF (Apache-2.0), revision 370f27d7. Strong open baseline:
bge-base-en-v1.5 f16 GGUF (MIT), revision 24914efd. Eval: at least 200 queries written for this
project over passages of Praecise's own documentation and site copy, each with judged relevant
passages, split by document so no test passage's document is in the training data.
Metrics: nDCG@10 (primary), Recall@5, MRR@10.

The fine-tune meets its bar only if ALL hold:
1. FT nDCG@10 >= base + 0.030, with the paired-bootstrap 95 % interval of the difference above 0.
2. FT nDCG@10 >= the strong baseline's nDCG@10 (point estimate).
3. FT Recall@5 not below the base's.
A reranker is added only if FT + reranker raises nDCG@10 by >= 0.020 over FT alone with the
paired-bootstrap interval above 0; otherwise no reranker ships.

## 3. Praecise Behaviour

No training. Watch-only stays as it is; measurement only.

## 4. praecise-audio-1

No training and no marketing. Eval design only.
