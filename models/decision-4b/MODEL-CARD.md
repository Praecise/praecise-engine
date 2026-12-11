# Model card: Praecise Decision fine-tune, decision-4b v1 (UNRELEASED: missed its pre-registered bar)

**What it is.** A `LoRA` adapter (rank 16, alpha 32, on attention q, k, v and output) trained with Praecise Train
(`praecise-runtime/examples/decide_train.rs`) so an open 4B instruct model answers Praecise Decision's typed
questions in the exact prompt `decide` builds: the loss is only the one letter token of the right option, and
every draw lists the options in a seeded random order. Merged GGUF: `praecise-decision-4b-v1.gguf`
(sha256 3a717e5f...1919f), adapter sha256 068cd538...3de38b. Kept on our build disk; not served, not published.

**Base and licence.** Qwen3-4B-Instruct-2507, Q4_K_M GGUF, sha256 3605803b...7e597 (Apache-2.0). Training data
and licences: `DATA-LICENCES.md` (CLINC150 CC BY 3.0, BANKING77 CC BY 4.0, CommonsenseQA MIT, a set written
for this job). 4,272 items, 0 overlaps with the test set (8-word check).

**Run.** 600 steps x 8 examples (1.1 passes), AdamW lr 2e-4, gradient clip 1.0, seed 1211, one GB10 (DGX
Spark) GPU, 27 min, run in a capped unit (8 CPUs, 24 GB). One configuration, chosen before training; no
tuning against the test set. Loss (mean of 50 steps) 0.636 -> 0.225.

**Evaluation** (152 hand-written questions, `evals/decide/decide-eval-v1.json`, same `decide_eval --gpu` run
for both; Wilson 95 % intervals):

| Method | Base | Fine-tuned |
|---|---|---|
| generate-and-parse (B0) | 82.9 % [76.1, 88.1] | 90.8 % [85.1, 94.4] |
| fixed order | 82.9 % | 90.8 % |
| all rotations, Decide's method (B1) | 86.2 % [79.8, 90.8] | 90.1 % [84.4, 93.9] |
| order flips (rot_all) | 3.3 % | 1.3 % |
| ECE after temperature fit (two-fold) | 0.108 | 0.042 |
| Brier (rot_all) | 0.280 | 0.167 |

Paired, rot_all: 9 items only the fine-tune gets right, 3 only the base: exact McNemar one-sided p = 0.073.
By kind (correct of n): choice 73 -> 75 of 80, yes/no 39 -> 42 of 48, score 19 -> 20 of 24.

**Bars (models/BARS.md, committed c5945df before training).** MISSED 1 (+3.9 points over B1 but p = 0.073, not
< 0.05). MISSED 2 (90.1 % against the 96.1 % needed; Decide's published 94.1 % was measured on a different
open 4B model on CPU). MET 3 and 4. **Verdict: misses its bar; unreleased, no public claim.**

**Limits.** 152 items, one author, English; a 4-point gain is inside the noise. The base differs from the
model behind Decide's published 94.1 %, so this does not show the fine-tune beats Decide's best figure. Not
tested on non-English text or on questions outside these product-support, review, guard and quiz domains.

**Intended use, if a later version meets the bar.** Typed decisions through Praecise Engine's `decide` with
the same prompt; not for open-ended generation.
