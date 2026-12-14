# Typed decisions from any instruct model

`praecise_runtime::decide` answers a batch of typed questions about a piece of text without
generating any text. Each question's options are listed in the prompt under single-token letter
labels; the prompt is run to the position where a reply would begin, the logits of the label tokens
are read in the same forward pass, and a softmax over them is the option distribution. Nothing is
sampled and nothing is parsed.

It is a library. A node or harness puts it behind whatever transport it uses.

## Status

Built, tested with a deterministic toy backend, and measured on three real models (below). The
measurements are on our own 152 hand-written questions (`evals/decide/`), not on a published
benchmark, and were run on a shared CPU host. No vendor figure is repeated here.

## What it reuses

- `decision_types`: `Question`, `QuestionKind` (`choice`, `score`, `noul`), `Answer`, the softmax and
  the confidence formulas. These were in `decision` (the dedicated decision-model path, bundled
  llama.cpp only) and now sit in a module with no backend dependency; `decision` re-exports them.
- `ModelBackend`: two optional methods, `tokenize_plain` and `token_logits` (default: not
  supported, `Ok(None)`). `LlamaCppBackend` implements both.
- The prefix store (`prefix_store::prefill_cached`) for the shared state, or the backend's own
  `save_prefix` / `restore_prefix` / `prefill_suffix` when no store is given.
- `attestation::Digest32` and its hashing convention (SHA-256, a domain string first, variable parts
  length-prefixed) for the decision digest.

## Request and response

The shape follows the System One API of Jev (`POST /v1/systemone`), from its public documentation:
`state`, `model`, and `questions` keyed by id, each with a `type` and `instructions`; `choice` takes
`criteria` as a map of option to description, `score` takes `criteria` as 2 to 10 ordered level
descriptions, `noul` takes optional `criteria` for `true` and `false`. Answers are keyed by the same
ids with `choice` / `score` / `noul`, `probabilities` and `confidence`, and `usage`.
Sources: <https://docs.typesafe.ai>, <https://docs.typesafe.ai/primitives/choice.md>,
`/primitives/score.md`, `/primitives/noul.md`. The pages do not show a complete raw request; the
field names above are the ones they describe. The JSON object of a choice has no order, so parsed
options are taken in key order.

Differences, on purpose: `box` questions and images are refused with a typed error
(`RequestError::UnsupportedType`); each answer also carries the option `orders` it was averaged over
and a `decision_digest`; `usage.input_tokens` is what this engine processed (the shared prefix once
plus each prompt's own part), with `reused_tokens` for what a saved prefix or the store supplied,
and `output_tokens` is always 0. `confidence` uses the formulas the engine already had for decision
models; they are not Jev's published definition.

```rust
let request = DecideRequest::parse(json)?;
let response = decide(&mut backend, &request, &DecideConfig::deterministic(), Some((&mut store, &ns)))?;
```

Malformed requests return `RequestError` (unknown type, missing `type`, a score with fewer than 2 or
more than 10 levels, an empty choice, more than 26 options, empty state, a bad order, a
temperature that is not positive). A backend that cannot tokenize plain text or return logits gives
`DecideError::Unsupported`; a letter that is more than one token in the model's vocabulary gives
`DecideError::LabelToken`.

## Readout

Prompt: a system line, then the state, then `Question: ...`, the options as `A. key: description`,
and an instruction to answer with the letter. Score levels are `level N: description`; noul is
`No` / `Yes`. The logits of `A`, `B`, ... at the first reply position are taken for the options of
that question only (a softmax restricted to the options, not over the whole vocabulary), divided by
`temperature` (default 1.0, above 1 flattens). The label tokens are the letters tokenized as plain
text, so the model's chat template and its tokenizer decide whether that is one token.

## Position bias and rotation

Models prefer some letters regardless of what they name. Each question is asked under several
option orders and the per-order log-probabilities are averaged per option and renormalized (a normalized geometric mean, as the AnyJev report averages over the cyclic rotations of the option list). `OrderPolicy`:

- `Cyclic(k)` (default `Cyclic(4)`): `k` evenly spaced cyclic rotations, at most one per option; with
  as many as there are options every option is listed at every position once.
- `Fixed`: one pass in the given order.
- `Explicit`: your own permutations.

`seed` only picks where the cyclic rotations start (`seed % options`). Cost is one forward pass per
order, but the passes share the prefilled state.

Not implemented from the AnyJev report: dividing out a label prior estimated from unlabelled inputs,
and the stopping rule that reads fewer than all rotations. Both are candidates once the first
measurements say they matter.

## Shared state

All prompts of a request begin with the system line and the state. The longest common token prefix
is prefilled once; each question and order prefills only its remaining tokens. With a
`PrefixStore` the prefix is also kept across requests under a `Namespace`. A backend with no save
and restore prefills each prompt whole: same answers, slower. Questions are not packed into one
batch of sequences: the backend trait exposes one sequence per prefill, so the passes run one after
another on a single sequence.

### The state kept in place

Without a store, the shared prefix is saved once after its prefill and restored for every question:
a copy out of the context and a copy back each time. `DecideConfig::prefix_in_place` (default
`false`) keeps it in the sequence. After a question, only that question's own tokens are dropped
(`ModelBackend::trim_to`, which for llama.cpp removes the sequence's cells from the shared length
on) and the next question is appended to the state where it lies. Nothing is saved or restored, and
no staging sequence is needed. A backend that cannot trim falls back to save and restore. With a
`PrefixStore` the setting is not used: the store's own lookup and checkpoints apply.

`usage.reused_tokens` counts the prompt tokens that were not processed again, on either path.
`usage.in_place_tokens` is the part of them that was read where it lay; it is left out of the JSON
when 0, so a response without the setting is byte for byte what it was.

The two paths process the same tokens in the same order, so the answers are expected to match. On
the toy backend the test checks that they are equal, digests included. On a real model the
evaluation compares the `decision_digest` of every answer between the two paths and reports how
many are equal (`one_request_state_in_place` in the output of `decide_eval`). No figure from a real
model is published for this path yet; run the evaluation on the model you deploy before turning it
on. Equal digests mean equal probabilities to the digest's rounding
(6 decimals by default), not bit-equal logits.

It is off by default for one reason: a decision that must replay exactly has to run the way it
first ran. Turn it on for a deployment as a whole, not per request.

## Determinism and the digest

Given a backend that returns the same logits for the same tokens, the answer is a pure function of
the request and `DecideConfig`: orders come from the config, nothing is sampled. The tests check
this against the toy backend only. Whether a real backend is bit-stable across runs, batch shapes
and machines is the property `docs/attestation.md` is about, and is not measured here.

`decision_digest` is SHA-256 under the domain `praecise/decide/decision/v1` over: the weights
identity (`ModelBackend::model_digest`), the state hash (its own domain), the system text, the
question (id, kind, instructions, each option's key and description), the option orders used, the
temperature bits, the rounding decimals and the final probabilities rounded to
`digest_decimals` (default 6) as integers. Variable parts are length-prefixed. Any change to
those changes the digest; float noise below the rounding does not, unless it straddles a rounding
boundary. `DecideConfig::deterministic()` requires a weights identity and fails with
`NoModelDigest` otherwise.

## Measured on Gemma 4 (CPU, 5 Dec 2026)

Set: `evals/decide/decide-eval-v1.json`, 152 questions we wrote (80 choice, 48 yes/no, 24 score).
Models: Gemma 4 E2B, E4B and 12B instruct, Q4_K_M GGUF (sha256 equal to the Hugging Face file id).
Host: server3, CPU only, 8 threads, shared with other work (load average about 15), so times are
pessimistic and noisy; compare ratios within one model, not absolute speeds. Each question is one
request, temperature 1.0, context 2048. E2B and E4B ran all 152 questions. 12B ran 51 (every third
group of five questions on one message), because a full run was estimated at over 10 hours here;
51 questions give a standard error of about 4 points near 90 percent, so its numbers are loose.

Accuracy (percent) of the option readout with one fixed order (`fixed_1`), two rotations (`rot_2`),
every rotation (`rot_all`), and generate-and-parse (same prompt, greedy, up to 16 tokens, first
capital letter is the answer):

| model | fixed_1 | rot_2 | rot_all | generate+parse |
|---|---|---|---|---|
| E2B (152) | 86.8 | 82.9 | 83.6 | 87.5 |
| E4B (152) | 92.8 | 92.8 | 94.1 | 92.8 |
| 12B (51) | 90.2 | 94.1 | 96.1 | 96.1 |

- Readout against generate-and-parse: on E2B and E4B the fixed-order readout is within one question
  or equal, with one forward pass and no generated tokens. On 12B it is lower (90.2 against 96.1).
- Order flip rate (share of questions whose argmax changes when the option list is reversed),
  fixed order to all rotations: E2B 13.2 to 3.9, E4B 6.6 to 2.0, 12B 11.8 to 0.0. Rotation lowers
  flips on every model. Its effect on accuracy is not uniform: E2B fell (yes/no 81.2 to 70.8),
  E4B and 12B rose. On 152 questions the E2B and E4B differences are 1 to 6 questions.
- Calibration (ECE, 10 bins), fixed order to all rotations: E2B 0.109 to 0.136 (worse), E4B 0.060
  to 0.041, 12B 0.085 to 0.032. Nearly all answers sit in the top bin (confidence above 0.9),
  where `rot_all` accuracy is 0.89 (E2B), 0.97 (E4B), 0.98 (12B) against mean confidence of 0.99
  or more: all three are over-confident there.
- Cost: all rotations cost about 2.5x per decision (E2B 0.87 to 2.18 s, E4B 2.81 to 6.97 s, 12B
  13.05 to 30.04 s), because every pass prefills its own prompt; only the system line and the state
  are shared inside a question.
- Shared state: asking the five questions on one message as one request, against five separate
  requests, with one pass per question, was about 1.6x faster (E2B 1.11 to 1.78 decisions/s, E4B
  0.34 to 0.54, 12B 0.08 to 0.13; input tokens 9624 to 5880 on E2B and E4B). With all rotations the
  gain is 4 to 8 percent, because the rotated passes dominate. The argmax was identical either way.
- 12B readout position (hypothesis, untested): 12B replies begin with an empty thought channel
  before the letter, which E2B and E4B did not produce. The readout takes the letter logits at the
  first reply position, which on 12B is where the model opens that channel, not where it writes
  the letter. That would explain the gap to generate-and-parse and why rotation closes it. We have
  not tested it; the follow-up is to append the closed empty channel to the prompt and read after it.
- Not tried: Gemma 4 31B and 26B-A4B. Not measured: GPU speed, other model families, other
  question sets, the effect of `temperature`, digest stability across runs.

Reproduce with `praecise-runtime/examples/decide_eval.rs`; the set and its notes are in
`evals/decide/`.

One test is ignored and needs a small instruct GGUF:
`PRAECISE_TEST_DECIDE_MODEL=<path> cargo test -p praecise-runtime --features bundled-llama --release decide_reads_option -- --ignored`.

## Sources

- AnyJev: <https://arxiv.org/abs/2610.00831>
- Strands Decider: <https://github.com/strands-labs/strands-decider>
- Jev System One API: <https://docs.typesafe.ai>

## Real GPU model, Spark (5 Dec 2026): not measured

The decide evaluation was attempted on Inkling 2 Mini IQ4_NL on a GB10 Spark with `decide_eval --gpu --stride 4` and stopped at the first question: `decide` shares the state prefix between options with `save_prefix`/`restore_prefix`, and llama.cpp refuses to export the sequence state of this model ("a model with recurrent layers and sliding-window attention cannot be exported from a context with a KV stream per sequence"). The same error stops the prefix store (see `prefix-reuse.md`). No accuracy, flip or timing numbers exist for a GPU model, so the CPU Gemma 4 numbers have no GPU counterpart yet. Next step: export on a unified-KV context, or a model with plain attention.

## Real GPU model, Spark, plain attention (5 Dec 2026)

Hardware: GB10 DGX Spark (driver 580.178.04, CUDA 13.0), llama.cpp b88457d, all layers on the GPU, 8 threads, run under `systemd-run --scope -p MemoryMax=11G`. Ergo (ds4) was running on the same GPU with no connections and 0 percent utilisation before the run; timings may be affected. Model: Qwen3 4B Instruct 2507 Q4_K_M (unsloth, revision `a06e946b`, sha256 equals the Hugging Face lfs oid). Set: `decide_eval --gpu --stride 4`, 38 questions (every fourth group of the 152: 20 choice, 12 yes/no, 6 score), one question per request, temperature 1.0, no store. `decide` works on this model (the state export that stopped Inkling succeeds). Raw data: `evals/spark-measure/decide-qwen3-4b.json`. 38 questions give a standard error of about 5 points; one question is 2.6 points.

| method | acc % | choice (20) | yes/no (12) | score (6) | flip % | ECE | s/decision | decisions/s |
|---|---|---|---|---|---|---|---|---|
| fixed_1 | 86.8 | 95.0 | 75.0 | 83.3 | 5.3 | 0.131 | 0.082 | 12.2 |
| rot_2 | 86.8 | 90.0 | 83.3 | 83.3 | 0.0 | 0.131 | 0.110 | 9.1 |
| rot_all | 86.8 | 90.0 | 83.3 | 83.3 | 0.0 | 0.131 | 0.184 | 5.4 |
| generate+parse | 86.8 | - | - | - | 5.3 | - | 0.066 | 15.1 |

Generate-and-parse: greedy, 2.7 generated tokens per decision, 0 unparsed replies. Accuracy is identical for all four methods (33 of 38). Rotation removes the order flips (5.3 to 0.0) and moves one question from choice to yes/no; on the position-sensitive pairs gold-first accuracy is 100 percent with a fixed order and 75 percent with rotation, gold-last 0 percent in all. Nearly every answer is in the top confidence bin (mean confidence 0.9999 against accuracy 0.868), so the model is over-confident, as the Gemma 4 CPU models were. Cost of all rotations: 2.2x the fixed order.

Shared state (15 questions on 5 messages): one request per message against separate requests, fixed order: 20.5 against 11.1 decisions/s (input tokens 1998 to 1254, 930 reused), same argmax everywhere; all rotations 5.8 against 5.2 decisions/s. Against the Gemma 4 CPU numbers (server3, loaded, 8 threads) the GPU is about 34 times faster per decision in fixed order than E4B (0.082 s against 2.81 s) at comparable accuracy (E4B 92.8 on 152 questions; different model and subset, not a like-for-like comparison).

## Calibration, abstain and the option-subset ensemble

`decide_calibration` (new module, pure functions) and two opt-in settings on `DecideConfig`.

- Calibrated confidence. Temperature scaling is the existing `DecideConfig::temperature`. `fit_temperature(samples)` fits it: one scalar minimising the negative log-likelihood of the right option on a held-out split (golden-section search over `[0.05, 20]`). It never changes the arg-max, so accuracy is unchanged; only the confidence moves. Each answer now carries `top_probability`, the probability of the answer given at the configured temperature (for yes/no the larger of the two). `ece` computes the expected calibration error over equal-width bins; `split_even_odd` gives the two halves for a fit-on-one, score-on-the-other check. The example's own bin code predates the module and still reports the raw `ece_10_bins`.
- Abstain or escalate. `DecideConfig::abstain_below: Option<f64>`: an answer whose `top_probability` is under it has `abstain: true`. The caller escalates to a larger model or a person. Default off.
- Option-subset ensemble (opt-in, in the style of the Self-Ensemble paper, whose figures were not reproduced here). `DecideConfig::subset_ensemble = Some(SubsetEnsemble { rounds, subset_size })` replaces the order policy for choice questions with more options than `subset_size`: each prompt lists a random subset (deterministic in `seed` and the question id; the first `ceil(n / size)` subsets cover every option), and an option's log-probability is averaged over the subsets that held it. `orders` in the answer then lists the subsets. It costs one prompt per subset. Whether it improves accuracy was not measured here; only its mechanics are tested.

Tests use the toy backend and synthetic logits: ECE known values, an over-sharp synthetic model whose ECE falls by more than half on the held-out half after the fit, an under-confident one fitting `T < 1`, abstaining raising accuracy on the kept answers, subset coverage and determinism, the abstain flag on a flat versus a clear question.

### Measured: ECE before and after (CPU, 5 Dec 2026)

Gemma 4 E2B-it Q4_K_M, CPU only (8 threads, nice 10), `decide_eval` on all 152 questions of `evals/decide/decide-eval-v1.json`. Two-fold: temperature fitted on the even items and scored on the odd items, then the reverse; ECE (10 bins) pooled over the scored halves. Accuracy is identical before and after, as it must be.

| method | accuracy | ECE before (T = 1) | ECE after | fitted T (two folds) |
|---|---|---|---|---|
| fixed order | 0.868 | 0.109 | 0.034 | 2.75, 2.83 |
| 2 rotations | 0.829 | 0.147 | 0.044 | 3.03, 2.99 |
| all rotations | 0.836 | 0.136 | 0.039 | 3.04, 2.80 |

The model is over-confident at T = 1 and a temperature near 3 removes most of the gap on these items. One model, one set of 152 questions written by one author, two folds: the numbers show the mechanism works here, not what it will do on another model or other questions. The abstain threshold and the subset ensemble were not run on the model.
