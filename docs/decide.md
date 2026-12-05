# Typed decisions from any instruct model

`praecise_runtime::decide` answers a batch of typed questions about a piece of text without
generating any text. Each question's options are listed in the prompt under single-token letter
labels; the prompt is run to the position where a reply would begin, the logits of the label tokens
are read in the same forward pass, and a softmax over them is the option distribution. Nothing is
sampled and nothing is parsed.

It is a library. A node or harness puts it behind whatever transport it uses.

## Status

Built and tested with a deterministic toy backend (logits a function of the prompt text). **Nothing
here has been measured on a real model.** The accuracy of these probabilities on any real model, how
well they are calibrated, and the throughput are all unmeasured. No vendor figure is repeated here.
[What to measure](#to-measure-on-the-spark) lists the first measurements.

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

## To measure on the Spark

1. Decision accuracy on a small labelled set (a few hundred items across choice, score and noul),
   against a plain generate-and-parse baseline on the same model and prompts.
2. Decisions per second with shared-state batching, against the same questions asked one at a time
   with a cold prefill, and the prefill saved by the shared prefix.
3. Order-flip rate (the share of questions whose argmax changes under a different option order)
   with `Fixed` and with `Cyclic` rotations, and accuracy under each.
4. Calibration of the averaged probabilities (reliability, expected calibration error), and the
   effect of `temperature`.
5. Whether one-token letter labels hold for the models in use, and digest stability across runs.

One test is ignored and needs a small instruct GGUF:
`PRAECISE_TEST_DECIDE_MODEL=<path> cargo test -p praecise-runtime --features bundled-llama --release decide_reads_option -- --ignored`.

## Sources

- AnyJev: <https://arxiv.org/abs/2610.00831>
- Strands Decider: <https://github.com/strands-labs/strands-decider>
- Jev System One API: <https://docs.typesafe.ai>
