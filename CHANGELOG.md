# Changelog

## Unreleased

- Added bounded [parallel CLI jobs](praecise-cluster/README.md#parallel-jobs),
  an idle-first queue option, a margin for short requests waiting locally
  and a [repeatable queue benchmark](docs/cluster-results.md#independent-chat-queues).
  Completed stages release their queue reservations immediately.

- Added an optional [gateway interface](docs/site-inference.md) for bounded,
  single-turn chat. Chat workers use GGUF templates and parse the final answer.

- Added [Praecise Cluster](praecise-cluster/README.md) with resident Metal,
  CUDA and CPU workers, admission quotes, explicit remote consent, streaming
  failure records, signed stage receipts and optional container execution.
- Added GGUF KV handoffs, independently resident Wan video stages and a
  [cross-backend benchmark](docs/cluster-results.md).

- Added [Apple silicon and CUDA checks](docs/macos-acceleration.md), a
  [model registration check and measured decode sweep](docs/frontier-acceleration.md)
  and [distributed expert and layer tests](docs/distributed-experts.md).
- Accelerated plain greedy decoding and packed independent decoder embeddings.
  CPU controls now disable offload and split GGUF admission counts all shards.
- Added matching Muse Glimmer 1.5 assistant IDs and opt-in strict ONNX provider
  checks. Reduced forecast input and output copies.
- Reduced transfers for FLUX.2 and Qwen Image edits, grouped FLUX.3 and Wan
  timestep features and reduced guidance allocations across video pipelines.
  Staged LTX-2.5 can encode prompts on the selected accelerator.

## 0.3.0 - 2026-12-14

### Added

- `decide`: `DecideConfig::prefix_in_place` keeps the shared state in the sequence between the
  questions of a request and drops only each question's own tokens, in place of saving the state
  once and restoring it per question. `ModelBackend::trim_to` (optional, implemented for
  llama.cpp) does the dropping; a backend without it falls back to save and restore. Off by
  default. `Usage::in_place_tokens` counts the tokens read where they lay and is left out of the
  JSON when 0.
- `prefix_store`: `save_decision`, `SaveRates`, `PrefixStore::with_save_rates` and
  `unsaved_by_policy`. A checkpoint is written only when the expected hits repay the write; where a
  hit is no faster than recomputing, nothing is written. Without save rates every checkpoint is
  written as before.
- `quote`: `quote(scheduler, offers, plan, now, ttl)` prices a set of typed questions by path
  (`separate`, `grouped`, `grouped_in_place`): queue time, runtime, memory, whether the deadline is
  met, and an expiry. The request carries an identifier and token counts, never text.
  `displacement_ms` and `worth_displacing` price the work a placement would push out.
  [docs/quote.md](docs/quote.md).
- `decide_eval`: an arm with the state kept in place, with its time and the number of decision
  digests equal to the save-and-restore path.

### Fixed

- `decide_eval`: a rate over an empty slice is `null` and every such rate is reported with its
  denominator (`..._n`). It used to divide by at least one and report 0% for a slice with no items.

### Changed
- The typed-decision family is named Praecise Decision on Praecise's pages (praecise.com/models/decision; the old /models/decide address points there). `decide`, `evals/decide/` and `decide_eval` keep their names.

### Fixed

- praecise-train: `grpo_raises_a_verifiable_reward` rewarded a token the seeded test policy
  almost never samples (about 0.4%), so most groups scored 0, had zero advantages and no
  gradient, and the reward could not rise in 30 steps. It now rewards a token the starting
  policy emits with moderate probability.

## 0.2.0 - 2026-12-05

### Changed

- Documentation aligned: the README and the harness README describe the engine as
  a serving engine (backends, memory budget, long context, typed decisions,
  attestation) and the harness as the agent framework, independent of each other.
  The ds4 figures give the measured long-prompt rate (prefill 30-40, decode about
  0.65-1.4 tokens/s, retrieval at 32,768 and 65,536 context) beside the
  short-prompt 4.29 tokens/s.

### Added

- Typed decisions from any instruct model (`decide`): a System One shaped
  request and response (`choice`, `score`, `noul`; `box` refused with a typed
  error), option logits read in one forward pass at the answer position, softmax
  with optional temperature, cyclic option rotation averaged in log space (set by
  `OrderPolicy`), questions about one state sharing one prefill (prefix store or
  the backend's own save and restore), and a per-answer `decision_digest`
  (domain-separated SHA-256, attestation conventions). `ModelBackend` gains
  optional `tokenize_plain` and `token_logits`, implemented for llama.cpp. The
  request, answer and probability types moved from `decision` to
  `decision_types`, which has no backend dependency; `decision` re-exports them.
  Tested with a toy backend, then measured on Gemma 4 E2B, E4B and 12B Q4_K_M
  on 152 own questions (CPU, shared host): rotation lowers the order-flip rate,
  all rotations cost 2.5x, shared state 1.6x; 12B on 51 questions only; 31B and
  26B-A4B not tried. See docs/decide.md.
- Stage attestation (`attestation`): per-stage record (model digest, layer
  range, input and output tensor hashes, backend, hardware label, determinism
  flag), chain digest across stages, `verify_stage` (exact replay compare with
  first differing index and max difference; explicit tolerance opt-in that is
  reported separately from a match; `Incomparable` when determinism is off or
  the replay is not like for like) and a seeded spot-check sampler. Tested
  with fakes only; same-GPU and cross-process determinism on real weights not
  measured. See docs/attestation.md.
- Hardware probe (`praecise_hardware::probe`): usable memory, memory kind,
  SSD sequential and random read, peer link, as one capability record; and
  `praecise_host::fit`, which says per quant whether a model fits, streams
  from SSD or does not fit. Example `probe` prints the record. Built, not
  measured on target devices. See docs/hardware-probe.md.
- Persistent prefix store (`prefix_store`): backend state for prompt prefixes
  kept on disk, keyed by model digest, backend, scope and token-prefix hash at
  block boundaries, longest-prefix lookup, LRU eviction under a disk cap.
  `ModelBackend` gains optional `model_digest`, `save_prefix`, `restore_prefix`
  and `prefill_suffix` (default: unsupported); `LlamaCppBackend::
  with_prefix_support` implements them over the KV-transfer blob and
  `NativeCore::with_model_fingerprint` over ds4's session payload (new
  `ds4-sys` bindings for it).
  `BudgetManager::prefix_budget` reserves the store's staging memory. Entries
  are scoped by the caller's `Namespace`. Tested without weights; not measured
  on hardware. docs/model-backend.md.

### Documentation

- README describes the backend trait, the budget manager, the ds4 backend and
  layer stages, with the feature flags. New: docs/ds4-backend.md,
  docs/stages.md, docs/roadmap.md (the native expert store, planned and not
  measured).

### Changed, read before upgrading

- One backend trait, one budget manager (docs/model-backend.md). `ds4::Ds4Core`
  is replaced by `model_backend::ModelBackend`, which `ds4::Ds4Engine` is now
  generic over (`Ds4Engine<C: ModelBackend<Error = Ds4Error>>`); `eval` is
  `decode(&[(seq, token)])`, `sample` takes `SampleParams`, `position` takes a
  sequence, `capacity` is `capabilities().context_size`. `ds4::Prefill` is
  `model_backend::Prefill`. `ds4::plan_memory` is removed: ds4 declares
  `ds4::ds4_needs`, `praecise_host::BudgetManager::grant` splits the node's
  budget, and `MemoryPlan::from(&BackendBudget)` gives the two ds4 settings
  with the same numbers. `praecise_host::FixedBudget` is now `BudgetManager`.

- `StopReason` is `#[non_exhaustive]` and gains `Preempted`. A match on it
  outside this crate needs a wildcard arm.
- `toploc::Tolerance::default()` accepts an honest CPU run: the mean logit
  delta per step is at most 0.6 (was 0.25; a single top-k logit was measured
  up to 0.505 apart between decode and a verifying prefill), and a commitment
  passes when its passing steps plus up to 2 failing ones
  (`ALLOWED_FAILING_STEPS`, new field `allowed_failing_steps`) reach 90%, and
  more steps pass than fail. Honest runs measured 29 of 33, 23 of 24 and 8 of
  9 steps; under the fraction alone any commitment under ten steps failed on
  one near tie. A serialized tolerance without the new field reads it as 0,
  the earlier rule.
- `BatchLimits` is `#[non_exhaustive]`: build it from `BatchLimits::default()`
  or `BatchLimits::from_env()` and the `with_*` methods.
- C ABI: `PraeciseStopReason::Preempted = 3`. Values 0 to 2 are unchanged; a
  stop reason added later reads as `Eos` (0) until the ABI names it.
- KV blobs are format version 2: a blob written from a context with a KV
  stream per sequence (every batch engine) carries the whole sequence. Version
  1 blobs are still read; a version 1 reader refuses version 2.
- `BatchEngine::submit_tracked` works on any batch engine; exporting a ticket
  still needs one spawned with migration.
- The minimum versions of `cc` (1.10.0) and `encoding_rs` (0.8.42) are those
  of the previous release again; `Cargo.lock` still selects newer releases.
- praecise-onnx and praecise-perception: fetching a prebuilt ONNX Runtime at
  build time is the default feature `download-binaries`. A build that provides
  the runtime through ORT_LIB_LOCATION sets `default-features = false` and
  then builds no download path, no TLS stack and no ring.

### Added
- `model_backend::ModelBackend` (load, prefill, decode, sample, optional stage,
  stats) with ds4 and llama.cpp (`llama_backend::LlamaCppBackend`) behind it,
  `model_backend::fake::FakeBackend` for tests, and
  `praecise_host::BudgetManager::{split, grant}` for the per-backend budget.
  Nothing measured on hardware.
- `praecise-onnx`: Chronos-2 reads covariates whose values are known ahead of time (a holiday, a planned event).
  `ForecastModel::forecast_with_known_future(history, covariates, known_future, config)` and `takes_known_future()`;
  a forecaster that does not read them refuses. A known covariate is carried forward at its last known value over
  the rest of the graph's fixed 672-step window: with the tail masked, both published graphs were measured to
  forecast as though told nothing. Proven on the real exports (`chronos-2-small.onnx` and `chronos-2.onnx`): on a
  switch known to turn on for 16 steps and off for 16, the mean absolute error falls from 19.7 to 0.30 (small) and
  from 20.0 to 0.38 (full).
- `praecise-onnx`: Chronos-2's head is read by its own levels. The full graph (`OpenSTEF/chronos-2-onnx`) answers
  with 21 quantile rows, the small one with 13; the adapter had the small one's table only, so the full graph's rows
  were labelled with the wrong levels and its 0.3 quantile was returned as the point forecast. The table is now
  chosen by the rows the graph answered with, the median is found by its level, and an unknown head is refused.
  **A caller that corrected for this itself (by relabelling a 21-row band) should stop when it takes this version.**
- `praecise-onnx`: a text request to a multimodal ONNX export (EmbeddingGemma 2: one graph for text, image,
  video and audio) now runs. The encoder reads the graph's own declared inputs and feeds an empty `[0, dim]` tensor
  to each media-feature input (`image_features`, `video_features`, `audio_features`). Proven on the real export:
  a text-only call returns 768 dimensions.
  Each such input is read off the graph as declared: element type float32, int64, int32, uint8 or bool, with
  dynamic dimensions zero and static ones as declared (`[num_image_tokens, 512]` becomes `[0, 512]`). Any other
  element type, or an input that is not a tensor, is refused when the model loads, naming the input. A test builds
  a graph with such an input, and another runs the real export when a bundle is present (it is skipped otherwise).

- FLUX 3 Image Klein (`praecise_diffusion::flux3::image::Flux3Image`):
  text-to-image and editing from up to ten references, distilled (flow map,
  16 steps) and base (50 guided steps), from the release's own layout.
  `Flux3Transformer::forward_to` takes a flow map's target time;
  `with_spatial_rope_scale` and the text encoder's `with_padding_position`
  serve its placement. Float8 weights take a scale per row as well as per
  tensor, and NVFP4 weights load (`SafeTensors::dequantize_nvfp4`).

- Session checkpoints from the batch engine: a sequence exports from a KV
  stream of its own to a context of any stream count; a pending export is
  answered when the first sampled token ends the request, and an export of a
  queued ticket waits. A whole-sequence import compares cache layouts first,
  and a refused import leaves the destination as it was.
- `BatchEngine::submit_exporting`: a tracked request with its export in the
  same message, pending from admission, so a conversation checkpoint
  (`max_tokens: 1`) is exported even when its first sampled token ends it
  before a separate `export_sequence` could reach the engine.
- `BatchEngine::spawn_with_limits` and `BatchLimits`: slot count, physical
  batch and checkpoint budget per engine.
- `BatchEngine::score_continuation`: the top-k rows of a fixed continuation in
  one prefill; `toploc::Tolerance` with `compare_step_with` and
  `verify_commitment_with`.
- `BatchEngine::yield_sequence`: the request ends at the next token boundary
  and returns what it has with `StopReason::Preempted`, its commitment covering
  exactly those tokens. A request yielded while still waiting for a slot or
  inside its prompt returns an empty result: no text, no tokens.
- Encoder-decoder models run on the batch engine with one slot.
- A chat template a model names (`chatml`, `llama3`, ...) renders through
  llama.cpp's built-in path.
