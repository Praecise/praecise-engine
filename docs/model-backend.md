# One trait for every backend, one budget for the node

Status: the trait, two implementations and the budget manager are in. Nothing
here has been measured on hardware; the tests use a fake backend and need no
model weights.

## The trait

`praecise_runtime::model_backend::ModelBackend` is how the engine drives a
linked runtime:

- `needs(spec)` and `load(spec, budget)`: what the model needs from the node,
  and loading it into the share it was granted.
- `load_stage(spec, budget, range)`: a layer range as a stage that works on
  hidden states, or `None` where the backend has no stages.
- `prefill(seq, tokens, cancel)`, `decode(&[(seq, token)])`, `sample(seq, ..)`:
  a backend holds `capabilities().max_sequences` sequences; a decode step feeds
  one token to each listed sequence.
- `encode_chat`, `is_stop`, `token_bytes`, `position`, `stats`.

Implementations: ds4 (`ds4::native::NativeCore`, one sequence, stages through
`Ds4Stage`) and llama.cpp (`llama_backend::LlamaCppBackend`, feature
`bundled-llama`). `ds4::Ds4Engine` is written against the trait; the former
`Ds4Core` trait is gone. `FakeBackend` stands in for tests.

`BatchEngine` (llama.cpp continuous batching) keeps its own scheduler and still
calls llama.cpp directly; moving it onto the trait belongs with the batching
work, not here. ONNX, diffusion and speech have their own request shapes
(tensors, denoising steps, audio frames) that this token-oriented trait does
not describe; they are not behind it.

## The budget

A backend declares `MemoryNeeds` (resident weights, KV, headroom, minimum expert
cache). `praecise_host::BudgetManager` is the node's ledger and the only place
the split is computed: it holds the resident weights, KV and headroom first,
gives a backend that has an expert cache everything that remains (whole MiB),
gives one without exactly what it needs, and refuses a share below the needs
plus the minimum cache with `Error::OverBudget`. `grant(model_id, needs, cap)`
reserves the share on the node and returns the `BackendBudget` the backend is
loaded with. `BudgetManager` also implements `Budget`, so `Engines` admit
models against the same ledger.

ds4's `--gpu-vram` is `BackendBudget::total_bytes()` of the grant. For the Ergo
case (resident 39.5 GiB, headroom 4 GiB, minimum cache 4 GiB) an 80 GiB node
gives a 36.5 GiB cache and `--gpu-vram` 80 GiB, the numbers `plan_memory` gave;
a test compares the manager with a verbatim copy of `plan_memory` across the
edge budgets.

The llama.cpp headroom (1 GiB) is an estimate, not a measurement, and KV is
accounted inside it until it is measured.

## The prefix store

`praecise_runtime::prefix_store::PrefixStore` keeps the backend state of prompt
prefixes on disk so a repeated prefix (a system prompt, a document, the head of
a conversation) is restored instead of prefilled. It sits beside
`prefix_cache`, which decides what a resident slot can rewind to; the store is
for state that outlives the slot and the process. Status: built and tested on
`FakeBackend`; hit rate and time saved are not measured on any real model.

The backend contract is four optional `ModelBackend` methods, all defaulting to
"not supported":

- `model_digest()`: SHA-256 identity of the weights. `None` bypasses the store.
- `save_prefix(seq, tokens)`: the state of a sequence that holds exactly
  `tokens`, as an encoded `kv_migration::KvBlob` (model fingerprint, tokens,
  SHA-256 over the file, the runtime's own payload).
- `restore_prefix(seq, blob)`: replace the sequence with the blob; returns the
  tokens it covers. A corrupt blob, other weights or a layout that does not fit
  are `PrefixError::Blob`.
- `prefill_suffix(seq, tokens, cancel)`: continue after a restore.
- `tokenize_plain(text)` and `token_logits(seq, tokens)`: plain-text tokens and the raw logits of chosen tokens at the current position, for the decision readout (docs/decide.md). Default: not supported.

`prefill_cached(store, backend, seq, scope, tokens, stable_hint, cancel)` is the
one entry point. Hit: restore the longest stored prefix, prefill the rest. Miss:
prefill in pieces and store the state at the block boundary at or below
`stable_hint` (the repeating head of the prompt) and at the longest block
boundary. A backend that cannot save or restore, or a restore that fails,
prefills the whole prompt as without the store.

Key: SHA-256 of (model digest, backend name, scope, hash chain of the token
prefix over blocks of 256 tokens, prefix length). A prompt always keeps one
token to prefill, so its last token's logits exist. A hit is used only after
the file digest, the model fingerprint, position 0 and an exact token
comparison with the prompt all pass; a failure deletes the entry and the lookup
falls back to a shorter prefix, then to a cold prefill. A changed model digest
is therefore a different key and a corrupted blob a miss, never a wrong hit.

Scope and privacy: the caller passes a `prefix_cache::Namespace` (the opaque
isolation key, one per account or tenant). It is part of the key, so entries
are never shared across scopes; callers that pass the same scope share, and
`Namespace::of(None)` is one shared scope. Blobs are not encrypted at rest; put
the directory on an encrypted volume where that matters.

Budget: `BudgetManager::prefix_budget(disk_bytes, staging_bytes)` returns the
`PrefixBudget` and reserves `staging_bytes` of node memory under the id
`prefix-cache`; that is the memory one restore reads a blob into and the largest
entry the store accepts. The disk cap is enforced on every write by evicting
least recently used entries (the order survives a restart through file times);
an entry over either limit is not stored.

Backends:

- llama.cpp (`LlamaCppBackend::with_prefix_support(fingerprint, scratch)`):
  wraps `kv_migration::SequenceExport` and `SequenceImport`, the KV-transfer
  path, so no new snapshot format. It needs one context sequence id kept free
  for staging (load with `max_sequences` one above the sequences served) and the
  weights' fingerprint from the host. Without the call it is unsupported.
- ds4 (`NativeCore::with_model_fingerprint(fingerprint)`): wraps ds4's own
  session payload (`ds4_session_save_payload` and `ds4_session_load_payload`,
  bound in `ds4-sys`, written through an anonymous file) in the same blob, and
  continues with ds4's sync, which reuses the restored checkpoint. It compiles
  and is lint-clean with the `ds4` feature; it has not been run, because no
  model was loaded. Layer stages would keep one snapshot per stage keyed by the
  chain digest (`ds4_session_save_layer_payload` exists); that is not built.
