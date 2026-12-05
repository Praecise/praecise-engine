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
