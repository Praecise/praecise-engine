# Layer stages

A stage is a layer range of one model on one node. A chain of stages on several
nodes runs the model, each stage passing the hidden state to the next.

This page covers `ModelBackend::load_stage`. The separate llama.cpp
`pipeline` module has its own graph allowlist and [two-host placement
planner](distributed-experts.md#layer-parallelism). The expert worker protocol
splits FFNs inside a block. It has a separate memory budget and transport.

## Design

- `StageRunner` takes the hidden states of a token chunk and returns the hidden
  states after its layers. The first stage also embeds tokens; the last also
  applies the output head and returns logits.
- `ModelBackend::load_stage(spec, budget, range)` opens a stage, or returns
  `None` where the backend has none. Only ds4 has stages
  (`Ds4Stage`, see [ds4-backend.md](ds4-backend.md)).
- Hidden state travels as f32 (32 KB per token per hop for Ergo). bf16
  transport was tried and failed the strict tolerance (max abs 2.69 against rms
  4.03), so it is not used.
- KV stays on the stage that owns the layers.

## Measured (one DGX Spark, Ergo)

- Stages of layers 10:11, 0:1 (with embedding) and 62:63 (with head) are
  bit-exact against the full model; top-5 logits identical.
- Two stage processes (layers 10:11 and 12:13) chained over iroh in a separate
  stage crate: output bit-exact against the full model. Per-hop
  overhead about 20 ms for a 61-row chunk (61 x 32 KB, about 1.95 MB), measured
  between two processes on one machine, so not a WAN figure.
- Decode 8.3 ms per layer with all experts resident.

## Not built yet

- Registration of the stage protocol in the node, and receipts that carry the
  chain digest.
- A chain across machines. The measurements above are two processes on one
  machine.
- Direct stage-to-stage forwarding and job-queue hookup.
- Any WAN measurement.
