# Praecise runtime

Use this crate for generation, batching, typed decisions, embedding and
speech synthesis. Run the commands below from the workspace root with the
[submodules initialized](../README.md#run-on-apple-silicon). Model-backed
tests need absolute paths because Cargo runs tests from the crate directory.

## Select the features the application needs

| Feature | Use |
|---|---|
| Default | Scheduling policy, catalogue and other backend-independent code |
| `bundled-llama` | GGUF model loading and decoder APIs |
| `metal` or `cuda` | Bundled inference on Apple silicon or NVIDIA |
| `mtmd` | Media inputs, projectors and the speech API |
| `image-gen` | [Diffusion pipelines](../praecise-diffusion/README.md) with the selected ggml backend |
| `ds4-metal` or `ds4-cuda` | [Separate ds4 backend](../docs/ds4-backend.md) |

```sh
cargo build --locked --release -p praecise-runtime --features metal,mtmd,image-gen
cargo test --locked --release -p praecise-runtime --features metal,mtmd,image-gen --lib
```

For NVIDIA use `cuda,mtmd,image-gen` and a compatible CUDA toolkit. A
consumer that pins Git dependencies must update its own revision and lockfile
to pick up new engine commits. Keep related Praecise crates on one revision.
Run `cargo tree -d` in the consumer to check for duplicate dependencies.

## Measure before setting concurrency

Set `GGUF` to a dense decoder with a chat template. For split GGUF weights
use the first shard and keep its siblings in the same directory.

```sh
cargo build --locked --release -p praecise-runtime --features metal --example decode_sweep
printf 'Continue the numbered sequence with a new number on every line through 100.\n' > target/prompt.txt
seq 1 12 >> target/prompt.txt
target/release/examples/decode_sweep "$GGUF" gpu 8192 4 32 6 300 0 < target/prompt.txt > target/sweep.json
```

This small sweep allows up to four slots, uses 32 decode steps and sets a
300 ms mean latency target. The 8,192 MiB admission budget must cover all
shards and headroom. It does not cap process memory. Check the sampled
weight devices, valid attempts, latency and chosen concurrency. Compare
with `cpu` on the same weights and prompt. See the [sweep protocol](../docs/frontier-acceleration.md#tune-decode-under-a-latency-budget)
for limits and interpretation.

## Verify the workload

```sh
PRAECISE_TEST_KV_MODEL="$GGUF" PRAECISE_TEST_GPU_LAYERS=99 cargo test --locked --release \
  -p praecise-runtime --features metal --test embed_packed -- --ignored --nocapture
PRAECISE_TEST_DECIDE_MODEL="$INSTRUCT_GGUF" cargo test --locked --release \
  -p praecise-runtime --features metal --lib \
  llama_backend::tests::decide_reads_option_probabilities_from_a_real_model -- --ignored --exact
```

- [Text embeddings](src/embed.rs) pack up to eight independent decoder
  sequences by default. Use `embed_batched` with a limit of one to obtain
  serial references. Use `embed_media` with the matched projector for media.
- [Speech synthesis](src/speech.rs) exposes `synthesize` and `speak_reply`.
  [Talker parity](tests/omni_speech_parity.rs) needs talker weights, projector
  and reference waveforms. For transcription see [ONNX](../praecise-onnx/README.md).
- [Stage tests](../docs/distributed-experts.md#layer-parallelism) cover
  supported layer splits. Use the [expert workers](../praecise-moe/README.md)
  when the unit of placement is a routed expert.
