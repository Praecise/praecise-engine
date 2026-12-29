# Praecise ONNX models

The shared [session builder](src/session.rs) selects providers for
[forecasting](src/forecast.rs), [speech recognition](src/audio.rs),
[text embeddings](src/text_embedding.rs), [image encoders](src/vision.rs),
[detection](src/detection.rs) and [segmentation](src/segmentation.rs).
For generative speech, use the [runtime speech API](../praecise-runtime/src/speech.rs).

## Validate a provider

From the repository root, run the small static forecast graph on an Apple
host with Core ML available.

```sh
cargo test --locked --release -p praecise-onnx --features coreml --lib
cargo test --locked --release -p praecise-onnx --features coreml \
  --test accelerated_forecast -- --ignored --nocapture
```

On NVIDIA use `--features cuda` with a compatible ONNX Runtime. The
provider plan can put TensorRT ahead of CUDA when available. If no prebuilt
download exists for the target, supply the matching runtime through
`ORT_LIB_LOCATION`. See the [feature list](Cargo.toml) for other devices.

## Initialize the host once

1. Call `session::install` with resolved settings and the host's declared
   GPUs before asking for providers or opening a model.
2. Before the first session, call `session::set_execution_options` if you
   need strict coverage or Core ML fast prediction. Both setup functions
   return false if initialization has already taken place.
3. Call `session::verify_accelerators` and inspect `session::accelerators`.
   Load the intended model and exercise representative shapes. Registration
   alone gives no node placement information.

The [accelerated forecast test](tests/accelerated_forecast.rs) shows the
complete setup. It requires a nonempty provider plan, disables ONNX Runtime
CPU fallback and checks two MatMul/ReLU outputs. A provider can still use
the CPU internally. Core ML fast prediction uses MLProgram with all compute
units available. Profile the device to determine actual GPU or Neural Engine
usage.

## Check the real workload

Use the [model test inventory](../docs/ignored-tests.md) for fixture names.
For TimesFM, Chronos-2 or T0, pin the export, history length, covariates,
horizon and quantiles. Compare forecast errors and latency. For speech,
include a long clip and measure accuracy and real-time factor. For embeddings,
compare dimensions, cosine similarity and retrieval order. Use the same
inputs and separate processes when comparing process-wide provider options.
