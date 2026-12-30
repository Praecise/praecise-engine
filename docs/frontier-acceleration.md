# Choosing and measuring acceleration

Start with the model, workload, latency target and memory available **after**
other services have loaded. Measure one host first. Use [the Mac guide](macos-acceleration.md)
for hardware, build versions, model hashes and the CUDA source experiment.
Use [distributed inference](distributed-experts.md) for whole jobs, contiguous
layers and routed expert weights. The results here are from 29 December 2026 on
an Apple silicon reference device. All speeds apply to the specific workloads below.
For later Metal and CUDA comparisons, see [cluster results](cluster-results.md)
and the [worker setup guide](../praecise-cluster/README.md).

## Pick an execution path

| Workload | Apple silicon | NVIDIA | Evidence from this run |
|---|---|---|---|
| GGUF text, vision, typed decisions | Metal, `mtmd` for media | CUDA with the same model runtime | MiniCPM5 text, Ministral text, vision and real decision probabilities |
| Dense decoder embeddings | Packed independent sequences on Metal | Same batching code on CUDA | Eleven short inputs checked against serial output |
| Encoder embeddings | GGUF Metal or ONNX Core ML | GGUF CUDA or ONNX TensorRT/CUDA | BGE small GGUF on CPU and Metal |
| Images, video, diffusion and 3D | ggml Metal | ggml CUDA | Attention, linear, sparse convolution and a two-layer video transformer on Metal |
| Time series, ASR, vision encoders, detection and segmentation | ONNX Core ML | ONNX TensorRT then CUDA | Static forecast fixture with ONNX CPU fallback disabled |
| Generative speech and TTS | GGUF audio path with Metal where supported | GGUF audio path with CUDA where supported | Voice selection, mono decoder and audio flush integrated. Full voice checkpoints still need listening and latency tests |
| Routed expert FFNs | Packed wgpu on Metal | wgpu or CUDA worker | One real routed MoE layer across three workers. CUDA 12 and 13 expert builds type-checked |

A Metal build can execute supported graphs locally. CUDA libraries, TensorRT,
NCCL and NVIDIA hardware instructions require a suitable NVIDIA worker. The
[CUDA source experiment](macos-acceleration.md#cuda-source-experiment) covers
one portable kernel. Native NVIDIA execution and speed remain unmeasured here.

## Check a model before allocating it

```sh
git submodule update --init --recursive
python3 scripts/check-model-support.py --frontier
python3 scripts/check-model-support.py --list
python3 scripts/check-model-support.py /path/to/config.json
# Optional, inside a Python virtual environment
python3 -m pip install ./llama-cpp-sys-2/llama.cpp/gguf-py
python3 scripts/check-model-support.py "$GGUF"
```

The check reads the pinned fork offline. It finds 204 graph names, 388 text
converter keys and 133 projector keys. Counts include aliases. A config
checks the text class registration. GGUF inspection reports the recorded
architecture, layer and expert counts and the tensor types in that file.
An unknown class or graph fails the check. The separate projector fields
are informational. Conversion, compatible weights, tokenizer, projector,
device placement and output quality still need their own tests.

| Publisher checkpoint | Source route and validation still needed |
|---|---|
| [MiniCPM5 1B](https://huggingface.co/openbmb/MiniCPM5-1B) and [15B A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | `llama` passed greedy decode and a two-host split on 1B. `minicpm5_moe` has an expert-layer test on 15B. Verify the complete distributed model separately. |
| [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `qwen4exp`. Check the n-gram tables, tokenizer, hybrid state and matched vision projector on real prompts. |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | `muse-glimmer`. The catalogue pairs the base, INT4 and NVFP4 target IDs with their respective DFlash-2 assistants. Use the exact target ID. For [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) select the matching projector and drafter files explicitly. Measure draft acceptance and total verified tokens/s. |
| [Ministral 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512), Mistral 5 [Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | `mistral3` tested on 3B. The two previews use the separate `nemochonk` converter for native params.json and the matching graph. Validate conversion and inference on larger hosts. |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [MiniMax M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) | `kimi-k31`, `deepseek41`, `minimax-m3`. Registration checked. Benchmark sparse attention and expert routing on suitable hardware. |
| [GLM 5.3](https://huggingface.co/zai-org/GLM-5.3) and [Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | Distinct `glm-dsa` and `glm5-next` graphs. Validate their different state layouts independently. |
| Nemotron 3.5 [Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) and [Bolt](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16), [Gemma 4](https://huggingface.co/google/gemma-4-31B-it), [gpt-oss](https://huggingface.co/openai/gpt-oss-20b) | Registered `nemotron_h_moe`, `gemma4` (Bolt and Gemma) and `gpt-oss`. Check hybrid state, quantized formats and peak KV memory per checkpoint. |

## Tune decode under a latency budget

```sh
cargo build --locked --release -p praecise-runtime --features metal --example decode_sweep
printf 'Continue the numbered sequence with a new number on every line through 100.\n' > prompt.txt
seq 1 12 >> prompt.txt
target/release/examples/decode_sweep "$GGUF" gpu 8192 32 32 6 300 0 < prompt.txt > sweep.json
```

The arguments after the file are device (`cpu` or `gpu`), admission budget
in MiB, maximum slots (a power of two through 64), decoded steps, threads,
mean latency limit in ms for those steps and optional physical microbatch
cap. Zero disables either limit. Use `--features cuda` on NVIDIA. The CPU
control disables weight, KQV and operation offload. The placement check
samples one known weight per recognized block and reports coverage. It
rejects an empty sample or placement on the wrong device class. Inspect
a device trace for actual operator coverage.

Use the first shard of a standard numbered GGUF set. Admission counts all
shards plus a 1 GiB allowance. Measure peak usage separately because context,
scratch buffers, auxiliary models and concurrent work can exceed the estimate.
This sweep provisions 1,024 context positions per slot. Begin with fewer slots
on large models.

Each level gets a warmup. The same raw prompt goes into independent slots.
The timed loop includes sampling and synchronization, excluding load, file
hashing, prefill and the initial token. Early termination fails the test.
Every continuation through the chosen level must match the one-slot greedy
reference on that device. The JSON pins the binary, weights, prompt, output
and hardware. Divide `valid_units_per_hour` by 3,600 for aggregate tokens/s.

MiniCPM5 1B Q4_K_M, 39 prompt tokens, 32 timed steps, six threads, 96
continuations per level, 576 matching continuations in one sweep gave the
following results.

| Concurrent slots | Aggregate tokens/s | Mean ms for 32 steps |
|---:|---:|---:|
| 1 | 378 | 85 |
| 2 | 654 | 98 |
| 4 | 1,167 | 110 |
| 8 | 2,153 | 119 |
| **16** | **2,867** | **179** |
| 32 | 2,177 | 470 |

Two sweeps chose 16 slots under 300 ms. The second reached 2,803 tokens/s
there. Capping the physical microbatch at 16 reduced throughput in this
experiment. Leave it at zero until measured. In a separate alternating
four-pair test at four slots, skipping candidate construction for plain
greedy decoding moved median throughput from 1,151.5 to 1,188.7 tokens/s.
Ties, nonfinite values and sampling constraints keep the general sampler.
A separate one-slot CPU/Metal comparison yielded 218/387 tokens/s on
MiniCPM5 and 70/142 on Ministral 3B Q4_K_M with matching greedy digests.

A mixed-prompt batch test peaked at eight among 1, 4, 8 and 16 slots.
Replay real prompt lengths and arrival rates, check time to first token,
p95 latency, memory pressure and quality before applying
`BatchLimits::default().with_max_slots(n)`. No global concurrency is changed.

## Diffusion, image editing and video

```sh
CHECK_VIDEO=1 scripts/check-gpu.sh metal bench
cargo build --locked --release --features metal -p flux2 -p flux3-image -p qwen-image \
  -p ltx2 -p wan-world -p cosmos3
target/release/wan-world --model "$WAN" --plain-frames 17 --width 256 --height 256 \
  --steps 8 --precision q8_0 --seed 42 --prompt "A boat crosses a lake" --out frames.ppm
```

The script uses generated inputs. The last command requires a compatible
local Wan checkpoint and writes a vertical PPM strip. Use the [FLUX and LTX
examples](macos-acceleration.md#build-and-validate) for additional smoke tests.

| Path | Change and scope |
|---|---|
| FLUX.2 Klein and Qwen Image Edit | Keep reference tokens in the host input and update only the target. Read back only generated rows. With one equally sized reference this halves velocity readback bytes. FLUX.2 reuses output buffers. Qwen's per-patch norm-preserving guidance runs in place. |
| [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) and other FLUX.3 streams | Compute timestep features once per run of identical timesteps. In nine trials on 4,096 equal timesteps, median host preparation went from 6,002 to 45 µs. Mixed and signed-zero cases match the original features bit for bit. |
| [Wan2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Requires the single-transformer Diffusers WanPipeline layout, expanded timesteps and 48 latent channels. The two-expert A14B variant still needs a loader and expert switching. Serial guidance reuses one graph and refills its inputs. Only parity tests retain step traces. |
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and LTX-2.3 | Reuse guidance results in place. For a compatible embedded Gemma 4 checkpoint, `--staged --gpu-prompt` uses the selected device for the prompt and releases the encoder before renderer loading. Staged prompt encoding defaults to CPU. Include the optional upsampler in peak measurements. |
| [Cosmos3](https://huggingface.co/nvidia/Cosmos3-Super), Matrix Game | In-place guidance for video and action paths. Matrix Game also shares grouped Wan timestep preparation. Use `wan-world --world` with its checkpoint and a separate Wan model directory. |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), Qwen Image 2.1, Hunyuan Image 3 | Native modules exist. Validate each checkpoint, reference inputs and output quality separately. HunyuanVideo requires its own implementation. |

Wan host timestep preparation at 8,190 patches fell from 10,725 to 75 µs
(median of nine, identical values). For 81 frames at 832×480 and 30 steps,
omitting both f32 traces avoids retaining about 360 MiB
(`2 × 21 × 30 × 52 × 48 × 4 × 30` bytes). This is an allocation calculation.
A random BF16 two-layer Wan transformer at 5B widths, 390 image tokens and
512 prompt tokens took 26.8 ms per evaluation on Metal and 644 ms on six
CPU threads. These tests do not establish full generation speed or quality.
For deployment, compare a fixed seed, scheduler, precision and resolution,
record latent error at multiple steps, then compare final frames, peak memory,
prompt time, VAE time and seconds per frame. FLUX.3 Klein and LTX-2.5
require checkpoint access.

## Embeddings, time series, speech and decisions

```sh
PRAECISE_TEST_KV_MODEL="$GGUF" PRAECISE_TEST_GPU_LAYERS=99 cargo test --locked --release \
  -p praecise-runtime --features metal,mtmd,image-gen --test embed_packed -- --ignored --nocapture
cargo test --locked --release -p praecise-onnx --features coreml \
  --test accelerated_forecast -- --ignored --nocapture
```

The embedding test needs a dense chat decoder. In one warm MiniCPM5 run,
11 inputs took 133 ms serially and 40 ms with up to eight independent
sequences sharing a token budget. All 256-dimensional vectors matched
serial order with cosine above 0.999. `embed_batched` accepts a limit of
one for the reference. Recurrent, hybrid, encoder and media inputs stay
separate. In a distinct [BGE small F16](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf)
test, CPU and Metal vectors on three prompts had cosine above 0.999999.

For ONNX, choose the options once before creating any sessions.

```rust
use praecise_onnx::session::{ExecutionOptions, set_execution_options};
assert!(set_execution_options(ExecutionOptions {
    require_full_provider: true,
    coreml_fast_prediction: true,
}));
```

Strict mode disables ONNX Runtime CPU fallback. A provider can still use
the CPU internally. [Core ML provider options](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
allow MLProgram with FastPrediction for repeated calls. Compare preparation
time, memory and steady latency. A two-op MatMul/ReLU forecast fixture passed
twice with Core ML. Benchmark real TimesFM, Chronos-2 and T0 separately
using their own context, covariates, horizons and forecast error. For ASR
and TTS track accuracy, first audio latency, final flush and real-time factor.
For decisions, compare option probabilities and the selected answer across
devices. The Ministral decision test passed on Metal.

## Next experiments in priority order

1. **Keep the GPU busy without increasing queue delay.** Calibrate separate
   profiles by device, model digest, quantization and context bucket. Compare
   continuous batching, prefix reuse and matched speculative drafting against
   the same baseline. Reject settings that regress p95 latency or correctness.
2. **Reduce data movement.** Measure device-resident schedulers and latent
   updates, shape-specific graph reuse and tiled VAE decoding. On M5 compare
   [Metal tensor operations](https://developer.apple.com/videos/play/wwdc2026/330/)
   with existing quantized kernels. Verify the scale encoding before repacking.
   On NVIDIA evaluate [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
   and [grouped expert GEMMs](https://github.com/NVIDIA/cutlass/tree/main/examples/75_blackwell_grouped_gemm)
   against the actual routed batch sizes.
3. **Distribute only where it pays.** Prefer independent jobs across machines
   for throughput. The current stage graphs are llama, qwen2, qwen3 and
   qwen3moe, with at least two blocks and no next-token prediction layers.
   Measure whole-model parity before adding another architecture. For MoE
   keep frequently used experts local, group routing by owner and compare
   communication time to local expert time. The three-host test increased
   capacity at a latency cost. Evaluate [RDMA over Thunderbolt](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
   only on compatible, directly connected hosts with a suitable transport.
   The current SSH tests used the LAN.
