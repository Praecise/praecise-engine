# Apple silicon and CUDA acceleration

Use Metal for local model inference and wgpu for the independent expert
workers. Choose native CUDA for NVIDIA systems. [The distributed guide](distributed-experts.md)
covers the two-host decoder and the three-Mac expert test. The [CUDA source
experiment](#cuda-source-experiment) demonstrates a smaller port to Apple GPUs.
The [model and acceleration guide](frontier-acceleration.md) adds the
concurrency sweep, engine-level measurements and diffusion and video tests.

## Measured on 29 December 2026

The test host was a 32-core M5 Max Mac Studio with 36 GB of unified memory,
running macOS 27.3.1. The release builds used Rust 1.101.0, CMake 4.5.2,
[Praecise llama.cpp at 0b00955ce](https://github.com/Praecise/llama.cpp/commit/0b00955ce17f85ca7ebc6467388a6b74845260e4)
and [ds4's Ergo branch at c980180](https://github.com/antirez/ds4/commit/c980180a044d720ca3188ed25d21c7306e40553d).
The Rust build also applies the [stage graph fix](../llama-cpp-sys-2/stage-graph.cmake).
Use CMake 3.19 or newer for its deferred target setup. The lockfile includes
wgpu 31.0.1, rust_h265 0.5.0 and re_mp4 0.6.0. Tokenizers 0.23.2 retains
the onig and esaxx_fast features used here. Upgrading to 1.x requires porting
the API and revalidating tokenizer outputs. The Windows host bindings remain
on the existing 0.61 line. The transitive crypto-common dependency selects
generic-array 0.14.7. CUDA 12 and 13 expert bindings
type-checked. No NVIDIA device was used in these runs.

### Text generation

The [OpenBMB Q4_K_M file](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/tree/5385560dd3e232bcc3577fd9442c332cad2facbd)
had SHA-256 `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa`.
The Rust example generated text on both CPU and Metal. The table uses
the standalone **llama-bench** from the same fork, with a six-thread host,
five samples per case and median tokens per second. It excludes load,
sampling, streaming and the Praecise scheduler. Other processes were active.
The Metal tensor switch measures a capability of the pinned backend.

| Device | 512-token prefill | 128-token decode |
|---|---:|---:|
| CPU, 0 layers offloaded | 694 | 204 |
| Metal, 99 requested, tensor operations disabled | 6,481 | 304 |
| Metal, 99 requested, default capability checks | 17,047 | 371 |

```sh
cmake -S llama-cpp-sys-2/llama.cpp -B target/metal-tools \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build target/metal-tools --target llama-bench -j 6
bench=target/metal-tools/bin/llama-bench
"$bench" -m "$GGUF" -ngl 0,99 -p 512 -n 128 -t 6 -r 5 -o json
GGML_METAL_TENSOR_DISABLE=1 "$bench" -m "$GGUF" -ngl 99 -p 512 -n 128 -t 6 -r 5 -o json
```

Prefill benefits most here. Decode is sensitive to competing work, and an
earlier run on the prior pin showed almost no decode difference. Larger
architectures need separate measurements. The [paired two-Mac test](distributed-experts.md#layer-parallelism)
measures actual Praecise generation with a split model.

### Vision, diffusion and 3D

- [Ministral 3 3B Q4_K_M with its F16 projector](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/tree/7564922f37fa5bbb62b87f09a55c12f1f91d7a6a)
  read the [test headline](../examples/mtmd/README.md) correctly on both paths.
  The log confirmed 27/27 layers and the projector on MTL0. One end-to-end CLI
  invocation took 5.60 s on Metal and 14.75 s on CPU, including load. The image
  encoded to 463 tokens. This single fixture checks wiring and output.
- Diffusion attention over 4,608 tokens and 24 heads of width 128 took 15.43 ms
  (16.9 TFLOPS) on Metal and 31.52 ms (8.3 TFLOPS) with tensor operations
  disabled. Masked attention and sparse 3D convolution passed numerical checks.
  These graph timings do not predict image, video or mesh generation time.
- The CoreML provider built successfully. Model placement on the Neural Engine,
  full FLUX and LTX generations and end-to-end TRELLIS.2 still need validation.

## What fits on this Mac Studio

Apple [specifies 460 GB/s for the 32-core M5 Max and 614 GB/s for the 40-core configuration](https://support.apple.com/en-euro/128107).
This machine has 36 GB shared by macOS, the CPU and the GPU. A model reading
10 GB of weights per generated token has a **46 token/s bandwidth ceiling**
on the 32-core part, before accounting for KV traffic and other work.
Active parameters affect bytes read. Total weights, activation peaks, caches,
the projector and any drafter determine whether the working set fits.
Count CPU weights and Metal allocations once in the same budget.

The table separates tested paths from proposed model checks. Revisions identify the model repositories inspected on the test date.

| Target | First run and acceptance test |
|---|---|
| [MiniCPM5 1B](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF) and [15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | 1B text and the two-host decoder passed. The first routed layer of the 15B model (b88a7997e986) passed independently. Next run the complete 15B MoE at 4K context. Verify gated attention and routing before experimenting with prefetch. The fork has the minicpm5 pre-tokenizer and minicpm5_moe graph. |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | Revision 916bf4e6737f. Start with Q4_K and the matching 1.5 projector. Check text first, then image grounding. Compare the exact matching DFlash-2 assistant only after establishing peak memory and baseline speed. The catalogue has separate 1.5 pairs for base, INT4 and NVFP4 target IDs. Assistant performance remains unmeasured. |
| [Qwen4 35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Revision c93e56b88723. The fork converts Qwen4 to qwen4exp. Check that the GGUF includes the per-layer n-gram embedding tables and that the tokenizer and projector match. [Qwen4's extra embedding parameters](https://huggingface.co/blog/qwen4) make a simple 35B × 4-bit estimate too small. Start with one short sequence, monitor page faults, then test MTP. |
| [Ministral 3 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) and [Mistral 5 Nano / Flash](https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview/) | The small vision control passed. Plan whole-model placement elsewhere for Nano and Flash. Even ideal 4-bit packing of 95B or 422B weights is 47.5 or 211 GB before overhead. The pinned fork includes a dedicated nemochonk converter and graph. Both preview checkpoints still require real inference tests. |
| [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | Revision 3b767ff9b526 requires model access. Budget the separate Qwen3-VL-4B encoder, 5.6B transformer and VAE. Start with one 512² image at Q8_0. Compare with BF16 at a fixed seed. A packed checkpoint may widen to the requested load precision. Then test one reference edit. |
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | Revision 69ecadd49325 requires model access. Use the distilled transformer, one compatible quantized variant, matching connectors, audio/video decoders and Gemma 4 file with tokenizer. Start with 17 frames at 512×320 and no upscaling. The full BF16 pipeline exceeds this budget. Staging reduces overlap but cannot guarantee the renderer fits. |
| TRELLIS.2 | Check sparse convolution against the CPU fixture before loading weights. Track voxel count, peak allocation, mesh topology and texture quality. GPU graph support covers only part of mesh production. |

## Build and validate

From the checkout with both pinned submodules populated, use the following commands.
The GPU checks require a process that can open a Metal device. A hardware inventory alone cannot verify dispatch.

```sh
cargo build --locked --release -p praecise-runtime --features metal,mtmd,image-gen
cargo build --locked --release -p praecise-onnx --features coreml
scripts/check-gpu.sh metal bench
GGML_METAL_TENSOR_DISABLE=1 scripts/check-gpu.sh metal bench
```

The normal run uses the fork's capability checks. Unset the disable variable to re-enable them.
The script checks sparse convolution and masked attention, then times matrix products
at 1, 32 and 512 rows and a diffusion attention workload. Compare warm medians over
multiple invocations, with the same power state. On an NVIDIA host use
`scripts/check-gpu.sh cuda bench`. DS4 is optional via `ds4-metal` on macOS and
`CHECK_DS4=1` for its model-free test. The default Ergo plan requires at least
47.5 GiB and is excluded from this Mac's trials.

Example runs with local files follow. Keep each LTX directory limited to a single compatible set of files.
The CLI now accepts an embedded LTX-2.5 tokenizer without a separate `--text` directory.

```sh
cargo run --locked --release -p simple --features metal -- \
  --ctx-size 4096 --n-len 128 -p "List three prime numbers." local "$GGUF"
cargo run --locked --release -p mtmd --example mtmd --features metal -- \
  -m "$GGUF" --mmproj "$MMPROJ" --image "$IMAGE" -p "Describe the foreground." -n 64
cargo run --locked --release -p flux3-image --features metal -- \
  --model "$KLEIN" --precision q8_0 --width 512 --height 512 --runs 3 \
  --prompt "A red canoe reflected in a mountain lake" --out lake.ppm
cargo run --locked --release -p ltx2 --features metal -- \
  --checkpoint "$LTX25" --distilled --staged --gpu-prompt --precision q8_0 --frames 17 \
  --width 512 --height 320 --prompt "A canoe glides across the lake" --out lake.mp4
```

For embedded Gemma 4, `--gpu-prompt` uses the selected backend during staged
prompt encoding. Omit it for CPU prompt encoding. Staged LTX releases
encoder weights after creating prompt features and before
loading the renderer. It trades reload time for a lower peak. Resident mode still
suits repeated generations on larger machines. The example avoids making a second
FP64 copy of all pixels for statistics. At 768×512×121 that saves 1,141,899,264
bytes of temporary storage. The new FLUX peak RSS figure measures process memory.
Use [Metal performance counters](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth)
to check GPU activity and bandwidth. Record swap growth separately.

## Research priorities

1. **Quantized prefill and vision.** The pinned ggml Metal device code already probes Metal 4 and uses tensor operations on M5 where supported. Its mul_mm_tensor kernels include MXFP4 and NVFP4 dequantization. [Apple's TensorOps session](https://developer.apple.com/videos/play/wwdc2026/330/) describes native scaled formats on macOS 27 and FlashAttention. Prototype a loader that separates ggml MXFP4's E8M0 scale per 32 weights and reorders its split nibbles into the required Metal layout. Validate every dequantized block and alignment against ggml. NVFP4 uses UE4M3 scales per 16 in this fork, so reinterpreting those bytes as E8M0 is incorrect. Benchmark prefill, batched experts and image transforms separately from single-token decode.
2. **Decode and long context.** Measure active weight traffic, KV reads and page faults per token. Use the existing prefix cache and KV budget controls in batching.rs. Test short and long contexts, cold and reused prompts and concurrency 1/4. Enable speculation only where verified tokens per second improve after including draft and verification costs. Keep recurrent state, sliding-window caches and sparse attention on their architecture-specific paths.
3. **MoE.** wgpu now reads packed Q4_K, Q6_K and Q8_0 weights and fuses gate, up and SiLU. It keeps intermediates on the GPU through the down projection. Next batch multiple active experts per submission. The cuBLAS path still uses expanded FP32 and host intermediates. On NVIDIA compare [FlashInfer attention and MoE](https://github.com/flashinfer-ai/flashinfer) and [CUTLASS grouped GEMM](https://github.com/NVIDIA/cutlass/tree/main/examples/75_blackwell_grouped_gemm) only for matching hardware, shape and precision. Check [TensorRT-LLM's model and feature matrix](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/models/supported-models.md) per revision.
4. **Images, video and 3D.** Inspect unsupported graph operations and transfer boundaries. Use [Core ML execution plans](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) for ONNX vision models to verify placement. Compare prompt feature caching, shape-stable graph reuse, VAE tiling and latent upscaling at fixed output quality. For sparse convolution the new balanced join reduces maximum output-column copies from N−1 to ceil(log₂ N) for N chunks. Profile gather traffic before developing a fused tiled kernel. Mesh repair and UV work are separate CPU stages.
5. **Architecture coverage.** For each model record exact weights and projector hashes, tokenizer, runtime revision, backend, operation coverage, precision and peak footprint. Compare token IDs and logits on fixed prompts, image embeddings, step latents, audio lengths, decoded frames or mesh invariants as appropriate. Record time to first token, steady tokens/s, p95 latency, images/s or seconds per generated frame. A successful link or one faster kernel is insufficient evidence of an end-to-end benefit.

## CUDA source experiment

[NVIDIA ended macOS CUDA support with 10.2](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/).
[CuMetal](https://github.com/Lulzx/cuda-metal) translates a subset of CUDA C++ and PTX.
[mvcc](https://github.com/doximity/mvcc) provides an nvcc-compatible frontend and
a partial runtime. It lacks cuBLAS and cuDNN. Praecise's CUDA expert backend calls
cuBLAS directly, and DS4 uses device linking. Keep those native builds separate.

The independent experiment uses the same boundary voxels, kernel offsets and
68 expected scalar outputs as the Rust test. These commands are alternatives
for locally installed compilers. Keep the mvcc toolkit isolated from NVIDIA builds.

```sh
mkdir -p target
clang++ -x c++ -std=c++17 -DHOST_REFERENCE experiments/sparse3d.cu -o target/host-check
target/host-check
cumetalc experiments/sparse3d.cu -o target/cumetal-check && target/cumetal-check
"$MVCC_ROOT/bin/nvcc" -O3 -std=c++17 experiments/sparse3d.cu -o target/mvcc-check && target/mvcc-check
nvcc -O3 -std=c++17 experiments/sparse3d.cu -o target/nvidia-check && target/nvidia-check
```

The host reference and [mvcc 248c67f](https://github.com/doximity/mvcc/commit/248c67f8fe639c011702025bcb08a843e31e5d54)
both matched all 68 values. `MVCC_VERBOSE=1 target/mvcc-check` reported the
Apple M5 Max, Metal 4 and a compiled sparse pipeline. This macOS 27 run was
outside mvcc's stated macOS 26 validation range. CuMetal and native nvcc were
not tested.
This fixture tests source portability. It does not replace the ggml convolution
or provide NVIDIA drivers, TensorRT, OptiX, NVLink or binary compatibility.
