# Distributing inference and expert weights

Use independent replicas for simultaneous requests when each model fits.
Run a whole job on a larger NVIDIA host if it can hold the model and the Mac
cannot. This avoids paying for a network round trip in every dependent block.
An OpenAI-compatible text endpoint can use the existing allowlisted
`praecise-remote` client. That client does not transfer model shards or run
diffusion jobs. [Praecise Cluster](../praecise-cluster/README.md) handles
whole jobs, explicit KV handoffs, expert router calls and Wan stage placement
over supervised pipes. [Cross-backend measurements](cluster-results.md)
show when the cost of a handoff exceeds the benefit.

## Choosing a split

| Goal | Start with | What crosses the network |
|---|---|---|
| Lowest latency when the model fits | A single GPU | Nothing |
| More concurrent requests | Independent replicas | Request and reply |
| Larger model or KV footprint | Contiguous layer ranges on supported graphs | Hidden rows at stage boundaries and a final reply |
| More experts than one host can hold | A router and resident expert workers | Assigned weights once, then selected activations and weighted partial sums |

The tests below used Metal workers with different memory capacities. The memory limits are per machine. Each OS, cache, working
buffer and replicated tensor consumes part of that machine's allocation.

## Expert parallelism

The `praecise_moe::shard::ExpertPool` and the `praecise-route` controller
operate on **already separated expert blobs**. The host supplies a gate and
input hidden states at a MoE boundary. They do not automatically intercept
the internals of a llama.cpp graph, split arbitrary GGUF files, or implement a
complete model decoder. The [MiniCPM5 exporter](../scripts/export-minicpm5-layer.py)
can separate one supported layer. The controller handles the existing softmax and
sigmoid gate formats, including a fused shared slot. Latent projection layers
need the library interface with latent_down and latent_finish on the router.
The CLI rejects them.

Build both executables on the controller and install the matching
`praecise-experts` binary in the remote SSH user's PATH on each worker.
The worker uses CPU, wgpu (Metal on macOS), or CUDA as requested. It refuses
an unavailable backend. Use the same engine revision on each machine.

```sh
cargo build --locked --release -p praecise-moe --bins --features wgpu
# On an NVIDIA worker with the CUDA toolkit
cargo build --locked --release -p praecise-moe --bin praecise-experts --features cuda
# Numerical tests and synthetic timings, no network
cargo test --locked -p praecise-moe --test shards
cargo test --locked --release -p praecise-moe --test shards benchmark_worker_count -- --ignored --nocapture
```

Only load a trusted, operator-supplied manifest. Each listed worker receives
its assigned weight files and the selected hidden rows. Configure the SSH
alias and known host key first. The controller uses batch mode and strict
host key checking. No service listens on a public port. Omit the ssh field
to use a local child process. The library accepts a host-provided Command for
other private, authenticated transports. For remote executables outside PATH,
set `remote_bin` to an absolute path using letters, digits, dot, slash,
underscore and hyphen. Set `device_cache_bytes` on each worker entry to
supply its GPU cache limit explicitly, including over SSH.

A minimal manifest for a gate with two experts of hidden width two follows.
The first integer of each expert entry is the zero-based worker number.
Array position is the expert index. File paths are relative to the manifest.

```json
{
  "workers": [
    {"device": "cpu", "budget": 1073741824},
    {"ssh": "gpu-lab", "device": "cuda", "budget": 4294967296, "device_cache_bytes": 1073741824}
  ],
  "layers": [
    {"layer": 0, "gate": "gate.safetensors", "top_k": 2,
     "experts": [[0, "expert-0.safetensors"], [1, "expert-1.safetensors"]]}
  ]
}
```

The gate uses `router.weight` shaped [experts, hidden]. Each expert has
`up_proj.weight`, `down_proj.weight` and, for SwiGLU, `gate_proj.weight`.
See [exec.rs](../praecise-moe/src/exec.rs) for quantization metadata,
selection bias and shared experts. A shared FFN goes last. Include one entry
for every expert, even if a given request does not route to it.

```sh
printf '%s\n' '{"layer":0,"hidden":[1,0,0,1]}' | target/release/praecise-route plan.json
```

Keep stdin open between batches. One JSON line carries flattened rows and the
reply is one flattened array. In-process callers should use gate.route_batch
and pool.forward directly to avoid application JSON. Expert weights cross
the private pipe once per session. A worker receives only one copy of each
selected row, executes batched experts and returns their weighted partial sum.
Activation planes are little-endian FP32. Routing metadata is JSON. The router
combines replies in worker order. Floating-point reduction order can differ
from a single process. No expert is silently dropped on failure. Recreate
a failed session. The CLI has a 120 second per-transfer or per-batch deadline,
a 1 GiB limit per blob and 64 MiB limits per metadata frame and activation
plane. Account for transient copies and decoding when assigning memory.

### Device cache and sizing

The worker budget covers host expert weights. A separate GPU LRU defaults
to zero. Use the manifest's `device_cache_bytes` or the worker environment
variable `PRAECISE_MOE_DEVICE_CACHE_BYTES`. On unified memory account for
both budgets, all live projections, activation buffers, transient uploads and
the OS. A small cache can thrash. Host eviction leaves device entries to age
out. Reloads receive fresh identities.

The wgpu shader reads Q4_K, Q6_K and Q8_0 blocks directly, reduces a dot
product over 32 lanes and fuses the gate, up projection and SiLU. It also
handles squared ReLU. The down projection consumes the hidden values on the
GPU in the same submission. Only final results return to the CPU. Set
`PRAECISE_MOE_PACKED=0` on a worker to compare expanded FP32 storage. The
CUDA cuBLAS path uses FP32 storage and separate projection calls. A dense
gated expert costs 12 × hidden width × FFN width bytes. For the measured
MiniCPM5 layer, each expert needs 2,039,808 packed bytes versus 12,582,912
expanded bytes, a 6.17× reduction in device weight storage. This ratio describes
weight bytes. Elapsed time depends on the device, batch and cache hit rate.

At width 4096 and top-8, eight separate request/reply pairs move 256 KiB
of FP32 rows per token per layer. Two selected holders move 64 KiB in total
plus metadata. Speed depends on the slowest selected holder and link latency.
With 32 sequential remote MoE calls and a 1 ms RTT, the round trips alone
take at least 32 ms/token. Prefer fewer crossings for interactive decode.

### Reproduce a MiniCPM5 expert split

Use the [OpenBMB Q4_K_M release](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/tree/b88a7997e986940c7c55bb6f584ff73d2322ae66).
The exporter accepts the little-endian minicpm5_moe layout with normalized
sigmoid routing, FP32 gate and selection bias and separate packed projections.
It preserves the router scale and the shared FFN. Give it a new directory.
The benchmark reads the source tensors again with gguf-py, computes the FFN
in NumPy, and checks every reply. Supply post-normalization input rows when
integrating with a host.

```sh
python3 -m venv target/gguf-tools
py=target/gguf-tools/bin/python
"$py" -m pip install ./llama-cpp-sys-2/llama.cpp/gguf-py safetensors
cargo build --locked --release -p praecise-moe --bins --features wgpu
"$py" scripts/export-minicpm5-layer.py "$MOE_GGUF" 1 target/routed
"$py" scripts/bench-minicpm5-layer.py "$MOE_GGUF" 1 target/routed/plan.json
cargo test --locked --release -p praecise-moe --features wgpu packed_matmul_matches -- --ignored
```

By default the export creates a local CPU plan. To distribute, give the
exporter `--workers workers.json` with a trusted array like the following
and choose a fresh output directory. Set up the binaries and host keys first.
The exporter assigns experts round-robin. Change the final shared slot's
worker to 0 in the plan to keep it local.

```json
[
  {"device":"wgpu","budget":536870912,"device_cache_bytes":805306368},
  {"ssh":"peer-a","device":"wgpu","budget":536870912,"device_cache_bytes":805306368},
  {"ssh":"peer-b","device":"wgpu","budget":536870912,"device_cache_bytes":805306368}
]
```

### Measurement on 29 December 2026

The test used the GGUF metadata and complete first routed layer from byte
ranges of the pinned release. It did not load the full 15B decoder. The gate
selected 16 of 160 experts plus one shared expert. Each sample reused one
fixed 2,048-float row, so these are warm-cache numbers. Five warmups preceded
50 measured round trips over the JSONL CLI including routing, worker calls
and reduction. Weights, worker startup and reference math were outside the
timing interval. Splits used round-robin placement and kept the shared expert
on the first worker.

| Placement | Median ms | p95 ms | Maximum relative L2 error |
|---|---:|---:|---:|
| One worker, CPU | 13.694 | 14.010 | 4.60e-7 |
| One worker, packed GPU | 4.286 | 4.735 | 3.03e-7 |
| Two workers, packed GPUs | 15.682 | 19.231 | 2.99e-7 |
| Three workers, packed GPUs | 19.490 | 26.725 | 3.01e-7 |

These are the final pass after builds finished. During a concurrent build
the local GPU p95 reached 214 ms. The two remote 8 KiB SSH echo medians
were about 13 and 12 ms after downloads stopped. Prefer local placement
when possible. A large batch, a faster link or a model that exceeds one
machine's capacity can change the choice.

## Layer parallelism

The authenticated pipeline splits contiguous layers. The
`pipeline::placement::Pair::plan` evaluates all nonempty two-machine cuts
using measured bytes and decode time per block. It accepts the pinned
llama.cpp stage architectures llama, qwen2, qwen3 and qwen3moe, excluding
NextN blocks. Check the actual GGUF architecture tag. The specialized
qwen4exp, muse-glimmer, minicpm5_moe and mistral4 graphs cannot use this
layer path today. Extend the upstream graph boundary, state ownership,
position handling and per-stage parity tests before adding a new tag.

Run `cargo run --locked -p praecise-runtime --example plan_pair < pair.json`
with an input shaped like this illustrative two-block profile.

```json
{
  "architecture": "qwen3", "nextn": 0, "width": 4096, "vocab": 128000,
  "bytes_per_second": 125000000, "rtt_micros": 200,
  "hosts": [
    {"budget": 2000, "blocks": [{"bytes":1000,"micros":50},{"bytes":1000,"micros":50}]},
    {"budget": 2000, "blocks": [{"bytes":1000,"micros":30},{"bytes":1000,"micros":30}]}
  ]
}
```

Deduct embeddings or head, OS and scratch before supplying each budget.
Include KV at target concurrency in each block. Use the returned ranges in
StageSpec and validate PipelinePlan with the host's identities and model digest.
The planner opens no connection. It estimates serial decode. Prefill throughput
needs a separate microbatch sweep. A 4096-wide hidden row plus 128000 logits
cost 528384 bytes per decoded token. At the example link rate the result is
4428 µs including RTT and excluding framing. The estimate uses full logits. For a compact greedy
step use 4 × width + 4 payload bytes before framing.

### End-to-end split across two workers

A 24-block MiniCPM5 1B Q4_K_M GGUF tagged `llama` ran with 12 blocks per
worker. Each host had the same file locally and loaded its assigned range.
The test used 512 context positions, eight-row micro-batches and 99 requested
GPU layers. Prefill and 32 decode steps gave the same greedy tokens and
zero maximum absolute logit difference against an unsplit Metal reference.
A separate local three-process test also checked interleaved sequences.

Plain greedy generation can return the token ID from the last stage on
single-token decode. A 130,560-entry FP32 reply becomes four payload bytes.
The initial prefill still returns logits. Ties, nonfinite logits, penalties,
explicit top-k, constrained responses and requests for commitments keep full
scores. Public `step`, `submit` and `wait` retain their logits API. An older
stage that returns scores for every nonzero output flag still works.

Four paired 32-token runs alternated order on one SSH tunnel. The full-score
control explicitly chose the sampler default of top-k 40. Every generated
text matched the reference. Rates include prefill, generation and transport.

| Reply | Tokens/s by pair | Median tokens/s |
|---|---|---:|
| Full logits | 18.28, 18.10, 18.27, 19.62 | 18.28 |
| Greedy token | 31.74, 37.08, 36.53, 37.44 | 36.81 |

The local unsplit reference in this session reached 178.6 tokens/s. The
**2.01× gain** compares two network protocols on this link. Other processes
were active and network latency varied.

Build the following integration test on each host. Set `TEST_BIN` and
`REMOTE_TEST` to the produced executables and use identical weights on both
hosts. The helper uses the named SSH alias and loopback forwarding. Both
remote paths must be absolute. It copies no files. The test-only identity
fixture requires a private channel. Never expose its listener to the LAN.

```sh
cargo test --locked --release -p praecise-runtime --features metal --test layer_pipeline --no-run
PRAECISE_TEST_KV_MODEL="$GGUF" PRAECISE_TEST_GPU_LAYERS=99 \
  "$TEST_BIN" three_processes_match_one_process --ignored --nocapture
python3 scripts/check-stage-ssh.py peer-a "$TEST_BIN" "$GGUF" \
  "$REMOTE_TEST" "$REMOTE_GGUF" --tokens 32 --pairs 4
```

The [CMake integration](../llama-cpp-sys-2/stage-graph.cmake) looks up a
stage's residual tensor before the pinned backend expands its final graph.
The layer test loads the reference with the same offload policy as the stages.
Set `PRAECISE_TEST_VERBOSE=1` for backend diagnostics.

## Next experiments

* Collect routed tokens, bytes, cache hits, queue time and p95 per expert.
  Profile static assignments first. Use [vLLM's load balancing approach](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)
  as a reference for replicating hot experts. A replica must execute only once per selected slot.
* Compare the current private pipes with [DeepEP](https://github.com/deepseek-ai/DeepEP)
  on compatible NVIDIA fabrics and [MLX distributed](https://ml-explore.github.io/mlx/build/html/usage/distributed.html)
  on Thunderbolt 5 Mac pairs. Neither transport is integrated here.
* On heterogeneous links, compare whole-job placement, layer splits and
  expert splits at identical quantization and quality. Include startup time,
  sustained throughput, time to first token, p95 and memory pressure.
