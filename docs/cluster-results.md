# When does a second inference device help?

On 30 December 2026 the [cluster controller](../praecise-cluster/README.md)
completed a paired long-prompt workload at **1.93×** the rate of the faster
single worker. A sequential mixed trace was **5.2% slower** than its local
control. Use independent workers for concurrent requests. Keep a small job
together when it fits unless measurement justifies a split.

These are anonymized development measurements under variable background
load. They compare execution paths on the same weights. They do not rank
GPU families, isolate scheduler overhead or establish a production SLO.

## Two requests at a time

[MiniCPM5 1B Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/tree/5385560dd3e232bcc3577fd9442c332cad2facbd)
ran with four CPU threads per worker and a 17,408-token context. Each
request used a deliberately repetitive 16,395-token prompt and four greedy
output tokens. The harness warmed each slot, then submitted six consecutive
pairs of simultaneous requests. All output token IDs matched the warmup.
The combined run placed six jobs on each device. Reported time includes
dispatch, prompt processing, generation and transport.

| Available slots | Seconds for 12 jobs | Jobs/s | Median seconds per pair |
|---|---:|---:|---:|
| One native Metal | 29.535 | 0.406 | 4.923 |
| One remote CUDA | 29.402 | 0.408 | 4.928 |
| Both, automatic placement | 15.221 | 0.788 | 2.533 |

The ratio is 29.402 / 15.221. This compares two independent slots with
one sequential slot on either device. It does not measure continuous
batching, speed up an individual token by that ratio, or split the
weights of one model. Both workers held the full GGUF. The harness ran
the combined configuration first, then Metal, then CUDA. Repeat with
alternating order, varied prompts and a production batching baseline
before using these numbers to size a deployment.

## Independent chat queues

When one worker is twice as slow as another, waiting for the slowest
worker after every group can leave fast devices idle. We compared two
ways to schedule a backlog of independent prompts. The default policy
estimates when each eligible worker can finish. The optional
`idle_first` policy gives free workers priority within the same
preference class. Each caller pulls another job as it becomes free.

Two runs used the same 72 synthetic survey prompts per mode, with a
4,096-token context and up to 64 greedy output tokens per prompt.
Three resident Metal slots served the same MiniCPM5 1B Q4_K_M release
as above. Each mode used a fresh controller and warmed each slot once
before timing. We rotated the order of the three modes over three
rounds of 24 prompts. Each controller used either one or three callers.

| Mode | First run, seconds | Repeat, seconds | Repeat, jobs/s | Repeat, jobs per slot |
|---|---:|---:|---:|---|
| One designated slot | 20.290 | 20.283 | 3.55 | 72 / 0 / 0 |
| Estimated finish | 11.227 | 10.918 | 6.59 | 39 / 33 / 0 |
| Idle first | 8.911 | 8.876 | 8.11 | 30 / 27 / 15 |

Giving idle slots priority improved **throughput by 23–26%** over the
default policy on the same pool. Both parallel modes matched the trimmed
answer bytes of the control on all 72 prompts in each run. See the
[per-round timings and assignment counts](benchmarks/metal-queue.jsonl).
The first run compared answer digests at the gateways. The repeat sent
answer text to the benchmark client and compared digests there.

Each temporary test client passed the fixed synthetic workload to an
existing gateway that required a signed Metal worker. The test clients
used the Cluster pipe protocol without an additional signature. The
times include dispatch, transport, gateway checks and generation.
These clients did not supply the native worker's token-level prefill
and decode timings. That changes calibration. The default policy left a
slower slot unused in the repeat. A direct native plan can choose differently.

The result measures aggregate completions on this workload. It gives
no single-stream latency guarantee or comparison with continuous
batching, native CUDA kernels or another serving engine. An earlier
fixed-group pilot saw intermittent stalls and finished 24 prompts
in 11.11 seconds against 6.87 seconds on one slot. One separate pilot
slot disagreed on one of 24 answers. Retest both tail latency and output
quality on each new checkpoint, device and driver combination.

### Run a queue comparison

For native chat workers use the [parallel CLI](../praecise-cluster/README.md#parallel-jobs)
and [benchmark script](../scripts/bench-cluster-queue.py). The first slot
is the serial control. Use distinct slots with the same model revision,
context and template. Replace the example names with those in your plan.

```sh
cargo build --locked --release -p praecise-cluster --bin praecise-cluster
scripts/bench-cluster-queue.py --plan plan.json --model demo --nodes a b c --require-signed
```

Add `--remote` only for approved SSH peers and configure the host allowlist.
The default test runs 216 timed requests plus warmups. Each JSON line
reports one round of one mode. Divide total jobs by total wall time per
mode and inspect the match counts before comparing speeds. Repeat on
representative traffic under controlled load before choosing a default.

## Latency of a short continuation

A second fixture used 39 input tokens, 16 greedy outputs and a context of
1,024. The controller and HTTP clients measured wall time from submission
to the first nonempty bytes and to completion, including the final reply.
Each row used two warmups and 100 measured jobs. The percentiles use
nearest rank. No measured job failed or returned different completion
bytes. The worker routes also matched all token IDs.

| Route | First token ms, p50 / p95 / p99 | Completion ms, p50 / p95 / p99 |
|---|---:|---:|
| Local Metal | 12.17 / 12.23 / 12.26 | 49.93 / 50.35 / 50.42 |
| Remote CUDA via SSH | 21.85 / 25.30 / 27.17 | 181.06 / 192.13 / 195.53 |
| Automatic, local selected | 12.16 / 12.24 / 12.25 | 49.90 / 51.00 / 51.22 |
| Direct llama.cpp CUDA server, loopback | 28.85 / 31.19 / 35.84 | 261.77 / 338.59 / 370.60 |

The separate llama.cpp server used one slot, four threads, GPU offload,
prompt caching disabled and one HTTP connection per request. The controller
kept its SSH connection open. These runs differ in server build, connection
reuse, sampling implementation and concurrent load. No speedup against
llama.cpp or vLLM is inferred. vLLM was not measured.

The GGUF SHA-256 was
`81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa`.
The short completion SHA-256 was
`3f11907d5f8ecc96c53ca3ff234f07248365e8547fe2fe2385851b0876ff40a9`.

### KV and identity checks

Sending a 38-token prefix required 935,246 bytes before the last prompt
token was evaluated at the destination. Over ten warm samples per direction
the median completion was 230.38 ms for Metal prefill followed by CUDA
decode and 106.31 ms for the reverse. The fastest whole route took 49.93 ms.
Measure before migrating KV. Keep the decode loop with the worker.

Separate checks verified signed whole jobs and both signed KV directions,
typed decisions and two-input embeddings on both backends. A Linux CUDA
worker launched in an isolated container returned the same greedy tokens.
These are compatibility checks. Numerical parity of decision probabilities
and embeddings across devices needs separate tolerance testing.

## Sequential mixed trace

Each run had four warmups and 100 sequential requests. The local control
used one Metal GGUF worker and a whole Metal Wan pipeline. The mixed plan
used automatic GGUF placement and an explicit three-worker Wan route.
Each run completed all 100 jobs with zero retries. No deadline or tariff
was configured. Cost per job remains unknown.

| Task | Count | Mixed placement | Local p50 / p95 ms | Mixed p50 / p95 ms |
|---|---:|---|---:|---:|
| Typed decision | 40 | Metal | 43.04 / 43.63 | 51.03 / 68.06 |
| Short raw completion | 30 | Metal | 49.91 / 50.58 | 60.34 / 74.02 |
| Long prefill and four outputs | 20 | CUDA | 2458.77 / 2459.82 | 2494.18 / 2553.06 |
| Tiny Wan video | 10 | Metal, CUDA, Metal | 18.20 / 18.46 | 139.79 / 159.29 |

Total measured time was 52.586 s locally and 55.325 s distributed. In an
earlier single warm long-prompt pair CUDA took 2.49 s and Metal 2.88 s.
That difference did not hold across the sequential trace. Calibrate with
representative traffic and increase `spill_margin_ms` when the expected
advantage is smaller than the observed variation. Avoid splitting a tiny
pipeline for speed.

### Wan partition check

The [offline fixture](../scripts/make-cluster-wan.py) builds a random
two-layer Wan transformer, a small text encoder and a video autoencoder.
The run used FP32, 96 × 64 pixels, nine frames, three steps, seed 11
and guidance 5. All-Metal whole and partitioned paths returned identical
MP4 bytes. Moving only denoising to CUDA transferred 131,072 conditioning
bytes and 13,824 latent bytes between stages. All nine frames decoded.
Compared with the whole Metal result, decoded RGB absolute error averaged
1.79 on a 0–255 scale with a maximum of 22. Codec effects are included.
This checks the component boundary. Full checkpoint video quality,
large-model throughput, other video architectures and 3D generation
require their own runs.

## Reproduce

Use the [worker guide](../praecise-cluster/README.md) to create plans with
your own approved destinations. The fixture uses GGUF model `demo`, nodes
`local` and `gpu`, and video model `clip`. The split video slots are
`encoder`, `denoiser` and `decoder`. Run the following from the repository
root. The generated inputs contain only public test prompts.

```sh
scripts/cluster-trace-fixture.py short --remote >short.json
scripts/cluster-trace-fixture.py long --remote >long.json
scripts/bench-cluster.py --plan short-plan.json --job short.json --routes local gpu auto
scripts/bench-cluster.py --plan short-plan.json --job short.json --routes local,gpu gpu,local --runs 10
cargo build --locked --release -p praecise-cluster --example paired_prefill
target/release/examples/paired_prefill text-plan.json 6 <long.json
```

For paired tests use plans containing just the relevant GGUF slots. Set
context to 17,408 on both sides. Initial estimates were 5,700 and 6,700
prefill tokens/s, 3 and 11 ms per decode token, 600 and 1,700 ms startup
for Metal and CUDA respectively, and 8 ms CUDA link RTT. Calibrate your
own plan and record the values. Reuse the same input across plans.

For a separate trusted loopback completions server supply
`--loopback-port PORT --model SERVED_ID` in place of `--plan` and omit
`--routes`. Include `--llama` for llama.cpp. Use `--expect SHA256` to
require the same decoded bytes. Match weights, context, tokenizer,
prompt caching, hardware load and batching before attributing a difference
to the controller.

The optional Wan fixture uses Python, PyTorch, torchvision, transformers,
diffusers, tokenizers, accelerate, sentencepiece, protobuf, NumPy and Pillow.
The run used Python 3.12, PyTorch 2.16.0, transformers 5.27.1 and diffusers
0.44.0. Generate the checkpoint once and use its full manifest for all
participants. Set `precision` to `f32`.

```sh
scripts/make-cluster-wan.py target/tiny-wan
scripts/cluster-trace-fixture.py mix >local.jsonl
scripts/cluster-trace-fixture.py mix --remote >mixed.jsonl
scripts/bench-cluster-trace.py --plan local-plan.json --trace local.jsonl --warmup 4
scripts/bench-cluster-trace.py --plan mixed-plan.json --trace mixed.jsonl --warmup 4
```

## Failure boundaries and remaining tests

During a long request a disposable CUDA worker was terminated after dispatch
and before output. The controller recorded zero emitted pieces, retried once
on Metal and returned the reference tokens. A second termination after one
output piece returned an abort record with a count of one and no replay.
A separate local process test checked that a stalled worker left a second
slot usable. The Unix process tests use `/usr/bin/python3`.

```sh
cargo test --locked --release -p praecise-cluster
cargo test --locked --release -p praecise-cluster --features metal
cargo test --locked --release -p praecise-cluster --features cuda
```

Run the backend variants on their respective platforms. The scheduler tests
sweep 5, 25 and 80 ms latency estimates and one delayed observation in 100.
They do not emulate TCP packet loss. Real loss injection, concurrent remote
failure impact, production traffic, vLLM comparisons and metered energy per
completed job remain open.
