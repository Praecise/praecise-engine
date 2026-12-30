# Praecise Cluster Community

A Rust controller for an operator who owns several different inference devices.
Use native Metal on macOS, CPU on a general-purpose host and CUDA on a Linux
GPU worker. The controller sends a job or a stage to the machine that runs it.
A Mac can use a remote CUDA worker without installing an NVIDIA runtime.

One plan names persistent workers. Each runs one model or one component,
loads lazily and serves sequential requests until the controller exits.
Concurrent Rust callers can occupy different workers. Use multiple slots
with separate memory reservations for replicas. The CLI defaults to one
line at a time. Use [parallel jobs](#parallel-jobs) for independent requests. No cluster daemon, registry, inbound listener or orchestration
service is required. See [measurements and limitations](../docs/cluster-results.md).

## Using a site gateway

The [advisor interface](../docs/site-inference.md) lets a site approve
each single-turn chat before Cluster chooses an inference worker. No
account, fleet product or hosted service is required for standalone use.
The Community controller, workers and advisor interface in this directory
remain Apache-2.0. The package and executable names remain `praecise-cluster`.
See [editions and deployment boundaries](../docs/editions.md) for the separate
commercial advisor and compatibility guidance.

## Build

Initialize the pinned submodules. Build the appropriate binary on each host
from the same revision. The CUDA build requires a compatible NVIDIA driver
and toolkit. See [hardware setup](../docs/hardware.md).

```sh
git submodule update --init --recursive
cargo build --locked --release -p praecise-cluster --bin praecise-cluster
cargo build --locked --release -p praecise-cluster --features metal
cargo build --locked --release -p praecise-cluster --features cuda
cargo build --locked --release -p praecise-cluster --features native
```

The first build is sufficient for a controller with no local worker. The
last three lines are alternatives for Metal, CUDA and CPU workers. Install
`target/release/praecise-worker` on each execution host. Keep profiles,
plans, private keys, traces and weights outside the repository. Use a
dedicated account and keep the artifacts read-only to the worker.

## Run a GGUF job

The example uses a logical model named `demo`. Replace the illustrative
revision with the lowercase SHA-256 of your GGUF, for example from
`shasum -a 256 model.gguf`. A numbered GGUF set uses SHA-256 over the
concatenation of the raw per-file SHA-256 values in shard order.
A worker hashes the files on startup and checks placement using a sampled
tensor in each recognizable block. This can add significant cold-start time.

Save this profile on the CUDA worker. For a Metal worker change `device`
to `metal` and set the local weight path. A job cannot set these fields.

```json
{
  "model": "demo", "engine": "gguf", "device": "cuda",
  "path": "/models/model.gguf", "budget_mib": 4096,
  "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "context": 8192, "threads": 4
}
```

Save the following illustrative controller plan as `plan.json`. Replace
paths, the SSH alias and all calibration values. Program and profile paths
must be absolute and use ASCII letters, numbers, slashes, dots, underscores
or hyphens. The SSH alias must already work in batch mode with a known host
key. Use only a trusted plan. The operator controls executable paths.

```json
{
  "pools_mib": {"local": 8192, "remote": 8192},
  "timeout_seconds": 120, "max_transfer_mib": 128, "spill_margin_ms": 10,
  "nodes": [
    {
      "name": "local", "pool": "local", "model": "demo",
      "program": "/opt/inference/praecise-worker", "profile": "/opt/inference/metal.json",
      "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "engine": "gguf", "device": "metal", "context": 8192, "peak_mib": 4096,
      "ms_per_unit": 4, "startup_ms": 700,
      "economics": {"prefill_tps": 2400, "micros_per_second": 10, "watts": 40}
    },
    {
      "name": "gpu", "pool": "remote", "ssh": "gpu-peer", "model": "demo",
      "program": "/opt/inference/praecise-worker", "profile": "/opt/inference/cuda.json",
      "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "engine": "gguf", "device": "cuda", "context": 8192, "peak_mib": 4096,
      "ms_per_unit": 3, "startup_ms": 1500, "roundtrip_ms": 12,
      "economics": {"prefill_tps": 6000, "transfer_mib_s": 100,
                    "micros_per_second": 20, "watts": 95}
    }
  ]
}
```

Allowlist the SSH alias on the controller. All remote entries must be
approved even for a dry run. Separately set `remote` to true only for jobs
that may leave the controller. Omitting it restricts a job to local slots.
Use `policy.allowed_nodes` to narrow that boundary, including on retries.

```sh
export PRAECISE_REMOTE_ALLOW=gpu-peer
cat >job.json <<'JSON'
{"model":"demo","remote":true,"policy":{"deadline_ms":5000,"allowed_nodes":["local","gpu"]},"task":{"kind":"text","prompt":"One, two,","tokens":16}}
JSON
target/release/praecise-cluster plan.json --quote <job.json
target/release/praecise-cluster plan.json --stream <job.json
```

A quote spawns no workers and sends no prompt. For resident inference,
feed multiple JSON lines to **one** process. The terminal response contains
`ok`, `value`, `quote`, stage measurements and any failed first attempt.
Streaming adds lines with a `piece` byte array. Concatenate bytes before
UTF-8 decoding. Any failed line makes the CLI exit nonzero after EOF.

## Parallel jobs

Use one resident controller and a bounded number of independent callers.
For a plan with two workers, start with two callers. The following requests
are local unless you explicitly add remote consent to each one.

```sh
cat >queue.jsonl <<'JSON'
{"model":"demo","policy":{"queue":"idle_first"},"task":{"kind":"text","prompt":"A blackbird","tokens":24}}
{"model":"demo","policy":{"queue":"idle_first"},"task":{"kind":"text","prompt":"An oak tree","tokens":24}}
JSON
target/release/praecise-cluster plan.json --parallel 2 <queue.jsonl
```

Each free caller reads one more line. Replies arrive in completion order
with a zero-based `index` identifying the original line. Read stdout while
feeding large queues. A rejected job gets its own error and sets a nonzero
exit status. An oversized line stops input. Keep independent jobs in this
mode and use the serial interface for dependencies or streamed tokens.
The controller preserves each job's consent, admission, signing and retry
policy. The deadline starts when a caller takes a job. Time waiting in
the input pipe is outside that deadline.

Use 1–32 callers. The limit controls concurrent requests. Each configured
worker still serves one stage at a time, with its own memory reservation.
An encoder or prefill worker becomes available to the estimator when its
stage finishes, even if a later stage is still running. Telemetry reports
`queued_ms`, the total estimated service time of outstanding stages including
active work. This is a reservation estimate, so a partially completed
stage still contributes its original estimate.

- `policy.queue` defaults to `estimated_finish`. For deep queues try
  `idle_first` to spread work over free slots within the same locality and
  cost preference. It can put a final job on a slower device.
- `policy.busy_spill_margin_ms` lets a pinned remote peer compete with a
  busy local slot for short jobs. An idle eligible local slot still wins.
  The larger of this value and the plan's `spill_margin_ms` applies.
  For these jobs the margin takes precedence over idle-first. Cost-first
  requests keep their existing price priority. This option grants no
  network access. Set `remote`, the host allowlist and an appropriate
  `allowed_nodes` scope separately. Use `require_signed` to require pins on
  every eligible route, including fallback when no local worker qualifies.
- Parallel mode accepts inline jobs. Use `--hash-media` to discard binary
  media after hashing it. File attachments, file output, streaming, quotes
  and the single-turn gateway protocol use the serial interface.

See [queue measurements and reproduction](../docs/cluster-results.md#independent-chat-queues).

## Placement

- Omit `route` for one automatic whole-job placement. One name pins a worker.
  Two names on a text job, for example `"route":["gpu","local"]`, explicitly
  select prefill and decode. The source sends KV for all but the last
  prompt token. The destination verifies the model fingerprint, KV layout
  and retokenized prefix, then evaluates the last prompt token. Both
  workers need matching weights and compatible context layouts. Use this
  for capacity experiments after measuring the transfer cost.
- Three names on a video job select `wan_text`, `wan_dit`, `wan_vae` in
  order. Conditioning and latents pass through the controller in little-endian
  FP32. Every denoising step stays on the middle worker. Explicit split
  routes never fall back to a different sequence.
- Jobs carry data, including prompts and potentially sensitive KV or tensors.
  The controller and each selected worker are trusted with their respective
  inputs. SSH uses batch mode, strict host checking and disables forwarding.
  The plan supports up to 128 workers. Keep SSH configuration and model
  files under operator control. No automatic discovery or remote installation
  occurs.

### Admission, timeouts and cost

Give workers sharing physical RAM or VRAM the same pool. Set the pool to the
usable MiB after other workloads. Budget `peak_mib` for weights, KV, activations
and scratch, and set the matching profile's `budget_mib` accordingly. Static
reservations across **all** slots cannot exceed 85% of their pool. The native
worker checks available host memory before loading when reported. After jobs,
host memory samples expire after 30 seconds. On discrete GPUs the operator
must budget VRAM independently. These checks cannot enforce third-party
allocations or provide cross-controller reservations.

The controller estimates startup, transport, queued work and service time.
For text it starts with twice the configured round trip, prompt tokens
divided by prefill tokens/s and requested tokens times `ms_per_unit`.
Provide `policy.prompt_tokens` for accurate planning, especially for code,
multilingual prompts and long contexts. The default approximation is one
token per four UTF-8 bytes. The worker checks the actual token count.
`economics.kv_bytes_per_token` and `transfer_mib_s` enable a KV traffic
estimate. Configure them on both nodes. Without those hints a cold quote
can significantly underestimate a split.

Short text jobs up to 512 prompt and 64 output tokens and typed decisions
prefer an eligible local slot. Other jobs pay a remote placement margin
(default 10 ms). The controller learns separate short and long prefill
rates, per-task service times, link overhead and large-transfer throughput.
It smooths observations with 25% weight on the latest sample. The Rust
`Cluster::telemetry()` API shows queue and active work, recent host memory,
timing estimates, backend, key pinning and circuit state.

For initial calibration a decision or mesh is one unit. Image and video
units are steps × pixels / 262144, multiplied by frames for video.
Embedding units sum one plus UTF-8 length / 128 for each input. Expert
units equal the number of hidden values / 1024. Optional `max_units`
rejects excessive work. For text this limit uses output tokens plus
prompt bytes / 64. Use `context` for the actual sequence capacity.

| Field | Effect |
|---|---|
| `policy.deadline_ms` | Refuse an over-budget estimate. Bound queue and execution with a watchdog. |
| `policy.max_quote_micros`, `policy.max_joules` | Reject missing rates and estimates above the cap. |
| `policy.prefer_cost` | Prefer lower estimated cost before latency and local preference. |
| `max_transfer_bytes` | Further limit aggregate binary responses, including chunks and stage payloads. Initial input is checked separately. |
| `policy.retry_once` | Permit a single retry of automatically placed text, embedding or decision work before output. Disabled under an energy cap. |
| `policy.require_signed` | Admit only slots with pinned public keys. |

`micros_per_second` uses millionths of the operator's currency. Per-stage
`billed_micros` applies that rate to observed occupancy, including startup.
Power is an estimate based on configured watts. No billing or metering
service is contacted. Price and energy caps apply at admission. Timeouts
cannot cancel work already executing on a disconnected machine. Callback
code must return promptly and must not re-enter the cluster.

After the first piece the stall watchdog uses three times the configured
`economics.p95_token_ms` or the observed p95 of up to 128 unsigned token
gaps once eight have been observed, with a 100 ms floor. A failed worker
enters exponential backoff from 2 to 64 seconds. An interrupted stream
returns `aborted` with its phase, emitted piece count and elapsed time.
Pieces are nonempty byte fragments. Empty-token emissions do not count.
The controller never replays partial output.

### Worker identity

On each worker run `praecise-worker --generate-key /secure/identity.pk8`
once. Store the printed public key in the controller node's `public_key`
and configure the profile's absolute `signing_key` path. The file is created
exclusively with mode 0600 on Unix. Distribute public keys independently.
Pinned slots sign each result even if the request omits `require_signed`.
Signed streaming buffers output until final verification. Expect a later
first visible token. Pin every stage and require signatures for a complete
chain. `Receipt::verify_chain` checks the challenge, keys, sequence and
stage links. Retain the expected task and boundary hashes independently
for offline checks. Signatures provide accountability for a worker's
statement. They cannot prove correct inference or hardware attestation.
Treat hashes of predictable prompts as potentially sensitive.

## Model profiles

| Engine | Task and output |
|---|---|
| `gguf` | `text` uses greedy continuation or `chat:true` for the model template. Chat returns the parsed `answer` alongside raw `text`. Streaming pieces are raw model output. `embed` accepts `instruction` and `inputs`. `decide` takes a [typed request](../docs/decide.md) in `request`. |
| `experts` | `experts` accepts a layer index and hidden float vector. Returns the routed layer result. |
| `flux2`, `flux3`, `zimage`, `qwen_image`, `qwen_edit` | `image` returns PPM. For a reference image supply packed RGB bytes at the requested size to a supporting model. |
| `wan`, `cosmos3`, `ltx` | `video` returns MP4. LTX profiles accept `distilled` and `upsample`. |
| `wan_text`, `wan_dit`, `wan_vae` | Explicit three-stage Wan text-to-video, single-transformer per-token timestep checkpoints only. |
| `trellis` | `mesh` accepts `width`, `height`, `seed` and packed RGBA input. Returns GLB using R512. |

For a media job use `--out NEW_FILE` and optionally `--input RAW_FILE` with
one request. Use `--hash-media` for repeated benchmark jobs that discard
binary results after hashing. A profile points to the local materialized
checkpoint. Use a manifest outside it. Generate it once from **all** files,
put its SHA-256 in `revision` and its absolute worker path in `manifest`.

```sh
praecise-worker --media-manifest /models/checkpoint >release.json
shasum -a 256 release.json
```

Media workers verify file hashes before loading. Avoid symlinks. Wan component
workers may retain only the model index, scheduler and component configs,
their assigned weights and the tokenizer on the text worker. All stages
share the same full manifest. The model loader validates required files.
Use matching `precision` across stages, normally `bf16` or `f32` for parity.

```json
{"model":"clip","remote":true,"route":["encoder","denoiser","decoder"],"task":{"kind":"video","prompt":"A small red boat","width":96,"height":64,"frames":9,"steps":3,"fps":24,"seed":11,"guidance":5}}
```

For `image` use the same sampler fields without frames or fps. Model-specific
constraints still apply. Supported task types describe dispatch paths.
See [tested coverage](../docs/cluster-results.md) before deploying a checkpoint.

For experts install the [expert controller](../docs/distributed-experts.md)
`praecise-route` beside the worker, use device `router`, and point `path` at
its trusted plan. Pin the plan's SHA-256 as `revision`. The router host must
independently allowlist any nested SSH aliases. Expert requests require
`remote:true` even for a local router. They operate on an exported MoE
layer. Full decoder layer cuts use the separate pipeline API.

## Optional Linux container

Install [container-worker.sh](container-worker.sh) beside the Linux CUDA
worker and use its absolute path as the plan's `program`. The script expects
an operator-provisioned Docker installation with NVIDIA CDI devices and a
locally installed compatible runtime image. Set `PRAECISE_WORKER_IMAGE`
in the worker launcher environment to a trusted immutable image digest
for deployment. The test default is `ubuntu:24.04` with pulling disabled.

The wrapper mounts the profile and its sibling `models/` directory read-only.
Use `/models/...` paths inside the profile. For signatures place the private
key at `PROFILE.key` and use `/run/identity` in the profile. The container
runs under the caller's UID and GID with networking off, a temporary
scratch directory and no added capabilities. It requests all CDI GPUs.
Limit GPU exposure at the operator level when sharing devices. The SSH
session stays outside the container. Keep Metal workers native.
