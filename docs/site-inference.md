# Connect a site gateway to Praecise Cluster

For a standalone application, use the [Cluster CLI or Rust API](../praecise-cluster/README.md).
For a shared site, a gateway can admit an inference request and delegate
execution to a resident controller. The adapter is optional and opens no
network socket. It runs as a child of the gateway.

| Decision | Owner |
|---|---|
| Which machines belong to this site, which credentials may act and how many jobs may run | Furcate or the operator's own control plane |
| Which eligible worker can serve the model within its context, memory and time budgets | Praecise Cluster |
| How to tokenize, load weights and execute the graph on CPU, Metal or CUDA | Praecise Engine |
| Which people may view approved model summaries | The site's management console |

## Choose the controller

The instructions below use [Cluster Community](../praecise-cluster/README.md).
The separate commercial advisor speaks the same version 1 protocol for
single-turn text. Its operator policy can further narrow a gateway request.
Keep the plan and policy together. If a managed deployment refuses a request,
investigate the scope or capacity instead of falling back to a controller
without that policy. See [the edition guide](editions.md).

## Connect

Build the [controller and workers](../praecise-cluster/README.md#build).
Set up one plan per authorized pool. Do not start a separate worker for
weights already served by another application unless you have reserved
memory for both. A site can assign the same machine limit to several
providers. Keep native admissions separate from worker principals and
model aliases. Rivier Stacks reads the native roster for managed fleet
usage. It receives no placement authority from a model quote.
[Furcate's hosted guide](https://github.com/furcateresearch/furcate/blob/main/hosted/README.md#praecise-cluster)
describes the gateway configuration.

To test independently, start `praecise-cluster /opt/inference/plan.json --advisor`
and send one JSON object per line. This example uses the local slot in
the Cluster guide. Keep the process open to reuse weights.

```json
{"version":1,"model":"demo","prompt":"Describe a photon.","max_tokens":64,"deadline_ms":10000,"allowed_nodes":["local"],"remote":false,"require_signed":false,"quote_only":true}
```

With `quote_only` set, the response contains an admission estimate in
milliseconds. No worker starts or receives the prompt. After site admission,
send a request with `quote_only` set to false. The controller checks placement
again. A successful response includes `text`, `device`, `signed`,
`estimate_ms` and `elapsed_us`. A refusal returns `ok:false`. Never replay
an ambiguous request automatically. A quote reserves no capacity.

The interface accepts one user turn, greedy decoding and at most 4,096
output tokens. Use an instruct GGUF with a working chat template. The
model's template renders the user turn with thinking disabled. The adapter
returns parsed answer text and rejects empty answers, template failures
and tool calls. No caller-supplied program, credential, file, node address,
stage sequence, settlement or sampling parameters are accepted.

## Scope and trust

The gateway fixes the model, allowed node names, deadline and signature
policy. The controller independently checks the plan and SSH allowlist.
Remote eligibility requires explicit per-request consent and pinned signatures.
Without consent a local worker must be available. A signature authenticates
the worker statement. It does not certify the physical device or answer quality.

For a new deployment, test an approved alias, a denied alias, a closed site
and a cold model. Compare a warm completion with the estimate. Calibrate
startup and prefill separately. [Measured examples](cluster-results.md)
show why a second device can improve throughput while adding latency.
Full KV, expert and media routes remain available through the standalone API.

## Local integration check

A development run on Apple silicon used the
[MiniCPM5 1B Q4_K_M release](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF/tree/5385560dd3e232bcc3577fd9442c332cad2facbd)
with a 1,024-token context, four CPU threads and a pinned Metal worker.
It exercised the open and Enterprise hosted gateways separately. Each
returned two nonempty, signed completions. A read-only Stacks client saw
the measurements for the assigned alias and no entries for an unassigned
one. This checks integration on a local device. See the separate
[direct worker measurements](cluster-results.md) for remote CUDA.

To repeat, use the local worker example with signing enabled, set
`require_signed` to true and keep `allow_remote` false. Check the plan,
start the gateway, then submit this body twice with a gateway credential
to `POST /v1/chat/completions`. Use the alias from your configuration.

```json
{"model":"advisor","mode":"fast","messages":[{"role":"user","content":"Write a single sentence about birds."}],"max_tokens":12,"stream":false}
```

Check that each answer contains text. Read `GET /v1/compute` with the
observer credential. Confirm `last_signed` is true, `last_device` is
`metal` and both durations are positive. Try the POST as the observer
and expect 403. With the gateway credential, try an unassigned model,
reasoning mode and remote consent separately. Each should return 400.
Use synthetic prompts and keep the credentials out of logs.
