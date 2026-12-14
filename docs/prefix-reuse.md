# Prefix reuse in the batch engine

`BatchEngine` serves every running request from one context and a fixed pool of
sequence slots. When a request finishes, its slot keeps what it computed, and
the next request that shares a prefix with it starts where the two diverge
instead of at position zero. A multi-turn chat or an agent loop repeats the
whole conversation on every request, so this is the difference between
prefilling a few hundred tokens and prefilling tens of thousands.

The decisions live in `praecise_runtime::prefix_cache`, which is backend-free
and tested without a model. `batching.rs` acts on them.

## What can be rewound is read from the model

Whether a slot's cache can be cut back to a divergence is a property of the
model's memory, read from llama.cpp at load (`llama_model_is_recurrent`,
`llama_model_is_hybrid`, `llama_model_n_swa`, `llama_model_has_encoder`,
`llama_model_has_decoder`, `llama_model_is_diffusion`, and the GGUF's
`<arch>.attention.causal` and `<arch>.pooling_type`), never from the model's
name. The result is a `MemoryTraits`, and `MemoryTraits::reuse()` a `Reuse`:

| Memory | Examples | How a slot goes back to a shorter prefix |
|---|---|---|
| Attention (`Reuse::Trim`) | dense models; MoE models (experts do not change the cache); sliding-window models whose cache keeps every position | Trim every position past the divergence. |
| Sliding window holding only the window (`Reuse::Window`, `BATCH_SWA_FULL=0`) | Gemma 3 | Trim while the window before the divergence is still held (checked against `llama_memory_seq_pos_min`); otherwise restore a checkpoint of the window. |
| Recurrent state (`Reuse::Recurrent`) | Mamba, RWKV, gated delta nets, and every hybrid of recurrent layers with attention | Restore the deepest checkpoint at or below the divergence, then trim the attention part from there. |
| Encoder-decoder (`Reuse::EncoderOutput`) | T5-style models | The context holds one encoder output; a request whose encoder input and cache namespace match it skips the encoder pass. Such a model decodes one request at a time. |
| Bidirectional or pooled attention, and diffusion decoding (`Reuse::None`) | embedding and reranking GGUFs; masked-diffusion LLMs | Refused by `BatchEngine::spawn` with the reason. The engine generates text a token at a time from a causal cache, which these do not, and a prefix's states depend on what follows it, so nothing could carry over anyway. |

`plan_rewind` turns (kind, cached length, shared prefix, checkpoints held,
lowest live position) into `Keep`, `Trim`, `Restore` or `Reset`, and the engine
verifies each rewind against the cache before it relies on it.

## Where checkpoints go

A checkpoint is a copy of the part of a sequence's memory that cannot be
trimmed: `llama_state_seq_get_data_ext` with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`,
which is the recurrent state or the sliding window. Checkpoints cost memory, so
they go where a following request actually diverges: at the start of a chat
turn.

At load the engine renders a short probe conversation through the model's own
chat template and reads the control token that closes each turn (plus every
end-of-generation token); a turn starts right after one (`TurnEnds`). While
prefilling, a slot's prefill stops at each chosen turn start, so the snapshot
is taken exactly there. `checkpoint_cuts` always keeps the last turn start
(where the reply being generated begins, and where the next request re-renders
that reply, with its reasoning dropped or a stop sequence trimmed) and one
token before the prompt's end (an identical re-send then prefills a single
token), then earlier turn starts, latest first, at least 256 tokens apart.

## How many checkpoints memory affords

Checkpoints are host memory. At load the engine measures one checkpoint and
one token of KV on the live context, reads the host's free memory from the
backend device list, and gives checkpoints half of what is free past a reserve
(a tenth of total, at least 2 GiB), split across slots (`checkpoint_budget`),
at most 32 per slot or `BATCH_PROMPT_CHECKPOINTS` (0 turns them off).

Where the KV cache and checkpoints draw on the same memory (CPU serving,
integrated GPUs, Apple silicon, and superchips whose GPU reports the host's
memory as its own), a context too large to leave every slot its two most useful
checkpoints is recreated smaller until it does, never below a quarter of what
was asked or 8K tokens (`context_to_release`). On a discrete GPU the KV cache
lives in device memory and the two do not compete.

Both readings come from the backend's device list at load, so nothing is keyed
to a particular machine. An operator can override them:
`BATCH_CHECKPOINT_MEMORY=<bytes>` fixes the memory checkpoints may use across
every slot, and `BATCH_UNIFIED_MEMORY=1` (or `0`) says whether that memory is
shared with the KV cache.

## Reasoning and stop sequences

A slot's identity is the prompt as it was prefilled plus the tokens it
generated. The next request usually re-renders that reply differently: the
reasoning dropped by the template, a stop sequence trimmed, or the text
retokenized. The divergence then falls inside the last turn, and the engine
rewinds to it: attention models trim there, recurrent models restore the
last-turn-start checkpoint. `ChatMessage::reasoning_content` lets a template
that renders reasoning into history reproduce the previous turn exactly, so it
stays an exact prefix.

## Media

An image or audio attachment is part of the prompt's identity by content: the
SHA-256 of its bytes is its bitmap id, and each of its positions gets an
identity element derived from that hash (`media_ids`). A later request reuses
through an attachment only when it carries the same bytes at the same place,
and a reuse never ends inside one (`snap_out_of_media`). Multi-axis RoPE gives a
chunk a different number of KV positions than identity positions; `kv_pos`
translates between the two. Media chunks are evaluated one at a time
(`MtmdInputChunks::eval_chunk`), so chunks a slot already holds are never
re-encoded, and the text around them is prefilled in the ordinary batch.

## Cache namespaces

`GenerationConfig::cache_salt` is an opaque isolation key chosen by the caller.
A slot's cache is tagged with the namespace it was filled under (`Namespace`),
and a request only matches slots of its own namespace. When nothing is
reachable, it takes an empty slot before any other namespace's cache, then the
least recently used one, so whether a prompt under another key is resident
changes neither what is reused nor where the request lands, and cannot be read
from time to first token. Unset, requests share one namespace.

## What a result reports

`InferenceResult::cached_tokens` is the number of prompt tokens the request took
from the cache instead of prefilling. A request with `commitment_k` set gets its
top-k logit commitment from the batch engine, one record per generated token,
speculative rows included. The minimum `k` is 4 (`toploc::MIN_COMMITMENT_K`); a smaller request is raised to it, and a verifier refuses a commitment whose `k` is outside 4 to 64, whose steps carry other than `k` logits, or whose emitted token is not in the recomputed top-k at its step. A prompt that ends in a media chunk takes its first
logits from a row the engine cannot read, so such a request returns no
commitment rather than a partial one.

## Streaming never waits on a reader

Each sequence streams through `StopStream::nonblocking()`. A chunk the
receiver's channel cannot take yet is queued for that sequence alone and
retried every step. A receiver more than `STREAM_BACKLOG_LIMIT` (1 MiB) behind
ends its own request with an error, and a finished request's result is
delivered once its stream has been fully taken, or after 60 s. One slow reader
never holds back the scheduler thread.

A request may also set `GenerationConfig::reasoning_tx`: the model's reasoning
is then delivered there as it is produced, kept apart from the answer on
`token_tx`, instead of only in `InferenceResult::thinking` at the end. It is
held and retried the same way, and a reasoning receiver that goes away ends
only the reasoning stream. The speculative and layer-pipeline decode paths honour
the same field.

## A bounded request queue

`BatchEngine::submit` never blocks and never queues without bound. Behind the
running sequences at most one slot's worth of requests may wait (each holds its
whole prompt and any media bytes); past that, `submit` returns
`Error::QueueFull` and the caller's admission decides whether to hold or shed.

## What is billed

`InferenceResult::output_tokens` counts the tokens the model generated. When a
reasoning budget runs out the engine forces the block's close marker into the
output; those tokens appear in the text and in the commitment's steps, but are
not counted as generated.

## Measured

One small GGUF per memory kind, served on CPU with 4 slots and a 4096-token
context, greedy decoding, 12 output tokens. Every request was also sent to a
second engine that had never seen it, and the two answers were compared token
by token through their top-8 logit commitments; a difference is accepted only
as a near tie (the other engine's token within 1.0 logit of the top), which is
the spread two runs of an identical prompt show with nothing reused.
`cached` is the prompt tokens not prefilled, out of the prompt's length.

| Memory kind (model) | identical re-send | exact extension | divergence at a turn boundary | same prompt, other namespace | prompt tokens saved |
|---|---|---|---|---|---|
| dense (Qwen3 0.6B) | 171 / 172 | 183 / 188 | 168 / 192 | 0 / 172 | 690 of 1208 |
| sliding window (Gemma 3 270M) | 164 / 165 | 176 / 182 | 165 / 185 | 0 / 165 | 670 of 1161 |
| hybrid gated delta net (Qwen3.5 0.8B) | 170 / 171 | 182 / 187 | 163 / 191 | 0 / 171 | 678 of 1201 |
| Mamba (130M) | 163 / 164 | 175 / 182 | 163 / 181 | 0 / 164 | 664 of 1153 |
| RWKV-7 (0.1B) | 163 / 164 | 175 / 180 | 163 / 182 | 0 / 164 | 664 of 1150 |
| MoE (Granite 3.1 1B-A400M) | 168 / 169 | 180 / 187 | 169 / 189 | 0 / 169 | 686 of 1190 |
| vision (SmolVLM 256M) | 303 / 304 | 305 / 311 | 304 / 323 | 0 / 304 | 1222 of 2280 |
| hybrid vision (Qwen3.5 0.8B + projector) | 183 / 184 | 185 / 190 | 176 / 204 | 0 / 184 | 720 of 1443 |
| encoder-decoder (Flan-T5 small) | 185 / 185 | 0 / 191 | 0 / 200 | 0 / 185 | 185 of 1251 |
| embedding (EmbeddingGemma 300M) | refused at spawn | | | | n/a |

On the encoder-decoder model what carries over is the encoder output itself:
an identical input skips the encoder pass entirely (so it reuses the whole
prompt, not all but one token), and any other input, an extension included,
reuses nothing, because a bidirectional encoder's output for a prefix depends
on what follows it. Another namespace sending the same input re-encodes.

The same image replaced by a different one reused exactly the text before it
on the attention model (155 of 304) and nothing on the recurrent one, which
keeps no checkpoint below the image. Two conversations served together
answered as each did alone on every model. A build whose trim reports success
without removing the stale positions fails the same test on its first
divergent request.

## Persistent prefix store on a real model (measured, 5 Dec 2026)

Hardware: NVIDIA GB10 DGX Spark (20-core Arm, 121 GB unified memory, driver 580.178.04, CUDA 13.0), bundled llama.cpp b88457d, all layers on the GPU, context 24576 per sequence, 2 sequences. Model: Inkling 2 Mini IQ4_NL (ggml-org, 17.6 GB, sha256 `cbdf3fa9...2a81af4`). Example: `praecise-runtime/examples/prefix_measure.rs`; raw numbers in `evals/spark-measure/`.

Result: **the store did not engage on this model.** `save_prefix` fails on Inkling ("a model with recurrent layers and sliding-window attention cannot be exported from a context with a KV stream per sequence", from llama.cpp's sequence-state export). `prefill_cached` treats a failed save as a lost entry, not a failed request, so the run was a correct cold prefill with 0 entries stored and 0 tokens restored. Nothing was saved, so no saving was measured.

What was measured:

| prefix tokens | cold prefill (whole prompt) | `prefill_cached` miss | second call through a reopened store |
|---|---|---|---|
| 2000 (prompt 2013) | 1.52 s (1327 tok/s) | 1.73 s | 1.74 s, 0 restored |
| 20000 (prompt 20013) | 28.79 s (695 tok/s) | 28.96 s | 28.88 s, 0 restored |

The cold figures are the time a restored prefix would replace. The failed save costs about 0.2 s at 2000 tokens and 0.2 s at 20000; the restore path (blob read plus restore) is not measured.

Output equality: against a cold prefill with the same split (prefix block, then the rest) the store path gave bit-identical logits and the same 32 greedy tokens, as it must when nothing is restored. Against a single-call cold prefill the logits differ by up to 1.54 (2000 tokens) and 0.0 (20000 tokens), and the greedy text differs at 2000 tokens: the split of a prefill into batches changes the numerics on this model, independent of the store. A comparison of restored against cold output therefore needs the split-cold control used here.

Not done: the same measurement on a model whose state can be exported (a plain-attention model), and Inkling with a unified KV context (`LlamaContextParams::with_kv_unified`, untested hypothesis for the export error). Qwen4-35B-A3B was not downloaded (the link to Hugging Face gave about 4 MB/s).

## Persistent prefix store on a plain-attention model (measured, 5 Dec 2026)

Hardware: GB10 DGX Spark as above, bundled llama.cpp b88457d, all layers on the GPU, context 24576, 2 sequences. Model: Qwen3 4B Instruct 2507 Q4_K_M (unsloth, 2.5 GB, revision `a06e946b`, sha256 `3605803b...bc4c67e597` equals the Hugging Face lfs oid). Raw data: `evals/spark-measure/prefix-qwen3-4b.json`. The store engaged: the state export that failed on Inkling works here.

| prefix tokens | blocks saved | tokens restored | cold prefill (whole prompt) | store hit (restore + remaining tokens) | store miss (prefill with save) | store size |
|---|---|---|---|---|---|---|
| 2000 (prompt 2012) | 1 (at 1792) | 1792 | 0.24 s (8261 tok/s) | 0.57 s | 0.79 s | 264 MB |
| 20000 (prompt 20012) | 1 (at 19968) | 19968 | 4.77 s (4194 tok/s) | 6.11 s | 11.86 s | 2.94 GB |

Output equality: restored generation (32 greedy tokens) equals the cold generation at both sizes, and the question asked second gave the same result. Logits after a hit are bit-identical to a cold prefill split at the same point at both sizes. Against the unsplit cold prefill they are bit-identical at 20000 and differ by at most 0.69 at 2000 (generation still identical).

Time: on this model and GPU the restore did not save time. A hit took 2.4x the cold prefill at 2000 tokens and 1.3x at 20000, because the GPU prefills this 4B model at 4000 to 8000 tok/s and the restore path (read of the blob from the store, host-to-device copy) costs more than that. Saving the block costs 0.55 s at 2000 tokens and 7.1 s at 20000 on top of the cold time. The blob was read from the page cache (the files had just been written), so a hit from a cold disk would be slower. The restore pays off only where prefill is slower than the restore: a larger model, a slower backend, or a long prefix on CPU.

Caveats: one run, one text; Ergo (ds4 serving) was running on the same GPU, with no established connections on its port and 0 percent GPU utilisation before the run, so timings may be affected by sharing the memory bus. Inkling with a unified KV context is still untested.

## Save or skip: the cost of the write

A checkpoint costs time when it is written: the state is exported from the context and written to
disk. In the 5 Dec 2026 run a miss with its save took 0.79 s against 0.24 s cold at 2,000 tokens,
and 11.86 s against 4.77 s at 20,000. The write is repaid only if later hits save more than it
cost, and on that model a hit was slower than the cold prefill, so no number of hits repays it.

`save_decision(prefix_tokens, restore_rates, save_rates, displaced_s)` is a pure function:

```
bytes     = prefix_tokens * state_bytes_per_token
per_hit   = prefix_tokens / prefill_tokens_per_s * safety_margin  -  bytes / restore_bytes_per_s
write     = bytes / save_bytes_per_s
save  iff  per_hit > 0  and  expected_hits * per_hit > write + displaced_s
```

`SaveRates` carries the measured save rate, the bytes of state per token and the number of later
hits expected before the entry is evicted. `displaced_s` is the time later requests lose because
entries were evicted to make room; the store passes 0, since it does not know what a later request
would have saved by an evicted entry. Rates are set with `PrefixStore::with_save_rates`, beside
`with_rates`. Without both, or with rates that are zero, negative or not finite, every checkpoint
is written as before. A checkpoint left unwritten is counted by `unsaved_by_policy`. `RestorePolicy::Always`
writes regardless; `Never` writes nothing once save rates are set.

The unit tests check the measured cases: at 2,000 and at 20,000 tokens the decision is Skip whatever
the expected hits, and for a model that prefills at 4 tokens a second one expected hit is enough to
Save. `expected_hits` is the caller's estimate; nothing here measures it.

## Restore or recompute: the cost model

Restoring a stored prefix is not always faster than prefilling it again. The measurement above shows it: on the 4B model a hit took longer than a cold prefill. `PrefixStore::lookup` therefore asks a policy (`RestorePolicy`: `Always`, `Never`, `CostModel`; default `CostModel`) before it reads a blob.

`restore_decision(state_bytes, prefix_tokens, rates)` is a pure function:

```
load_time      = state_bytes / restore_bytes_per_s
recompute_time = prefix_tokens / prefill_tokens_per_s
restore  iff  load_time < recompute_time * safety_margin
```

Rates are set with `PrefixStore::with_rates`. Without rates, or with rates that are zero, negative or not finite, the model has nothing to go on and the hit is restored. A skipped hit stays in the store and is counted by `skipped_by_policy`.

Which bandwidth to feed it: the end-to-end restore rate (read, decode, import into the context), measured with a real restore. The raw storage read rate from the hardware probe (7.55 GB/s on the Spark) is an upper bound and overstates it. In the 5 Dec 2026 run a 2.94 GB state restored in about 6.1 s, roughly 0.48 GB/s end to end. Fed the probe's 7.55 GB/s the model would pick Restore for that case and be wrong; a unit test pins this.

Cases the unit tests check (numbers measured on 5 Dec 2026, GB10 Spark, Qwen3 4B Q4_K_M, 20000-token prefix):

| case | state | prefill | load | recompute | decision |
|---|---|---|---|---|---|
| 4B, measured | 2.94 GB | 4194 tok/s (cold 4.77 s) | about 6.1 s | 4.76 s | Recompute (matches the measured hit of 6.11 s) |
| Ergo-like, assumed | about 1 GB (assumed) | 4 tok/s | about 2.1 s | 5000 s | Restore |

The Ergo-like row is arithmetic on an assumed state size and a prefill rate quoted from earlier notes, not a measurement. Whether restore pays off at Ergo scale is unmeasured, as is the restore throughput on that machine. The literature points the same way (CacheBlend reports restore losing on a fast small model and winning on a slow or long one); those are the source's own figures and were not reproduced here.
