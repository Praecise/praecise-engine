# Roadmap: native expert store

Everything above the section "Built, not measured on hardware" is **planned, not
measured**. Gains quoted are the cited
authors' own claims on other hardware; none is a Praecise result. The goal is to
replace the ds4 wrapper step by step with an engine-owned expert store, each
step measured on the Spark against ds4 on the same file before any speed is
claimed. Reference: standalone ds4 on Ergo, 1.39 tokens/s decode.

Whole-layer prefetch is off by default in ds4, and Bevy found prefetch can hurt
when a cache exists: measure before building prefetch.

1. **Resident dense weights plus a right-sized expert cache.** Acceptance: the
   native store reaches ds4's tokens/s on Ergo. Sources: llama.cpp expert cache
   https://github.com/ggml-org/llama.cpp/pull/29887 (about 10% of expert bytes
   gave 1.57x to 2.2x); ds4 https://github.com/antirez/ds4
2. **Cross-session batching** (requests with overlapping experts share loads;
   a batch reads the union of its experts once per layer). Acceptance: a batch
   of 8 shows aggregate throughput above 5x one stream, or a note says why not.
   Source: Bevy https://arxiv.org/abs/2611.04794 (up to 3.46x over llama.cpp).
3. **Learned cache policy with per-layer sizes.** Acceptance: hit rate and
   tokens/s on live decode against LRU (trace replay is not evidence). Sources:
   FlashMoE https://arxiv.org/abs/2601.17063 (51% better hit rate than LRU/LFU);
   MoE-CORE https://arxiv.org/abs/2610.01950; reproducibility caution
   https://arxiv.org/pdf/2608.07911
4. **Contiguous per-expert layout with io_uring and O_DIRECT reads.**
   Acceptance: SSD bandwidth used and tokens/s against the ds4 reads. Sources:
   LLM in a flash https://arxiv.org/abs/2312.11514; ds4 SSD streaming
   https://raw.githubusercontent.com/antirez/ds4/main/docs/SSD_STREAMING.md
5. **Speculative decoding to amortise expert loads.** Acceptance: tokens/s with
   and without, same output. Sources: SpecMoEOff https://arxiv.org/html/2508.21706v2;
   MoE-SpeQ https://arxiv.org/abs/2511.14102
6. **Low-bit fallback on a miss.** Acceptance: speed gain together with a
   quality evaluation; none exists yet for the 2-bit Ergo file. Source: HOBBIT
   https://arxiv.org/abs/2411.01433
7. **Lookahead-aware eviction** (pairs with step 5). Acceptance: fewer expert
   loads than LRU at identical output. Source: Expert Eviction
   https://arxiv.org/abs/2611.15842
8. **WAN activation pipeline with local KV.** Acceptance: stage chain output
   bit-exact against a single process (met on one machine, see
   [stages.md](stages.md)), then a cross-machine measurement. Latency per token
   is stages times round trip, so concurrency and speculation are what make it
   useful. Sources: Petals https://arxiv.org/abs/2312.08361; Parallax
   https://arxiv.org/html/2509.26182v1; Shard https://github.com/leyten/shard/wiki

[Cross-node expert parallelism](distributed-experts.md) has been tested
on one exported layer. Pre-gated MoE, SwapMoE and QTIP/AQLM kernels
remain outside the current plan.

Unverified: GPUDirect Storage on GB10, independent 2-bit MoE expert quality
comparisons.

## Research directions

External results come from the linked papers and documentation.
Local experiments are identified separately.

2. **Hardware-aware auto-placement and quant choice.** Built, not measured on
   target devices (docs/hardware-probe.md). Probe-driven: memory, SSD and link
   are measured, not read from tables.
   Acceptance: predicted vs measured tokens per second on reference GPU and
   CPU workers, no out-of-memory. Sources: llama.cpp auto-fit
   https://github.com/ggml-org/llama.cpp/pull/16653; llmfit
   https://docs.rs/crate/llmfit/0.9.7; Petals https://arxiv.org/abs/2312.08361.
3. **Verifiable inference.** Prototype built, not measured
   (docs/attestation.md). Sampled redundant re-execution of single stages with
   a weight digest in the record, a chain digest, a replay verifier and a
   seeded sampler, tested on fakes only; zkML skipped. Bit-exactness is
   established only on one machine, not across GPU types. Acceptance: same-GPU
   replay over 100 runs, cross-process replay on the Ergo stage chain, then a
   second machine; inject a one-bit fault and see it caught. Sources: TOPLOC
   https://arxiv.org/abs/2501.16007; VeriLLM https://arxiv.org/abs/2509.24257;
   batch invariance
   https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference.
4. **Speculative decoding for SSD-offloaded MoE.** Research, not measured.
   Verdict: prototype after expert-cache counters exist. Unknown whether Ergo
   has an MTP head. Acceptance: draft length 1-3, accepted tokens per step and
   experts loaded per committed token, output identical to greedy. Sources:
   AcceptMoE https://arxiv.org/pdf/2608.02989; verification expert union
   https://arxiv.org/pdf/2610.34721; DeepSeek-V3 MTP
   https://arxiv.org/pdf/2412.19437.
5. **Router-statistics mixed precision for experts.** Research, not measured.
   Verdict: research only; collect per-expert routing counts now. Acceptance:
   routing skew over 200 prompts, then perplexity of uniform vs allocated bits
   on a small MoE at equal size. Sources: HOBBIT
   https://arxiv.org/abs/2411.01433; MxMoE https://arxiv.org/abs/2505.05799;
   GEMQ https://arxiv.org/pdf/2605.23078.
6. **Disaggregated prefill/decode with KV transfer.** [Bidirectional Metal and
   CUDA handoffs](cluster-results.md) passed on a small GGUF model.
   Layer pipelines retain their own per-stage KV.
   Chunked pipelined prefill across stages is a separate small prototype.
   Acceptance: ship a 4K-token KV to a CPU worker and compare with local recompute;
   2-stage chunked prefill vs sequential. Sources: Prefill-as-a-Service
   https://arxiv.org/abs/2604.15039; PDD https://arxiv.org/pdf/2609.13161;
   Dynamo
   https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving.

## Built, not measured on hardware

1. **Persistent and shared prefix/KV cache.** Built: the prefix store
   (docs/model-backend.md, "The prefix store"), exposed through optional
   `ModelBackend` methods, with a llama.cpp adapter over the KV-transfer blob,
   a ds4 adapter over ds4's session payload, and a budget from `BudgetManager`. Tested with a deterministic fake backend
   (restored prefix continues identically to a cold run; a corrupted blob or
   another model digest is a miss). Not measured: hit rate and prefill time
   saved on a real model; neither adapter has run against real weights. To measure on the Spark: the same 2000-token prefix twice with
   two different questions, second-run prefill time against cold, outputs
   identical; llama.cpp restore on a model with recurrent or per-stream KV;
   disk use and eviction under a real cap; then the stage chain, one snapshot
   per stage, bit-exact. Sources: LMCache https://arxiv.org/abs/2510.09665;
   Mooncake https://www.usenix.org/conference/fast25/presentation/qin; SGLang
   RadixAttention https://arxiv.org/abs/2312.07104.

2. **Typed decisions from any instruct model** (`decide`). Built: option logits
   read at the answer position in one forward pass, softmax with an optional
   temperature, cyclic option rotation averaged in log space, shared-state
   prefill through the prefix store, a System One shaped request and response,
   and a domain-separated decision digest. Tested with a toy backend whose logits
   are a function of the text (probabilities sum to 1, a planted position bias is
   removed by a full rotation, shared state prefills once, the digest changes with
   each input). Measured on Gemma 4 E2B, E4B and 12B (own 152 questions, CPU): accuracy against
   generate-and-parse, order-flip rate before and after rotation, calibration, cost
   of rotation and of shared state; see docs/decide.md. Not measured: GPU speed,
   other model families, the 12B readout-position hypothesis. Not built: the label-prior correction and the rotation
   stopping rule of the AnyJev report. docs/decide.md. Sources: AnyJev
   https://arxiv.org/abs/2610.00831; Jev System One https://docs.typesafe.ai.
