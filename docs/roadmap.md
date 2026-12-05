# Roadmap: native expert store

Everything here is **planned, not measured**. Gains quoted are the cited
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

Not planned: cross-node expert parallelism (needs datacentre fabric),
Pre-gated MoE, SwapMoE, QTIP/AQLM kernels for now.

Unverified: GPUDirect Storage on GB10, independent 2-bit MoE expert quality
comparisons.
