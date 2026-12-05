# Stage attestation

Engine-side primitives for checking that a node ran a stage of a model the way
it said. Module `praecise_runtime::attestation`. No network code and no payment
logic: sending records, challenging nodes and any penalties belong to the
network layer (Tenzro).

## What is built

- `StageAttestation`: model digest (hash of the weight files via
  `model_digest_of_files`, or a digest the catalog supplies), layer range,
  position of the first row, hash of the input hidden state, hash of the
  output hidden state, backend id and version, a hardware label, and a
  determinism flag (`BitExact` or `Off`).
- Tensor hash: SHA-256 (the hash this crate already uses), domain separated,
  over a `u64` element count and each `f32` as its IEEE-754 bits in
  little-endian order. NaN payloads and the sign of zero count.
- `chain_digest` / `extend_chain`: `H(prev || record digest)` from an all-zero
  start. Altering, dropping, adding or reordering a stage changes it, which
  localises a fault to the first stage whose record differs.
- `verify_stage(runner, model_digest, env, attestation, input, claimed_output,
  policy)`: checks the replay is like for like, runs `forward(pos0, input)` on
  the replaying stage and compares with the claimed output.
- `SpotCheckSampler`: seeded, reproducible choice of `(request, stage)` pairs
  at a rate in parts per million. Same seed, rate and pair give the same answer
  anywhere.

## Compare policy

`Exact` (default): every output element equal bit for bit, and the backend id,
backend version and hardware label equal to the attestation's. Anything else is
`Incomparable`, not a pass.

`Tolerance { max_abs, max_ulp }` is an explicit opt-in for replays on other
hardware. An element passes if its absolute difference is at most `max_abs` or
its ULP distance at most `max_ulp`; NaN never passes. A pass is
`WithinTolerance(stats)` (first differing index, count, max abs difference, max
ULP), never `Match`, so it cannot be mistaken for bit equality. Choosing the
bounds is the caller's decision and is not calibrated here.

Outcomes: `Match`, `WithinTolerance`, `Mismatch { first_diff_index,
max_abs_diff, stats }`, `Incomparable { reason }`. `Incomparable` covers
determinism off (either side), a different layer range or model digest, an
input or claimed output that does not hash to the attestation, a length
difference, and a replay that failed to run.

## What a Match proves

Only that the replay on this backend and hardware produced the same bits the
producer claimed, for that input. It does not prove:

- the weights are the right ones, beyond the digest the producer put in the
  record; the verifier must hold the same digest from a source it trusts;
- the input was the true output of the previous stage; the chain digest binds
  the sequence of records, and the previous stage's own check covers that link;
- that unsampled calls were honest; sampling gives a probability, not a
  guarantee;
- that two nodes are independent: colluding nodes, or nodes with the same
  fault, agree;
- anything across GPU types. Cross-GPU bit-exactness is unverified. Until it is
  measured, pin the verifier to the producer's hardware class, or use the
  tolerance policy and read the statistics.

Sampling temperature does not matter at this level because stages exchange
hidden states, not sampled tokens. Checking the last stage's logits works the
same way; the sampled token is not covered.

A stage with KV state must hold the earlier positions before a replay at
`pos0 > 0`; `verify_stage` only calls `forward`. Economics (sampling rate
versus cost, penalties) are left to Tenzro.

## Tests

Fakes only: `FakeStage` for the deterministic case, and a wrapper that flips
the last mantissa bit on alternate calls for the nondeterministic case.
Mismatch is detected with the right index; determinism off is `Incomparable`;
the chain digest changes on alteration, reorder and removal. One ignored test is
a placeholder for the Spark.

## What the Spark window must measure

1. Same-GPU replay determinism: one Ergo stage (10:11) attested once and
   replayed 100 times with `Exact`; report matches out of 100.
2. Cross-process replay on the Ergo stage chain: produce in one process, replay
   in another (the tenzro-stage layout), `Exact`; then inject a one-bit change
   and confirm `Mismatch` at the right index.
3. Replay cost against the stage's original cost, for the cost of verifying 1
   in N calls.
4. Only then a second hardware class, with `Exact` and `Tolerance`, reporting
   the statistics.

## Measured on a real model (5 Dec 2026)

Hardware: NVIDIA GB10 DGX Spark, driver 580.178.04, CUDA 13.0, bundled llama.cpp b88457d, GPU. Model: Inkling 2 Mini IQ4_NL (24 layers, vocabulary 200058). Example: `praecise-runtime/examples/attest_measure.rs`; raw record in `evals/spark-measure/`.

The whole network is one stage (layers 0..23). A step is one stage call: step 0 runs the 213-token prompt at position 0, step k runs the one greedy token chosen after step k-1; the output is the full logit vector of the last token. Record and replay use the same path (rebuild the context from the transcript with one prefill, then run the step's tokens). 25 steps were recorded in 6.5 s.

- Replay with `ComparePolicy::Exact`: **25 of 25 Match**, bit for bit, in the same process on the same GPU; the chain digest of the replayed records equals the recorded one. Replaying every step plus recomputing its record took 12.9 s (the two forwards per step).
- Tampered records, stage 12: one logit changed by 1 ulp and re-attested: Mismatch under Exact, WithinTolerance under `Tolerance{max_abs 1e-3, max_ulp 4}`. Top logit changed by +0.5 and re-attested: Mismatch under both. Output changed but the original record kept, or the record's output hash edited: Incomparable (ClaimedOutputHashDiffers). Input changed: Incomparable (InputHashDiffers). Replayer with another model digest: Incomparable (ModelDiffers). Untampered control: Match.
- Chain digest: editing one record, or swapping two records, changes it.
- Spot check at 250000 ppm (seed 7): stages 4 and 9 of 25 were selected (2 of 25, replayed in 0.5 s), both Match. The tampered stage 12 was not selected, so a 25 percent sample missed that one tamper; at 1000000 ppm all 25 are selected.

Caveats: one process, one machine, one run; a replay on a different GPU, driver or batch split was not tried and would not be expected to match bit for bit. When a step is replayed by rebuilding the context in a different batch split than it was recorded with, logits differ by up to about 0.5 on a small model (seen in a dry run on SmolLM2-135M), so exact replay needs the same execution path. The model digest passed was the verified Hugging Face sha256 of the file, not `model_digest_of_files`.
