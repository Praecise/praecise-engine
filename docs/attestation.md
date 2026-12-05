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
