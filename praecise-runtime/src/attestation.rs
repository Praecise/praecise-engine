//! Stage attestation: a hash-level record of what one stage of a model chain
//! computed, a chain digest across stages, a replay verifier, and a
//! deterministic spot-check sampler. Engine-side primitives only; no network
//! and no payment logic. See `docs/attestation.md` for what a match does and
//! does not prove.
//!
//! Hashing is SHA-256 (the hash the rest of this crate uses), domain
//! separated, over canonical bytes: every `f32` as its IEEE-754 bit pattern in
//! little-endian order, preceded by the element count as a `u64`. NaN payloads
//! are hashed as they are, so two different NaNs differ.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

use crate::ds4::stage::StageRunner;
use crate::model_backend::LayerRange;

const TENSOR_DOMAIN: &[u8] = b"praecise/stage-attestation/tensor/v1";
const RECORD_DOMAIN: &[u8] = b"praecise/stage-attestation/record/v1";
const CHAIN_DOMAIN: &[u8] = b"praecise/stage-attestation/chain/v1";
const MODEL_DOMAIN: &[u8] = b"praecise/stage-attestation/model-files/v1";
const SAMPLE_DOMAIN: &[u8] = b"praecise/stage-attestation/spot-check/v1";

/// A 32-byte SHA-256 digest, serialized as lowercase hex.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Digest32(pub [u8; 32]);

impl Digest32 {
    /// The digest every chain starts from.
    pub const GENESIS: Self = Self([0; 32]);

    /// Lowercase hex.
    #[must_use]
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }
}

impl fmt::Debug for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest32({})", self.to_hex())
    }
}

impl fmt::Display for Digest32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for Digest32 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Digest32 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        let bytes = hex::decode(&text).map_err(serde::de::Error::custom)?;
        let arr: [u8; 32] = bytes
            .try_into()
            .map_err(|_| serde::de::Error::custom("a digest is 32 bytes"))?;
        Ok(Self(arr))
    }
}

/// Domain-separated SHA-256 of an `f32` tensor over its canonical bytes.
#[must_use]
pub fn hash_tensor(data: &[f32]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(TENSOR_DOMAIN);
    h.update((data.len() as u64).to_le_bytes());
    for v in data {
        h.update(v.to_bits().to_le_bytes());
    }
    Digest32(h.finalize().into())
}

/// Identity of the weights: SHA-256 over the files in the order given, each
/// as its file name, its length and its content hash. The order is part of the
/// identity, so pass shards in a fixed (for example sorted) order. A catalog
/// that already publishes a digest should pass that instead of calling this.
///
/// # Errors
/// When a file cannot be read.
pub fn model_digest_of_files(paths: &[&Path]) -> std::io::Result<Digest32> {
    let mut outer = Sha256::new();
    outer.update(MODEL_DOMAIN);
    outer.update((paths.len() as u64).to_le_bytes());
    for path in paths {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let mut file = std::fs::File::open(path)?;
        let mut inner = Sha256::new();
        let mut len = 0u64;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            inner.update(&buf[..n]);
            len += n as u64;
        }
        outer.update((name.len() as u64).to_le_bytes());
        outer.update(name.as_bytes());
        outer.update(len.to_le_bytes());
        outer.update(inner.finalize());
    }
    Ok(Digest32(outer.finalize().into()))
}

/// Whether the producing backend promised bit-reproducible output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeterminismMode {
    /// Same binary, same hardware class, fixed kernels and reduction order:
    /// the same input gives the same bits. A promise by the producer, checked
    /// only by replay.
    BitExact,
    /// No such promise. Hashes of the activations are not comparable.
    Off,
}

/// What one stage computed, by hash. Carries no activations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAttestation {
    /// Identity of the weights (file hash or catalog digest).
    pub model_digest: Digest32,
    /// Layers the stage ran.
    pub layer_lo: u32,
    /// Last layer, inclusive.
    pub layer_hi: u32,
    /// Absolute position of the first input row.
    pub pos0: u32,
    /// Hash of the input hidden state (see [`hash_tensor`]).
    pub input_hash: Digest32,
    /// Hash of the output hidden state.
    pub output_hash: Digest32,
    /// Backend that ran the stage, for example `ds4`.
    pub backend_id: String,
    /// Backend build or version string.
    pub backend_version: String,
    /// Hardware class label, for example `gb10-cuda`. Free text set by the
    /// operator; an exact replay needs the same label.
    pub hardware: String,
    /// Determinism promise of the producer.
    pub determinism: DeterminismMode,
}

impl StageAttestation {
    /// Attest one executed stage from its input and output tensors.
    #[must_use]
    pub fn new(
        model_digest: Digest32,
        range: LayerRange,
        pos0: u32,
        input: &[f32],
        output: &[f32],
        env: &ExecutionEnv,
    ) -> Self {
        Self {
            model_digest,
            layer_lo: range.lo,
            layer_hi: range.hi,
            pos0,
            input_hash: hash_tensor(input),
            output_hash: hash_tensor(output),
            backend_id: env.backend_id.clone(),
            backend_version: env.backend_version.clone(),
            hardware: env.hardware.clone(),
            determinism: env.determinism,
        }
    }

    /// Canonical digest of the record (not of the activations).
    #[must_use]
    pub fn digest(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(RECORD_DOMAIN);
        h.update(self.model_digest.0);
        h.update(self.layer_lo.to_le_bytes());
        h.update(self.layer_hi.to_le_bytes());
        h.update(self.pos0.to_le_bytes());
        h.update(self.input_hash.0);
        h.update(self.output_hash.0);
        for s in [&self.backend_id, &self.backend_version, &self.hardware] {
            h.update((s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update([match self.determinism {
            DeterminismMode::BitExact => 1u8,
            DeterminismMode::Off => 0u8,
        }]);
        Digest32(h.finalize().into())
    }
}

/// `H(prev_chain_digest || stage attestation)`, domain separated.
#[must_use]
pub fn extend_chain(prev: Digest32, stage: &StageAttestation) -> Digest32 {
    let mut h = Sha256::new();
    h.update(CHAIN_DOMAIN);
    h.update(prev.0);
    h.update(stage.digest().0);
    Digest32(h.finalize().into())
}

/// The chain digest of stages in execution order, from [`Digest32::GENESIS`].
/// Altering, dropping, adding or reordering any stage changes it.
#[must_use]
pub fn chain_digest(stages: &[StageAttestation]) -> Digest32 {
    stages.iter().fold(Digest32::GENESIS, extend_chain)
}

/// Where a stage runs: the part of an attestation that the executing machine,
/// not the data, determines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionEnv {
    /// Backend id.
    pub backend_id: String,
    /// Backend version.
    pub backend_version: String,
    /// Hardware class label.
    pub hardware: String,
    /// Determinism promise of this execution.
    pub determinism: DeterminismMode,
}

/// How a replay is compared with the claim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ComparePolicy {
    /// Every output element equal bit for bit. The default, and the only
    /// policy that needs no judgement.
    Exact,
    /// Explicit opt-in for replays on other hardware. An element passes when
    /// its absolute difference is at most `max_abs` or its distance is at most
    /// `max_ulp` units in the last place. NaN never passes. A pass is reported
    /// as [`VerifyOutcome::WithinTolerance`] with the measured statistics,
    /// never as `Match`.
    Tolerance {
        /// Largest accepted absolute difference.
        max_abs: f32,
        /// Largest accepted ULP distance.
        max_ulp: u32,
    },
}

/// Difference statistics of a replay against the claimed output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffStats {
    /// Index of the first element whose bits differ.
    pub first_diff_index: usize,
    /// Number of elements whose bits differ.
    pub differing: usize,
    /// Largest absolute difference (infinite when a NaN is involved).
    pub max_abs_diff: f32,
    /// Largest ULP distance (`u32::MAX` when a NaN is involved or the signs
    /// differ across zero by more than the range).
    pub max_ulp: u32,
}

/// Why a replay cannot be compared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncomparableReason {
    /// The attestation says determinism was off.
    DeterminismOff,
    /// The replaying stage runs other layers than the attestation names.
    LayerRangeDiffers {
        /// Range in the attestation.
        attested: (u32, u32),
        /// Range of the replaying stage.
        replayer: (u32, u32),
    },
    /// The replay's model digest is not the attested one.
    ModelDiffers,
    /// Exact policy and a different backend id, version or hardware label.
    EnvironmentDiffers(String),
    /// The input given does not hash to the attested input.
    InputHashDiffers,
    /// The claimed output given does not hash to the attested output.
    ClaimedOutputHashDiffers,
    /// The claimed output has a different length from the replay.
    OutputLengthDiffers {
        /// Claimed length.
        claimed: usize,
        /// Replayed length.
        replayed: usize,
    },
    /// The stage failed to run.
    ReplayFailed(String),
}

/// Result of [`verify_stage`].
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyOutcome {
    /// The replay's output is bit-identical to the claimed output.
    Match,
    /// Tolerance policy only: not bit-identical, but within the stated
    /// bounds. The statistics are the evidence; do not treat as `Match`.
    WithinTolerance(DiffStats),
    /// The replay differs.
    Mismatch {
        /// First differing element.
        first_diff_index: usize,
        /// Largest absolute difference.
        max_abs_diff: f32,
        /// Full statistics.
        stats: DiffStats,
    },
    /// No valid comparison could be made.
    Incomparable {
        /// Why.
        reason: IncomparableReason,
    },
}

/// Bit-level comparison of two equal-length tensors; `None` when identical.
#[must_use]
pub fn diff_stats(claimed: &[f32], replayed: &[f32]) -> Option<DiffStats> {
    debug_assert_eq!(claimed.len(), replayed.len());
    let mut stats: Option<DiffStats> = None;
    for (i, (a, b)) in claimed.iter().zip(replayed).enumerate() {
        if a.to_bits() == b.to_bits() {
            continue;
        }
        let abs = if a.is_nan() || b.is_nan() { f32::INFINITY } else { (a - b).abs() };
        let ulp = ulp_distance(*a, *b);
        match &mut stats {
            None => {
                stats = Some(DiffStats { first_diff_index: i, differing: 1, max_abs_diff: abs, max_ulp: ulp });
            }
            Some(s) => {
                s.differing += 1;
                s.max_abs_diff = s.max_abs_diff.max(abs);
                s.max_ulp = s.max_ulp.max(ulp);
            }
        }
    }
    stats
}

fn ordered(x: f32) -> i64 {
    let bits = i64::from(x.to_bits() as i32);
    if bits < 0 { i64::from(i32::MIN) - bits } else { bits }
}

/// Distance in representable `f32` values; `u32::MAX` for NaN.
#[must_use]
pub fn ulp_distance(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    u32::try_from((ordered(a) - ordered(b)).unsigned_abs()).unwrap_or(u32::MAX)
}

/// Re-execute one attested stage and compare with the claim.
///
/// `runner` must be the same layers as the attestation and positioned for
/// `attestation.pos0` (a stage with KV state must already hold the positions
/// before it; this function calls `forward(pos0, input)` and nothing else).
/// `replay_model_digest` is the digest of the weights `runner` loaded.
/// `env` describes this machine. `claimed_output` is the tensor the producer
/// sent on; it must hash to the attested output.
///
/// With [`ComparePolicy::Exact`] a `Match` means only that this backend on
/// this hardware reproduced the producer's bits. See `docs/attestation.md`.
pub fn verify_stage(
    runner: &mut dyn StageRunner,
    replay_model_digest: Digest32,
    env: &ExecutionEnv,
    attestation: &StageAttestation,
    input: &[f32],
    claimed_output: &[f32],
    policy: ComparePolicy,
) -> VerifyOutcome {
    let inc = |reason| VerifyOutcome::Incomparable { reason };
    if attestation.determinism == DeterminismMode::Off || env.determinism == DeterminismMode::Off {
        return inc(IncomparableReason::DeterminismOff);
    }
    let info = runner.info();
    if (info.lo, info.hi) != (attestation.layer_lo, attestation.layer_hi) {
        return inc(IncomparableReason::LayerRangeDiffers {
            attested: (attestation.layer_lo, attestation.layer_hi),
            replayer: (info.lo, info.hi),
        });
    }
    if replay_model_digest != attestation.model_digest {
        return inc(IncomparableReason::ModelDiffers);
    }
    if policy == ComparePolicy::Exact {
        for (what, a, b) in [
            ("backend id", &attestation.backend_id, &env.backend_id),
            ("backend version", &attestation.backend_version, &env.backend_version),
            ("hardware", &attestation.hardware, &env.hardware),
        ] {
            if a != b {
                return inc(IncomparableReason::EnvironmentDiffers(format!("{what}: attested {a:?}, replay {b:?}")));
            }
        }
    }
    if hash_tensor(input) != attestation.input_hash {
        return inc(IncomparableReason::InputHashDiffers);
    }
    if hash_tensor(claimed_output) != attestation.output_hash {
        return inc(IncomparableReason::ClaimedOutputHashDiffers);
    }
    let replayed = match runner.forward(attestation.pos0, input) {
        Ok(v) => v,
        Err(e) => return inc(IncomparableReason::ReplayFailed(e.to_string())),
    };
    if replayed.len() != claimed_output.len() {
        return inc(IncomparableReason::OutputLengthDiffers {
            claimed: claimed_output.len(),
            replayed: replayed.len(),
        });
    }
    let Some(stats) = diff_stats(claimed_output, &replayed) else {
        return VerifyOutcome::Match;
    };
    if let ComparePolicy::Tolerance { max_abs, max_ulp } = policy {
        let ok = claimed_output.iter().zip(&replayed).all(|(a, b)| {
            a.to_bits() == b.to_bits()
                || (!a.is_nan() && !b.is_nan() && ((a - b).abs() <= max_abs || ulp_distance(*a, *b) <= max_ulp))
        });
        if ok {
            return VerifyOutcome::WithinTolerance(stats);
        }
    }
    VerifyOutcome::Mismatch { first_diff_index: stats.first_diff_index, max_abs_diff: stats.max_abs_diff, stats }
}

/// Seeded, reproducible choice of which `(request, stage)` pairs are
/// replayed. The same seed, rate and pair always give the same answer, on any
/// machine; different seeds give independent selections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpotCheckSampler {
    seed: u64,
    rate_ppm: u32,
}

impl SpotCheckSampler {
    /// `rate_ppm` is the share replayed in parts per million
    /// (`10_000` is 1 percent; `1_000_000` or more replays everything).
    #[must_use]
    pub fn new(seed: u64, rate_ppm: u32) -> Self {
        Self { seed, rate_ppm }
    }

    /// Whether this pair is replayed.
    #[must_use]
    pub fn selects(&self, request_id: &[u8], stage_index: u32) -> bool {
        if self.rate_ppm >= 1_000_000 {
            return true;
        }
        let mut h = Sha256::new();
        h.update(SAMPLE_DOMAIN);
        h.update(self.seed.to_le_bytes());
        h.update((request_id.len() as u64).to_le_bytes());
        h.update(request_id);
        h.update(stage_index.to_le_bytes());
        let d = h.finalize();
        let x = u64::from_le_bytes(d[..8].try_into().expect("8 bytes"));
        let bucket = (u128::from(x) * 1_000_000u128) >> 64;
        bucket < u128::from(self.rate_ppm)
    }

    /// The stage indices of `0..n_stages` selected for one request.
    #[must_use]
    pub fn select_stages(&self, request_id: &[u8], n_stages: u32) -> Vec<u32> {
        (0..n_stages).filter(|&s| self.selects(request_id, s)).collect()
    }
}

// ---------------------------------------------------------------------------
// Audit policy: commit, then sample

const AUDIT_SEED_DOMAIN: &[u8] = b"praecise/stage-attestation/audit-seed/v1";

/// A sampling rate of 100 percent, in parts per million.
pub const FULL_RATE_PPM: u32 = 1_000_000;

/// The stage-output chain digest a node has committed to, before it learns
/// which stages will be replayed. It can only be made from the final chain, so
/// an audit plan (see [`AuditPlan::new`]) cannot exist before the node's
/// outputs are fixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainCommitment {
    chain: Digest32,
    n_stages: u32,
}

impl ChainCommitment {
    /// Commit to the chain of `stages`.
    #[must_use]
    pub fn commit(stages: &[StageAttestation]) -> Self {
        Self { chain: chain_digest(stages), n_stages: stages.len() as u32 }
    }

    /// The committed chain digest.
    #[must_use]
    pub const fn chain(&self) -> Digest32 {
        self.chain
    }

    /// The number of committed stages.
    #[must_use]
    pub const fn n_stages(&self) -> u32 {
        self.n_stages
    }
}

/// What the auditor knows about a node from earlier audits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NodeAuditRecord {
    /// Audits passed in full since the last mismatch.
    pub clean_audits: u32,
    /// Audits that found a mismatch.
    pub mismatches: u32,
}

/// The auditor's settings. All rates are in parts per million per stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditPolicy {
    /// Rate for a stage with no override.
    pub base_rate_ppm: u32,
    /// Per-stage rates that replace `base_rate_ppm`.
    pub stage_rate_ppm: BTreeMap<u32, u32>,
    /// Floor for a node that is not yet proven.
    pub unproven_min_rate_ppm: u32,
    /// A node is proven after this many clean audits and no mismatch.
    pub proven_after_clean: u32,
    /// The rate is multiplied by this (at least 2) for every recorded mismatch.
    pub escalation_factor: u32,
    /// From this many recorded mismatches on, every stage is replayed. `None`
    /// never goes to full re-execution.
    pub full_reexecution_after: Option<u32>,
}

impl Default for AuditPolicy {
    fn default() -> Self {
        Self {
            base_rate_ppm: 10_000,
            stage_rate_ppm: BTreeMap::new(),
            unproven_min_rate_ppm: 100_000,
            proven_after_clean: 20,
            escalation_factor: 4,
            full_reexecution_after: Some(3),
        }
    }
}

impl AuditPolicy {
    /// Whether `node` counts as proven under this policy.
    #[must_use]
    pub fn is_proven(&self, node: &NodeAuditRecord) -> bool {
        node.mismatches == 0 && node.clean_audits >= self.proven_after_clean
    }

    /// The sampling rate for `stage` of `node`: the stage's or the base rate,
    /// raised to the floor for an unproven node, multiplied by the escalation
    /// factor once per recorded mismatch (capped at 100 percent), and 100
    /// percent from the full re-execution threshold on.
    #[must_use]
    pub fn rate_ppm(&self, node: &NodeAuditRecord, stage: u32) -> u32 {
        if self.full_reexecution_after.is_some_and(|t| node.mismatches >= t) {
            return FULL_RATE_PPM;
        }
        let mut rate = self.stage_rate_ppm.get(&stage).copied().unwrap_or(self.base_rate_ppm);
        if !self.is_proven(node) {
            rate = rate.max(self.unproven_min_rate_ppm);
        }
        let factor = u64::from(self.escalation_factor.max(2));
        let mut r = u64::from(rate);
        for _ in 0..node.mismatches {
            r = (r * factor).min(u64::from(FULL_RATE_PPM));
        }
        r.min(u64::from(FULL_RATE_PPM)) as u32
    }

    /// Update `node` with the verdict of an audit: a release is a clean audit,
    /// a rejection a mismatch (and resets the clean count). A hold changes
    /// nothing.
    pub fn record(&self, node: &mut NodeAuditRecord, verdict: &AuditVerdict) {
        match verdict {
            AuditVerdict::Release => node.clean_audits = node.clean_audits.saturating_add(1),
            AuditVerdict::Reject { .. } => {
                node.mismatches = node.mismatches.saturating_add(1);
                node.clean_audits = 0;
            }
            AuditVerdict::Hold { .. } => {}
        }
    }
}

/// The stages chosen for replay, fixed after the commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditPlan {
    commitment: ChainCommitment,
    seed: u64,
    selected: Vec<u32>,
}

impl AuditPlan {
    /// Choose the stages to replay for one request. The sampling seed is
    /// derived from the committed chain digest and, when given, a `beacon`
    /// the node could not know when it committed (for example a public
    /// randomness value published after the commitment). Without a beacon the
    /// seed is a hash of the committed chain alone: the node cannot choose its
    /// outputs and see the selection first, but it can compute the selection
    /// for any outputs it is willing to try (see the docs for the limit).
    #[must_use]
    pub fn new(
        policy: &AuditPolicy,
        node: &NodeAuditRecord,
        commitment: ChainCommitment,
        beacon: Option<&[u8]>,
        request_id: &[u8],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(AUDIT_SEED_DOMAIN);
        h.update(commitment.chain.0);
        h.update(commitment.n_stages.to_le_bytes());
        match beacon {
            Some(b) => {
                h.update([1u8]);
                h.update((b.len() as u64).to_le_bytes());
                h.update(b);
            }
            None => h.update([0u8]),
        }
        let d = h.finalize();
        let seed = u64::from_le_bytes(d[..8].try_into().expect("8 bytes"));
        let selected = (0..commitment.n_stages)
            .filter(|&s| SpotCheckSampler::new(seed, policy.rate_ppm(node, s)).selects(request_id, s))
            .collect();
        Self { commitment, seed, selected }
    }

    /// The derived seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// The stages to replay, ascending.
    #[must_use]
    pub fn selected(&self) -> &[u32] {
        &self.selected
    }

    /// The commitment this plan was derived from.
    #[must_use]
    pub const fn commitment(&self) -> &ChainCommitment {
        &self.commitment
    }

    /// The result of the audit from the replay outcomes of the selected
    /// stages. `Mismatch` is a failure. `Match` and `WithinTolerance` pass.
    /// `Incomparable` is neither a pass nor evidence of tampering, so it keeps
    /// the result held, as does a selected stage with no outcome yet.
    #[must_use]
    pub fn evaluate(&self, outcomes: &[(u32, VerifyOutcome)]) -> AuditVerdict {
        let mut failed = Vec::new();
        let mut awaiting = Vec::new();
        for &s in &self.selected {
            match outcomes.iter().find(|(i, _)| *i == s).map(|(_, o)| o) {
                Some(VerifyOutcome::Match | VerifyOutcome::WithinTolerance(_)) => {}
                Some(VerifyOutcome::Mismatch { .. }) => failed.push(s),
                Some(VerifyOutcome::Incomparable { .. }) | None => awaiting.push(s),
            }
        }
        if !failed.is_empty() {
            AuditVerdict::Reject { failed }
        } else if !awaiting.is_empty() {
            AuditVerdict::Hold { awaiting }
        } else {
            AuditVerdict::Release
        }
    }
}

/// What an audit lets the caller do with the work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuditVerdict {
    /// Every selected stage replayed and passed. The result may be released.
    Release,
    /// Selected stages have no passing outcome yet. Hold the result.
    Hold {
        /// The stages still to replay or to compare.
        awaiting: Vec<u32>,
    },
    /// At least one selected stage did not replay to the claimed output.
    Reject {
        /// The stages that mismatched.
        failed: Vec<u32>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ds4::stage::{FakeStage, StageInfo};
    use crate::ds4::Result as StageResult;

    /// A fake whose output flips the last mantissa bit of element 3 on every
    /// second call: a stand-in for a non-deterministic kernel.
    struct JitterStage {
        inner: FakeStage,
        calls: u32,
    }

    impl StageRunner for JitterStage {
        fn info(&self) -> StageInfo {
            self.inner.info()
        }
        fn embed(&mut self, tokens: &[i32]) -> StageResult<Vec<f32>> {
            self.inner.embed(tokens)
        }
        fn forward(&mut self, pos0: u32, hidden_in: &[f32]) -> StageResult<Vec<f32>> {
            let mut out = self.inner.forward(pos0, hidden_in)?;
            self.calls += 1;
            if self.calls.is_multiple_of(2) {
                out[3] = f32::from_bits(out[3].to_bits() ^ 1);
            }
            Ok(out)
        }
        fn logits(&mut self, hidden_row: &[f32]) -> StageResult<Vec<f32>> {
            self.inner.logits(hidden_row)
        }
        fn rewind(&mut self, pos: u32) -> StageResult<()> {
            self.inner.rewind(pos)
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
    }

    fn env(mode: DeterminismMode) -> ExecutionEnv {
        ExecutionEnv {
            backend_id: "fake".into(),
            backend_version: "1".into(),
            hardware: "cpu".into(),
            determinism: mode,
        }
    }

    const MODEL: Digest32 = Digest32([7; 32]);

    fn input() -> Vec<f32> {
        (0..32).map(|i| i as f32 * 0.25).collect()
    }

    /// Run a stage and attest it; returns (attestation, input, output).
    fn produce(lo: u32, hi: u32, input: &[f32], mode: DeterminismMode) -> (StageAttestation, Vec<f32>) {
        let mut st = FakeStage::new(lo, hi).unwrap();
        let out = st.forward(0, input).unwrap();
        let att = StageAttestation::new(MODEL, LayerRange { lo, hi }, 0, input, &out, &env(mode));
        (att, out)
    }

    fn verify(
        runner: &mut dyn StageRunner,
        att: &StageAttestation,
        inp: &[f32],
        out: &[f32],
        policy: ComparePolicy,
    ) -> VerifyOutcome {
        verify_stage(runner, MODEL, &env(DeterminismMode::BitExact), att, inp, out, policy)
    }

    #[test]
    fn replay_matches() {
        let inp = input();
        let (att, out) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut replayer = FakeStage::new(10, 11).unwrap();
        assert_eq!(verify(&mut replayer, &att, &inp, &out, ComparePolicy::Exact), VerifyOutcome::Match);
    }

    #[test]
    fn jitter_is_a_mismatch_with_index_and_diff() {
        let inp = input();
        let (att, out) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut jitter = JitterStage { inner: FakeStage::new(10, 11).unwrap(), calls: 1 };
        match verify(&mut jitter, &att, &inp, &out, ComparePolicy::Exact) {
            VerifyOutcome::Mismatch { first_diff_index, max_abs_diff, stats } => {
                assert_eq!(first_diff_index, 3);
                assert!(max_abs_diff > 0.0);
                assert_eq!(stats.max_ulp, 1);
                assert_eq!(stats.differing, 1);
            }
            other => panic!("expected mismatch, got {other:?}"),
        }
    }

    #[test]
    fn tolerance_is_reported_separately_and_bounded() {
        let inp = input();
        let (att, out) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut jitter = JitterStage { inner: FakeStage::new(10, 11).unwrap(), calls: 1 };
        let tol = ComparePolicy::Tolerance { max_abs: 0.0, max_ulp: 1 };
        match verify(&mut jitter, &att, &inp, &out, tol) {
            VerifyOutcome::WithinTolerance(s) => assert_eq!(s.max_ulp, 1),
            other => panic!("expected within tolerance, got {other:?}"),
        }
        let mut jitter = JitterStage { inner: FakeStage::new(10, 11).unwrap(), calls: 1 };
        let tight = ComparePolicy::Tolerance { max_abs: 0.0, max_ulp: 0 };
        assert!(matches!(verify(&mut jitter, &att, &inp, &out, tight), VerifyOutcome::Mismatch { .. }));
    }

    #[test]
    fn tolerance_policy_allows_other_hardware_exact_does_not() {
        let inp = input();
        let (att, out) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut other = env(DeterminismMode::BitExact);
        other.hardware = "gpu".into();
        let mut r = FakeStage::new(10, 11).unwrap();
        let exact = verify_stage(&mut r, MODEL, &other, &att, &inp, &out, ComparePolicy::Exact);
        assert!(matches!(
            exact,
            VerifyOutcome::Incomparable { reason: IncomparableReason::EnvironmentDiffers(_) }
        ));
        let mut r = FakeStage::new(10, 11).unwrap();
        let tol = ComparePolicy::Tolerance { max_abs: 0.0, max_ulp: 0 };
        // Bit-identical output is still a Match under a tolerance policy.
        assert_eq!(verify_stage(&mut r, MODEL, &other, &att, &inp, &out, tol), VerifyOutcome::Match);
    }

    #[test]
    fn determinism_off_is_incomparable() {
        let inp = input();
        let (att, out) = produce(10, 11, &inp, DeterminismMode::Off);
        let mut r = FakeStage::new(10, 11).unwrap();
        assert_eq!(
            verify(&mut r, &att, &inp, &out, ComparePolicy::Exact),
            VerifyOutcome::Incomparable { reason: IncomparableReason::DeterminismOff }
        );
        // A replayer with the mode off is incomparable too.
        let (att, out) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut r = FakeStage::new(10, 11).unwrap();
        let v = verify_stage(&mut r, MODEL, &env(DeterminismMode::Off), &att, &inp, &out, ComparePolicy::Exact);
        assert!(matches!(v, VerifyOutcome::Incomparable { reason: IncomparableReason::DeterminismOff }));
    }

    #[test]
    fn wrong_range_model_input_and_claim_are_incomparable() {
        let inp = input();
        let (att, out) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut wrong = FakeStage::new(12, 13).unwrap();
        assert!(matches!(
            verify(&mut wrong, &att, &inp, &out, ComparePolicy::Exact),
            VerifyOutcome::Incomparable { reason: IncomparableReason::LayerRangeDiffers { .. } }
        ));
        let mut r = FakeStage::new(10, 11).unwrap();
        let v = verify_stage(&mut r, Digest32([8; 32]), &env(DeterminismMode::BitExact), &att, &inp, &out, ComparePolicy::Exact);
        assert!(matches!(v, VerifyOutcome::Incomparable { reason: IncomparableReason::ModelDiffers }));
        let mut other_in = inp.clone();
        other_in[0] += 1.0;
        let mut r = FakeStage::new(10, 11).unwrap();
        assert!(matches!(
            verify(&mut r, &att, &other_in, &out, ComparePolicy::Exact),
            VerifyOutcome::Incomparable { reason: IncomparableReason::InputHashDiffers }
        ));
        let mut forged = out.clone();
        forged[0] += 1.0;
        let mut r = FakeStage::new(10, 11).unwrap();
        assert!(matches!(
            verify(&mut r, &att, &inp, &forged, ComparePolicy::Exact),
            VerifyOutcome::Incomparable { reason: IncomparableReason::ClaimedOutputHashDiffers }
        ));
    }

    #[test]
    fn a_wrongly_computed_output_with_a_matching_attestation_is_a_mismatch() {
        // A dishonest producer attests the hash of an output it did not
        // compute; the replay disagrees.
        let inp = input();
        let (_, honest) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let mut fake_out = honest.clone();
        fake_out[5] += 0.5;
        let att = StageAttestation::new(MODEL, LayerRange { lo: 10, hi: 11 }, 0, &inp, &fake_out, &env(DeterminismMode::BitExact));
        let mut r = FakeStage::new(10, 11).unwrap();
        match verify(&mut r, &att, &inp, &fake_out, ComparePolicy::Exact) {
            VerifyOutcome::Mismatch { first_diff_index, max_abs_diff, .. } => {
                assert_eq!(first_diff_index, 5);
                assert!((max_abs_diff - 0.5).abs() < 1e-6);
            }
            other => panic!("expected mismatch, got {other:?}"),
        }
    }

    #[test]
    fn chain_digest_detects_alteration_and_reorder() {
        let inp = input();
        let (a, out_a) = produce(0, 1, &inp, DeterminismMode::BitExact);
        let (b, out_b) = produce(2, 3, &out_a, DeterminismMode::BitExact);
        let (c, _) = produce(4, 5, &out_b, DeterminismMode::BitExact);
        let base = chain_digest(&[a.clone(), b.clone(), c.clone()]);
        assert_eq!(base, chain_digest(&[a.clone(), b.clone(), c.clone()]));
        assert_ne!(base, chain_digest(&[a.clone(), c.clone(), b.clone()]));
        assert_ne!(base, chain_digest(&[a.clone(), b.clone()]));
        let mut altered = b.clone();
        altered.output_hash.0[0] ^= 1;
        assert_ne!(base, chain_digest(&[a.clone(), altered, c.clone()]));
        let mut relabelled = b.clone();
        relabelled.backend_version = "2".into();
        assert_ne!(base, chain_digest(&[a, relabelled, c]));
    }

    #[test]
    fn tensor_hash_is_domain_separated_and_bit_sensitive() {
        let x = [1.0f32, 2.0];
        assert_eq!(hash_tensor(&x), hash_tensor(&x));
        assert_ne!(hash_tensor(&x), hash_tensor(&[1.0, f32::from_bits(2.0f32.to_bits() + 1)]));
        assert_ne!(hash_tensor(&[0.0]), hash_tensor(&[-0.0]));
        assert_ne!(hash_tensor(&[]), Digest32(Sha256::digest([]).into()));
    }

    #[test]
    fn ulp_distance_crosses_zero() {
        assert_eq!(ulp_distance(1.0, 1.0), 0);
        assert_eq!(ulp_distance(1.0, f32::from_bits(1.0f32.to_bits() + 3)), 3);
        assert_eq!(ulp_distance(0.0, -0.0), 0);
        assert_eq!(ulp_distance(f32::from_bits(1), -f32::from_bits(1)), 2);
        assert_eq!(ulp_distance(f32::NAN, 1.0), u32::MAX);
    }

    #[test]
    fn record_round_trips_through_json() {
        let inp = input();
        let (att, _) = produce(10, 11, &inp, DeterminismMode::BitExact);
        let json = serde_json::to_string(&att).unwrap();
        let back: StageAttestation = serde_json::from_str(&json).unwrap();
        assert_eq!(att, back);
    }

    #[test]
    fn sampler_is_reproducible_and_near_its_rate() {
        let s = SpotCheckSampler::new(42, 100_000); // 10 percent
        let picks: Vec<bool> = (0..20_000u32).map(|i| s.selects(&i.to_le_bytes(), i % 8)).collect();
        let again: Vec<bool> = (0..20_000u32).map(|i| s.selects(&i.to_le_bytes(), i % 8)).collect();
        assert_eq!(picks, again);
        let n = picks.iter().filter(|p| **p).count();
        assert!((1_700..2_300).contains(&n), "selected {n} of 20000");
        let other = SpotCheckSampler::new(43, 100_000);
        let differs = (0..2_000u32).any(|i| s.selects(&i.to_le_bytes(), 0) != other.selects(&i.to_le_bytes(), 0));
        assert!(differs);
        assert!(!SpotCheckSampler::new(1, 0).selects(b"r", 0));
        assert!(SpotCheckSampler::new(1, 1_000_000).selects(b"r", 0));
        assert_eq!(s.select_stages(b"req", 64), s.select_stages(b"req", 64));
    }

    #[test]
    fn model_digest_of_files_depends_on_content_and_order() {
        let dir = std::env::temp_dir().join(format!("pe-attest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        std::fs::write(&a, b"aaa").unwrap();
        std::fs::write(&b, b"bbb").unwrap();
        let ab = model_digest_of_files(&[&a, &b]).unwrap();
        assert_eq!(ab, model_digest_of_files(&[&a, &b]).unwrap());
        assert_ne!(ab, model_digest_of_files(&[&b, &a]).unwrap());
        std::fs::write(&b, b"bbc").unwrap();
        assert_ne!(ab, model_digest_of_files(&[&a, &b]).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Needs weights and a GPU: see docs/attestation.md, "What the Spark must
    /// measure". Run on the Spark in a bounded window.
    #[test]
    #[ignore = "needs the Ergo weights: PRAECISE_ERGO_GGUF; replays layers 10:11 100 times and across two processes"]
    fn ds4_stage_replay_is_deterministic() {
        // Deliberately empty here: the measurement is run by the Spark window
        // with the ds4 feature, using Ds4Stage as the StageRunner, producing
        // one attestation with `StageAttestation::new` and replaying it
        // 100 times with `verify_stage` under `ComparePolicy::Exact`.
    }

    // ---- audit policy ----

    fn chain_of(n: u32, tamper: Option<u32>) -> Vec<StageAttestation> {
        (0..n)
            .map(|i| {
                let inp = input();
                let mut out = inp.clone();
                out[0] = i as f32;
                if tamper == Some(i) {
                    out[1] += 1.0;
                }
                StageAttestation::new(MODEL, LayerRange { lo: i, hi: i }, 0, &inp, &out, &env(DeterminismMode::BitExact))
            })
            .collect()
    }

    fn proven() -> NodeAuditRecord {
        NodeAuditRecord { clean_audits: 100, mismatches: 0 }
    }

    fn only_rate(ppm: u32) -> AuditPolicy {
        AuditPolicy { base_rate_ppm: ppm, unproven_min_rate_ppm: 0, ..AuditPolicy::default() }
    }

    #[test]
    fn detection_rate_matches_the_per_stage_rate_over_many_seeds() {
        // One tampered stage of 20. Each seed is a different beacon on the
        // same committed chain. Detection means the stage is selected; the
        // formula is P = rate, and for k tampered stages 1 - (1 - rate)^k.
        let n = 20;
        let tampered = 7;
        let commit = ChainCommitment::commit(&chain_of(n, Some(tampered)));
        let trials = 20_000u32;
        for rate in [10_000u32, 50_000, 100_000, 250_000, 500_000] {
            let policy = only_rate(rate);
            let hits = (0..trials)
                .filter(|i| {
                    AuditPlan::new(&policy, &proven(), commit, Some(&i.to_le_bytes()), b"req").selected().contains(&tampered)
                })
                .count();
            let p = f64::from(rate) / 1e6;
            let measured = hits as f64 / f64::from(trials);
            let sigma = (p * (1.0 - p) / f64::from(trials)).sqrt();
            eprintln!("audit detection: rate {p:.3} measured {measured:.4} over {trials} seeds");
            assert!((measured - p).abs() < 4.0 * sigma, "rate {p}: measured {measured}");
        }
    }

    #[test]
    fn two_tampered_stages_follow_one_minus_miss_squared() {
        let n = 20;
        let mut stages = chain_of(n, Some(3));
        stages[11] = chain_of(n, Some(11))[11].clone();
        let commit = ChainCommitment::commit(&stages);
        let policy = only_rate(100_000);
        let trials = 20_000u32;
        let hits = (0..trials)
            .filter(|i| {
                let s = AuditPlan::new(&policy, &proven(), commit, Some(&i.to_le_bytes()), b"r");
                s.selected().contains(&3) || s.selected().contains(&11)
            })
            .count();
        let p = 1.0 - 0.9f64.powi(2);
        let measured = hits as f64 / f64::from(trials);
        assert!((measured - p).abs() < 4.0 * (p * (1.0 - p) / f64::from(trials)).sqrt(), "{measured} vs {p}");
    }

    #[test]
    fn the_seed_exists_only_after_the_chain_is_committed_and_depends_on_every_stage() {
        // The plan is built from a ChainCommitment, which is built from the
        // final chain: there is no way to ask for a seed first. Changing any
        // one stage's output, or the beacon, changes the seed, so a node
        // cannot learn the selection before it fixes its outputs.
        let honest = ChainCommitment::commit(&chain_of(16, None));
        let policy = AuditPolicy::default();
        let node = NodeAuditRecord::default();
        let base = AuditPlan::new(&policy, &node, honest, Some(b"beacon-1"), b"req");
        assert_eq!(base, AuditPlan::new(&policy, &node, honest, Some(b"beacon-1"), b"req"));
        assert_ne!(base.seed(), AuditPlan::new(&policy, &node, honest, Some(b"beacon-2"), b"req").seed());
        assert_ne!(base.seed(), AuditPlan::new(&policy, &node, honest, None, b"req").seed());
        let mut seeds = std::collections::HashSet::new();
        for stage in 0..16 {
            let c = ChainCommitment::commit(&chain_of(16, Some(stage)));
            assert_ne!(c.chain(), honest.chain());
            let s = AuditPlan::new(&policy, &node, c, Some(b"beacon-1"), b"req").seed();
            assert_ne!(s, base.seed());
            seeds.insert(s);
        }
        assert_eq!(seeds.len(), 16, "each tampered chain gets its own seed");
        // A beacon published after the commitment is not a function of it:
        // the same commitment under two later beacons selects differently.
        let policy = only_rate(250_000);
        let a = AuditPlan::new(&policy, &proven(), honest, Some(b"late-1"), b"req");
        let b = (0..50u8)
            .map(|i| AuditPlan::new(&policy, &proven(), honest, Some(&[i]), b"req"))
            .filter(|p| p.selected() != a.selected())
            .count();
        assert!(b > 30);
    }

    #[test]
    fn full_re_execution_always_detects_the_tampered_stage() {
        let policy = AuditPolicy { full_reexecution_after: Some(2), ..AuditPolicy::default() };
        let node = NodeAuditRecord { clean_audits: 0, mismatches: 2 };
        assert_eq!(policy.rate_ppm(&node, 5), FULL_RATE_PPM);
        for tamper in 0..12 {
            let commit = ChainCommitment::commit(&chain_of(12, Some(tamper)));
            for i in 0..200u32 {
                let plan = AuditPlan::new(&policy, &node, commit, Some(&i.to_le_bytes()), b"req");
                assert_eq!(plan.selected().len(), 12);
                assert!(plan.selected().contains(&tamper));
            }
        }
    }

    #[test]
    fn rates_escalate_after_mismatches_and_unproven_nodes_have_a_floor() {
        let mut policy = AuditPolicy::default();
        policy.stage_rate_ppm.insert(2, 400_000);
        let fresh = NodeAuditRecord::default();
        assert!(!policy.is_proven(&fresh));
        assert_eq!(policy.rate_ppm(&fresh, 0), 100_000, "floor for an unproven node");
        assert_eq!(policy.rate_ppm(&fresh, 2), 400_000, "a stage rate above the floor stays");
        assert_eq!(policy.rate_ppm(&proven(), 0), 10_000);
        assert!(policy.is_proven(&proven()));
        let one = NodeAuditRecord { clean_audits: 100, mismatches: 1 };
        assert!(!policy.is_proven(&one));
        assert_eq!(policy.rate_ppm(&one, 0), 400_000, "floor 100k times 4");
        let two = NodeAuditRecord { clean_audits: 0, mismatches: 2 };
        assert_eq!(policy.rate_ppm(&two, 0), FULL_RATE_PPM);
        let never = AuditPolicy { full_reexecution_after: None, ..AuditPolicy::default() };
        let many = NodeAuditRecord { clean_audits: 0, mismatches: 40 };
        assert_eq!(never.rate_ppm(&many, 0), FULL_RATE_PPM, "capped, not overflowed");
        assert_eq!(never.rate_ppm(&proven(), 99), 10_000);
    }

    #[test]
    fn hold_until_every_selected_stage_passes() {
        let policy = AuditPolicy { full_reexecution_after: None, ..only_rate(FULL_RATE_PPM) };
        let commit = ChainCommitment::commit(&chain_of(4, None));
        let plan = AuditPlan::new(&policy, &proven(), commit, None, b"r");
        assert_eq!(plan.selected(), &[0, 1, 2, 3]);
        let stats = DiffStats { first_diff_index: 0, differing: 1, max_abs_diff: 1e-6, max_ulp: 1 };
        let incomparable = VerifyOutcome::Incomparable { reason: IncomparableReason::DeterminismOff };
        let mismatch = VerifyOutcome::Mismatch { first_diff_index: 1, max_abs_diff: 1.0, stats };

        assert_eq!(plan.evaluate(&[]), AuditVerdict::Hold { awaiting: vec![0, 1, 2, 3] });
        let partial = [(0, VerifyOutcome::Match), (1, VerifyOutcome::Match), (2, VerifyOutcome::Match)];
        assert_eq!(plan.evaluate(&partial), AuditVerdict::Hold { awaiting: vec![3] });
        let mut with_incomparable = partial.to_vec();
        with_incomparable.push((3, incomparable));
        assert_eq!(plan.evaluate(&with_incomparable), AuditVerdict::Hold { awaiting: vec![3] });
        let mut all = partial.to_vec();
        all.push((3, VerifyOutcome::WithinTolerance(stats)));
        assert_eq!(plan.evaluate(&all), AuditVerdict::Release);
        let mut bad = partial.to_vec();
        bad.push((3, mismatch));
        assert_eq!(plan.evaluate(&bad), AuditVerdict::Reject { failed: vec![3] });

        // the record follows the verdicts
        let mut node = NodeAuditRecord::default();
        policy.record(&mut node, &AuditVerdict::Hold { awaiting: vec![1] });
        assert_eq!(node, NodeAuditRecord::default());
        policy.record(&mut node, &AuditVerdict::Release);
        assert_eq!(node.clean_audits, 1);
        policy.record(&mut node, &AuditVerdict::Reject { failed: vec![3] });
        assert_eq!(node, NodeAuditRecord { clean_audits: 0, mismatches: 1 });
    }

    #[test]
    fn a_real_replay_of_a_tampered_stage_is_rejected_when_selected() {
        let inp = input();
        let (honest, out) = produce(0, 1, &inp, DeterminismMode::BitExact);
        let mut lie = out.clone();
        lie[0] += 1.0;
        let tampered = StageAttestation::new(MODEL, LayerRange { lo: 0, hi: 1 }, 0, &inp, &lie, &env(DeterminismMode::BitExact));
        let commit = ChainCommitment::commit(&[honest.clone(), tampered.clone()]);
        let policy = AuditPolicy { full_reexecution_after: Some(0), ..AuditPolicy::default() };
        let plan = AuditPlan::new(&policy, &NodeAuditRecord::default(), commit, None, b"r");
        let mut st0 = FakeStage::new(0, 1).unwrap();
        let mut st1 = FakeStage::new(0, 1).unwrap();
        let outcomes = [
            (0, verify(&mut st0, &honest, &inp, &out, ComparePolicy::Exact)),
            (1, verify(&mut st1, &tampered, &inp, &lie, ComparePolicy::Exact)),
        ];
        assert_eq!(plan.evaluate(&outcomes), AuditVerdict::Reject { failed: vec![1] });
    }
}
