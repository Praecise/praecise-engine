//! The one trait every model backend implements, and the memory budget a
//! backend is loaded with.
//!
//! [`crate::backend::Backend`] names the runtimes the engine knows and what
//! each can do; [`ModelBackend`] is how a linked runtime is *driven*: load a
//! model into a budget, prefill a prompt, decode a batch of sequences one
//! step, sample, read statistics, and, where the runtime supports it, open a
//! layer range as a stage. llama.cpp ([`crate::llama_backend::LlamaCppBackend`])
//! and ds4 ([`crate::ds4::native::NativeCore`]) implement it, and the request
//! loop of the ds4 engine ([`crate::ds4::Ds4Engine`]) is written against the
//! trait, so a new architecture family is a new implementation, never a new
//! server.
//!
//! The budget types live here and the code that splits a node's memory into
//! them lives in `praecise-host` (`BudgetManager`): a backend declares what it
//! [`needs`](ModelBackend::needs) and is handed a [`BackendBudget`]; it never
//! decides its own share of the node.
//!
//! [`fake::FakeBackend`] is a deterministic stand-in for tests of anything that
//! drives a backend or hands one a budget; it needs no model weights.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use crate::backend::Backend;
use crate::ds4::stage::StageRunner;

/// Identifies one sequence (one conversation's KV state) inside a backend.
pub type SeqId = u32;

/// What to load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    /// The model file.
    pub path: PathBuf,
    /// Context size of each sequence, in tokens.
    pub context_size: u32,
    /// Sequences the backend must be able to hold at once.
    pub max_sequences: u32,
    /// CPU threads; `0` lets the runtime choose.
    pub threads: u32,
    /// Use the accelerator the build has (CUDA, Metal, ...); otherwise the CPU.
    pub accelerated: bool,
}

impl ModelSpec {
    /// A spec for `path` with an 8192-token context, one sequence, the
    /// runtime's own thread count, on the accelerator when the build has one.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), context_size: 8192, max_sequences: 1, threads: 0, accelerated: true }
    }
}

/// What a backend must be given to run a model, declared by the backend and
/// read by the budget manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryNeeds {
    /// Weights that stay in GPU-visible memory.
    pub resident_bytes: u64,
    /// KV cache, when it is accounted apart from the headroom.
    pub kv_bytes: u64,
    /// Held back for scratch buffers, activations and the operating system.
    pub headroom_bytes: u64,
    /// The least expert cache worth running with; `0` for a backend that has
    /// no expert cache, which is then granted no cache at all.
    pub min_expert_cache_bytes: u64,
}

impl MemoryNeeds {
    /// The least a node must grant: everything but the cache above its
    /// minimum. Saturates instead of overflowing.
    #[must_use]
    pub const fn floor_bytes(&self) -> u64 {
        self.resident_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.headroom_bytes)
            .saturating_add(self.min_expert_cache_bytes)
    }

    /// Resident weights, KV and headroom: what is held before any cache.
    #[must_use]
    pub const fn fixed_bytes(&self) -> u64 {
        self.resident_bytes.saturating_add(self.kv_bytes).saturating_add(self.headroom_bytes)
    }
}

/// The memory a backend is loaded into, split by use. Built by the budget
/// manager of `praecise-host`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendBudget {
    /// Resident weights.
    pub resident_bytes: u64,
    /// KV cache.
    pub kv_bytes: u64,
    /// Headroom for scratch buffers and the system.
    pub headroom_bytes: u64,
    /// Expert cache (streamed-expert backends; `0` otherwise).
    pub expert_cache_bytes: u64,
}

impl BackendBudget {
    /// All four parts together: what a claim on the node reserves.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.resident_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.headroom_bytes)
            .saturating_add(self.expert_cache_bytes)
    }
}

/// Sampling of the next token from a sequence's current logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParams {
    /// Temperature; `<= 0` is greedy.
    pub temperature: f32,
    /// Nucleus mass.
    pub top_p: f32,
    /// Minimum probability relative to the best token.
    pub min_p: f32,
}

/// An inclusive range of layers a stage runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRange {
    /// First layer.
    pub lo: u32,
    /// Last layer, inclusive.
    pub hi: u32,
}

/// What a loaded backend can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCaps {
    /// Sequences held at once; a [`decode`](ModelBackend::decode) batch has at
    /// most this many entries.
    pub max_sequences: u32,
    /// Context size of each sequence.
    pub context_size: u32,
    /// Whether [`ModelBackend::load_stage`] works.
    pub stages: bool,
}

/// Counters a backend keeps since it was loaded.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BackendStats {
    /// Prompt tokens prefilled.
    pub prefill_tokens: u64,
    /// Tokens fed through [`ModelBackend::decode`].
    pub decode_tokens: u64,
    /// [`ModelBackend::decode`] calls.
    pub decode_steps: u64,
    /// Seconds spent in prefill.
    pub prefill_secs: f64,
    /// Seconds spent in decode.
    pub decode_secs: f64,
}

impl BackendStats {
    /// Note one prefill of `tokens` that took `secs`.
    pub fn record_prefill(&mut self, tokens: usize, secs: f64) {
        self.prefill_tokens = self.prefill_tokens.saturating_add(tokens as u64);
        self.prefill_secs += secs;
    }

    /// Note one decode step of `tokens` entries that took `secs`.
    pub fn record_decode(&mut self, tokens: usize, secs: f64) {
        self.decode_tokens = self.decode_tokens.saturating_add(tokens as u64);
        self.decode_steps = self.decode_steps.saturating_add(1);
        self.decode_secs += secs;
    }
}

/// How a prefill ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Prefill {
    /// The prompt is in the sequence.
    Done,
    /// The cancel flag stopped it.
    Cancelled,
}

/// Why a prefix could not be saved, restored or continued.
#[derive(Debug, thiserror::Error)]
pub enum PrefixError<E: std::error::Error + 'static> {
    /// The backend cannot save or restore state (or was not set up to).
    #[error("this backend cannot save or restore a prefix")]
    Unsupported,
    /// The backend's own failure.
    #[error("backend: {0}")]
    Backend(E),
    /// A blob that is corrupt, from other weights, or not one this backend can
    /// apply to its sequence.
    #[error("prefix blob refused: {0}")]
    Blob(String),
    /// The prefix store could not write a file.
    #[error("prefix store: {0}")]
    Store(#[from] std::io::Error),
}

/// A linked inference runtime holding one model, driven by the engine.
///
/// A backend holds up to [`BackendCaps::max_sequences`] sequences, numbered
/// from 0. Sampling reads the logits the last [`prefill`](Self::prefill) or
/// [`decode`](Self::decode) left for that sequence, so a caller samples a
/// sequence before it feeds that sequence again.
pub trait ModelBackend: Send + Sized {
    /// The backend's own error type.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Which runtime this is.
    fn kind() -> Backend;

    /// What this backend needs to serve `spec`. Reads the file's header at
    /// most, never the weights.
    ///
    /// # Errors
    /// When the file cannot be read or is not one this backend serves.
    fn needs(spec: &ModelSpec) -> Result<MemoryNeeds, Self::Error>;

    /// Load `spec` into `budget`.
    ///
    /// # Errors
    /// When the runtime refuses the file or the budget.
    fn load(spec: &ModelSpec, budget: &BackendBudget) -> Result<Self, Self::Error>;

    /// Open layers `range` of `spec` as a stage that works on hidden states, or
    /// `Ok(None)` when this backend has no stages.
    ///
    /// # Errors
    /// When the range is bad or the runtime refuses it.
    fn load_stage(
        _spec: &ModelSpec,
        _budget: &BackendBudget,
        _range: LayerRange,
    ) -> Result<Option<Box<dyn StageRunner>>, Self::Error> {
        Ok(None)
    }

    /// What this loaded backend can do.
    fn capabilities(&self) -> BackendCaps;

    /// Tokens of a chat prompt (`system` optional) up to the assistant turn.
    ///
    /// # Errors
    /// When the prompt cannot be rendered or tokenized.
    fn encode_chat(&mut self, system: Option<&str>, prompt: &str) -> Result<Vec<i32>, Self::Error>;

    /// Bring sequence `seq` to exactly `tokens` (a backend may reuse a common
    /// prefix). `cancel` is checked while it runs.
    ///
    /// # Errors
    /// When `seq` is out of range or the runtime fails the prefill.
    fn prefill(&mut self, seq: SeqId, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill, Self::Error>;

    /// Feed one token to each listed sequence and advance each by one
    /// position, in one step. At most [`BackendCaps::max_sequences`] entries,
    /// each sequence once.
    ///
    /// # Errors
    /// When a sequence is out of range or repeated, the batch is too long, or
    /// the runtime fails the step.
    fn decode(&mut self, batch: &[(SeqId, i32)]) -> Result<(), Self::Error>;

    /// The next token of `seq` from its current logits. `rng` is the caller's
    /// generator state and advances.
    fn sample(&mut self, seq: SeqId, params: &SampleParams, rng: &mut u64) -> i32;

    /// Whether `token` ends a reply.
    fn is_stop(&self, token: i32) -> bool;

    /// The bytes of `token`'s text (a piece may end inside a UTF-8 character).
    fn token_bytes(&self, token: i32) -> Vec<u8>;

    /// Tokens in sequence `seq` now.
    fn position(&self, seq: SeqId) -> usize;

    /// The SHA-256 identity of the loaded weights, or `None` when the backend
    /// does not know it. A prefix is stored and found under this digest, so a
    /// backend that returns `None` is never served from the prefix store.
    fn model_digest(&self) -> Option<[u8; 32]> {
        None
    }

    /// The state of sequence `seq`, which holds exactly `tokens`, as an
    /// encoded [`crate::kv_migration::KvBlob`] that
    /// [`restore_prefix`](Self::restore_prefix) of the same model takes back.
    /// The payload is the runtime's own format; nothing here defines one.
    ///
    /// # Errors
    /// [`PrefixError::Unsupported`] (the default), or the runtime's failure.
    fn save_prefix(&mut self, _seq: SeqId, _tokens: &[i32]) -> Result<Vec<u8>, PrefixError<Self::Error>> {
        Err(PrefixError::Unsupported)
    }

    /// Replace sequence `seq` with the state in `blob`; returns the tokens it
    /// covers. The sequence then holds those tokens and has no logits: feed the
    /// rest of the prompt with [`prefill_suffix`](Self::prefill_suffix) before
    /// sampling. A blob that fails its digest, names other weights or does not
    /// fit this sequence is refused with [`PrefixError::Blob`].
    ///
    /// # Errors
    /// [`PrefixError::Unsupported`] (the default), [`PrefixError::Blob`], or the
    /// runtime's failure.
    fn restore_prefix(&mut self, _seq: SeqId, _blob: &[u8]) -> Result<Vec<i32>, PrefixError<Self::Error>> {
        Err(PrefixError::Unsupported)
    }

    /// Append `tokens` to what sequence `seq` already holds (after a
    /// [`prefill`](Self::prefill) or [`restore_prefix`](Self::restore_prefix))
    /// and leave the logits of the last one.
    ///
    /// # Errors
    /// [`PrefixError::Unsupported`] (the default), or the runtime's failure.
    fn prefill_suffix(
        &mut self,
        _seq: SeqId,
        _tokens: &[i32],
        _cancel: &AtomicBool,
    ) -> Result<Prefill, PrefixError<Self::Error>> {
        Err(PrefixError::Unsupported)
    }

    /// Drop what sequence `seq` holds after its first `keep` tokens, where it
    /// lies: the kept tokens are neither copied nor processed again. The
    /// sequence then holds exactly `keep` tokens and has no logits; feed the
    /// next tokens with [`prefill_suffix`](Self::prefill_suffix). Asking to
    /// keep everything the sequence holds changes nothing.
    ///
    /// # Errors
    /// [`PrefixError::Unsupported`] (the default); [`PrefixError::Blob`] when
    /// the sequence holds fewer than `keep` tokens; or the runtime's failure.
    fn trim_to(&mut self, _seq: SeqId, _keep: usize) -> Result<(), PrefixError<Self::Error>> {
        Err(PrefixError::Unsupported)
    }

    /// The tokens of `text` as plain text, with no chat template and no
    /// start-of-sequence token, or `Ok(None)` (the default) when this backend
    /// cannot tokenize on its own. The decision readout uses it to find the
    /// tokens of its option labels.
    ///
    /// # Errors
    /// When the runtime fails to tokenize.
    fn tokenize_plain(&mut self, _text: &str) -> Result<Option<Vec<i32>>, Self::Error> {
        Ok(None)
    }

    /// The raw logits of `tokens` at the position after what sequence `seq`
    /// holds, in the order of `tokens`, left by the last
    /// [`prefill`](Self::prefill), [`prefill_suffix`](Self::prefill_suffix) or
    /// [`decode`](Self::decode); `Ok(None)` (the default) when this backend
    /// does not expose logits. Nothing is sampled and no state changes.
    ///
    /// # Errors
    /// When `seq` is out of range, holds no logits, or a token is outside the
    /// vocabulary.
    fn token_logits(&mut self, _seq: SeqId, _tokens: &[i32]) -> Result<Option<Vec<f32>>, Self::Error> {
        Ok(None)
    }

    /// Counters since load.
    fn stats(&self) -> BackendStats;
}

/// A backend with no model, for tests of code that drives or budgets one.
pub mod fake {
    use std::sync::atomic::{AtomicBool, Ordering};

    use sha2::{Digest, Sha256};

    use super::{
        BackendBudget, BackendCaps, BackendStats, LayerRange, MemoryNeeds, ModelBackend, ModelSpec, Prefill, PrefixError,
        SampleParams, SeqId,
    };
    use crate::kv_migration::{KvBlob, ModelFingerprint};
    use crate::backend::Backend;
    use crate::ds4::stage::{FakeStage, StageRunner};

    /// Errors of the fake backend.
    #[derive(Debug, thiserror::Error, PartialEq, Eq)]
    pub enum FakeError {
        /// A sequence number the backend does not hold.
        #[error("sequence {0} is out of range")]
        Sequence(SeqId),
        /// A decode batch the backend cannot take.
        #[error("bad decode batch: {0}")]
        Batch(String),
        /// The budget the backend was loaded with is below what it needs.
        #[error("budget of {given} bytes is below the {needed} bytes the fake needs")]
        Budget {
            /// Bytes offered.
            given: u64,
            /// Bytes needed.
            needed: u64,
        },
    }

    /// What the fake needs from a node: `resident`, a 1 GiB headroom and,
    /// when `min_cache` is above zero, an expert cache of at least that much.
    pub const FAKE_HEADROOM: u64 = 1 << 30;

    /// Deterministic: the token after `t` is `(t * 31 + 7) % 251 + 1`, token 0
    /// is the stop token, and every token's text is its decimal number.
    #[derive(Debug)]
    pub struct FakeBackend {
        spec: ModelSpec,
        budget: BackendBudget,
        positions: Vec<usize>,
        last: Vec<i32>,
        /// A fold of every token a sequence holds: the fake's whole state, so
        /// that two sequences continue alike only if they hold the same tokens.
        state: Vec<u64>,
        digest: Option<[u8; 32]>,
        stats: BackendStats,
    }

    const fn fold(state: u64, token: i32) -> u64 {
        (state ^ (token as u32 as u64)).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(13) ^ 0x9E37_79B9_7F4A_7C15
    }

    impl FakeBackend {
        /// The budget this backend was loaded with.
        #[must_use]
        pub fn budget(&self) -> BackendBudget {
            self.budget
        }

        fn slot(&self, seq: SeqId) -> Result<usize, FakeError> {
            let i = seq as usize;
            if i < self.positions.len() { Ok(i) } else { Err(FakeError::Sequence(seq)) }
        }

        /// Use `digest` as the identity of these weights.
        #[must_use]
        pub fn with_model_digest(mut self, digest: [u8; 32]) -> Self {
            self.digest = Some(digest);
            self
        }

        /// Forget the weights' identity: the prefix store then bypasses this
        /// backend.
        #[must_use]
        pub fn without_prefix_support(mut self) -> Self {
            self.digest = None;
            self
        }

        /// The fold of every token sequence `seq` holds (0 for a bad sequence).
        #[must_use]
        pub fn state_digest(&self, seq: SeqId) -> u64 {
            self.slot(seq).map_or(0, |i| self.state[i])
        }

        /// The token the model puts after `token`.
        #[must_use]
        pub const fn next_after(token: i32) -> i32 {
            (token * 31 + 7) % 251 + 1
        }
    }

    impl ModelBackend for FakeBackend {
        type Error = FakeError;

        fn kind() -> Backend {
            Backend::LlamaCpp
        }

        fn needs(spec: &ModelSpec) -> Result<MemoryNeeds, FakeError> {
            // the file length stands for the resident weights; a path that is
            // not a file counts as 2 GiB so a test needs no file
            let resident = std::fs::metadata(&spec.path).map_or(2 << 30, |m| m.len());
            Ok(MemoryNeeds {
                resident_bytes: resident,
                kv_bytes: u64::from(spec.context_size) * u64::from(spec.max_sequences) * 1024,
                headroom_bytes: FAKE_HEADROOM,
                min_expert_cache_bytes: 0,
            })
        }

        fn load(spec: &ModelSpec, budget: &BackendBudget) -> Result<Self, FakeError> {
            let needs = Self::needs(spec)?;
            if budget.total_bytes() < needs.floor_bytes() {
                return Err(FakeError::Budget { given: budget.total_bytes(), needed: needs.floor_bytes() });
            }
            let n = spec.max_sequences.max(1) as usize;
            Ok(Self {
                spec: spec.clone(),
                budget: *budget,
                positions: vec![0; n],
                last: vec![1; n],
                state: vec![0; n],
                digest: Some(Sha256::digest(spec.path.to_string_lossy().as_bytes()).into()),
                stats: BackendStats::default(),
            })
        }

        fn load_stage(
            spec: &ModelSpec,
            _budget: &BackendBudget,
            range: LayerRange,
        ) -> Result<Option<Box<dyn StageRunner>>, FakeError> {
            let _ = spec;
            FakeStage::new(range.lo, range.hi)
                .map(|s| Some(Box::new(s) as Box<dyn StageRunner>))
                .map_err(|e| FakeError::Batch(e.to_string()))
        }

        fn capabilities(&self) -> BackendCaps {
            BackendCaps { max_sequences: self.spec.max_sequences.max(1), context_size: self.spec.context_size, stages: true }
        }

        fn encode_chat(&mut self, system: Option<&str>, prompt: &str) -> Result<Vec<i32>, FakeError> {
            let mut t: Vec<i32> = system.iter().flat_map(|s| s.bytes()).map(|b| i32::from(b) + 1).collect();
            t.extend(prompt.bytes().map(|b| i32::from(b) + 1));
            Ok(t)
        }

        fn prefill(&mut self, seq: SeqId, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill, FakeError> {
            let i = self.slot(seq)?;
            if cancel.load(Ordering::Relaxed) {
                return Ok(Prefill::Cancelled);
            }
            self.positions[i] = tokens.len();
            self.last[i] = tokens.last().copied().unwrap_or(1);
            self.state[i] = tokens.iter().fold(0, |s, &t| fold(s, t));
            self.stats.record_prefill(tokens.len(), 0.0);
            Ok(Prefill::Done)
        }

        fn decode(&mut self, batch: &[(SeqId, i32)]) -> Result<(), FakeError> {
            if batch.len() > self.positions.len() {
                return Err(FakeError::Batch(format!("{} entries, room for {}", batch.len(), self.positions.len())));
            }
            let mut seen = Vec::with_capacity(batch.len());
            for &(seq, _) in batch {
                let i = self.slot(seq)?;
                if seen.contains(&i) {
                    return Err(FakeError::Batch(format!("sequence {seq} twice")));
                }
                seen.push(i);
            }
            for &(seq, token) in batch {
                let i = seq as usize;
                self.positions[i] += 1;
                self.last[i] = token;
                self.state[i] = fold(self.state[i], token);
            }
            self.stats.record_decode(batch.len(), 0.0);
            Ok(())
        }

        fn sample(&mut self, seq: SeqId, _params: &SampleParams, rng: &mut u64) -> i32 {
            *rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            self.slot(seq).map_or(0, |i| Self::next_after(self.last[i]))
        }

        fn is_stop(&self, token: i32) -> bool {
            token == 0
        }

        fn token_bytes(&self, token: i32) -> Vec<u8> {
            token.to_string().into_bytes()
        }

        fn position(&self, seq: SeqId) -> usize {
            self.slot(seq).map_or(0, |i| self.positions[i])
        }

        fn stats(&self) -> BackendStats {
            self.stats
        }

        fn model_digest(&self) -> Option<[u8; 32]> {
            self.digest
        }

        fn save_prefix(&mut self, seq: SeqId, tokens: &[i32]) -> Result<Vec<u8>, PrefixError<FakeError>> {
            let (i, digest) = (self.slot(seq).map_err(PrefixError::Backend)?, self.digest.ok_or(PrefixError::Unsupported)?);
            if self.positions[i] != tokens.len() {
                return Err(PrefixError::Blob(format!("sequence holds {} tokens, asked to save {}", self.positions[i], tokens.len())));
            }
            let blob = KvBlob {
                model: ModelFingerprint(digest),
                prev_digest: [0; 32],
                base_pos: 0,
                tokens: tokens.to_vec(),
                payload: self.state[i].to_le_bytes().to_vec(),
            };
            Ok(blob.encode())
        }

        fn restore_prefix(&mut self, seq: SeqId, blob: &[u8]) -> Result<Vec<i32>, PrefixError<FakeError>> {
            let (i, digest) = (self.slot(seq).map_err(PrefixError::Backend)?, self.digest.ok_or(PrefixError::Unsupported)?);
            let b = KvBlob::decode(blob).map_err(|e| PrefixError::Blob(e.to_string()))?;
            if b.model != ModelFingerprint(digest) {
                return Err(PrefixError::Blob("blob is from other weights".into()));
            }
            let state = <[u8; 8]>::try_from(b.payload.as_slice()).map_err(|_| PrefixError::Blob("bad payload".into()))?;
            self.positions[i] = b.tokens.len();
            self.last[i] = b.tokens.last().copied().unwrap_or(1);
            self.state[i] = u64::from_le_bytes(state);
            Ok(b.tokens)
        }

        fn prefill_suffix(&mut self, seq: SeqId, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill, PrefixError<FakeError>> {
            let i = self.slot(seq).map_err(PrefixError::Backend)?;
            if cancel.load(Ordering::Relaxed) {
                return Ok(Prefill::Cancelled);
            }
            self.positions[i] += tokens.len();
            self.last[i] = tokens.last().copied().unwrap_or(self.last[i]);
            self.state[i] = tokens.iter().fold(self.state[i], |s, &t| fold(s, t));
            self.stats.record_prefill(tokens.len(), 0.0);
            Ok(Prefill::Done)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::{FAKE_HEADROOM, FakeBackend, FakeError};
    use super::*;

    fn spec(seqs: u32) -> ModelSpec {
        ModelSpec { max_sequences: seqs, context_size: 16, ..ModelSpec::new("no-such-file.gguf") }
    }

    fn budget_for(spec: &ModelSpec) -> BackendBudget {
        let n = FakeBackend::needs(spec).unwrap();
        BackendBudget {
            resident_bytes: n.resident_bytes,
            kv_bytes: n.kv_bytes,
            headroom_bytes: n.headroom_bytes,
            expert_cache_bytes: 0,
        }
    }

    const PARAMS: SampleParams = SampleParams { temperature: 0.0, top_p: 1.0, min_p: 0.0 };

    #[test]
    fn needs_floor_and_budget_total_add_up() {
        let n = MemoryNeeds { resident_bytes: 10, kv_bytes: 2, headroom_bytes: 3, min_expert_cache_bytes: 4 };
        assert_eq!(n.fixed_bytes(), 15);
        assert_eq!(n.floor_bytes(), 19);
        let b = BackendBudget { resident_bytes: 10, kv_bytes: 2, headroom_bytes: 3, expert_cache_bytes: 4 };
        assert_eq!(b.total_bytes(), 19);
        let huge = MemoryNeeds { resident_bytes: u64::MAX, ..n };
        assert_eq!(huge.floor_bytes(), u64::MAX);
    }

    #[test]
    fn load_refuses_a_budget_below_the_needs() {
        let s = spec(1);
        let mut b = budget_for(&s);
        b.resident_bytes -= 1;
        let e = FakeBackend::load(&s, &b).unwrap_err();
        assert!(matches!(e, FakeError::Budget { given, needed } if given + 1 == needed));
        assert!(FakeBackend::load(&s, &budget_for(&s)).is_ok());
    }

    #[test]
    fn the_backend_keeps_the_budget_it_was_given() {
        let s = spec(1);
        let b = budget_for(&s);
        let be = FakeBackend::load(&s, &b).unwrap();
        assert_eq!(be.budget(), b);
        assert_eq!(b.headroom_bytes, FAKE_HEADROOM);
    }

    #[test]
    fn prefill_decode_sample_follow_the_model() {
        let s = spec(1);
        let mut be = FakeBackend::load(&s, &budget_for(&s)).unwrap();
        let toks = be.encode_chat(Some("s"), "hi").unwrap();
        assert_eq!(be.prefill(0, &toks, &AtomicBool::new(false)).unwrap(), Prefill::Done);
        assert_eq!(be.position(0), 3);
        let mut rng = 1;
        let t = be.sample(0, &PARAMS, &mut rng);
        assert_eq!(t, FakeBackend::next_after(i32::from(b'i') + 1));
        be.decode(&[(0, t)]).unwrap();
        assert_eq!(be.position(0), 4);
        let st = be.stats();
        assert_eq!((st.prefill_tokens, st.decode_tokens, st.decode_steps), (3, 1, 1));
    }

    #[test]
    fn a_batch_advances_each_sequence_alone() {
        let s = spec(3);
        let mut be = FakeBackend::load(&s, &budget_for(&s)).unwrap();
        let never = AtomicBool::new(false);
        be.prefill(0, &[5], &never).unwrap();
        be.prefill(2, &[9, 9, 9], &never).unwrap();
        be.decode(&[(0, 5), (2, 9)]).unwrap();
        assert_eq!((be.position(0), be.position(1), be.position(2)), (2, 0, 4));
        assert_eq!(be.capabilities().max_sequences, 3);
    }

    #[test]
    fn bad_batches_are_refused() {
        let s = spec(2);
        let mut be = FakeBackend::load(&s, &budget_for(&s)).unwrap();
        assert_eq!(be.decode(&[(2, 1)]), Err(FakeError::Sequence(2)));
        assert!(matches!(be.decode(&[(0, 1), (0, 1)]), Err(FakeError::Batch(_))));
        assert!(matches!(be.decode(&[(0, 1), (1, 1), (0, 1)]), Err(FakeError::Batch(_))));
        assert_eq!(be.stats().decode_steps, 0, "a refused batch moves nothing");
    }

    #[test]
    fn a_cancelled_prefill_leaves_the_sequence_alone() {
        let s = spec(1);
        let mut be = FakeBackend::load(&s, &budget_for(&s)).unwrap();
        assert_eq!(be.prefill(0, &[1, 2], &AtomicBool::new(true)).unwrap(), Prefill::Cancelled);
        assert_eq!(be.position(0), 0);
    }

    #[test]
    fn a_stage_opens_where_the_backend_has_stages() {
        let s = spec(1);
        let st = FakeBackend::load_stage(&s, &budget_for(&s), LayerRange { lo: 0, hi: 3 }).unwrap();
        assert!(st.is_some());
        assert!(FakeBackend::load_stage(&s, &budget_for(&s), LayerRange { lo: 9, hi: 3 }).is_err());
    }
}
