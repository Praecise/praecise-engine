//! llama.cpp as a [`ModelBackend`].
//!
//! A thin driver over the bundled llama.cpp: one model, one context holding
//! [`ModelSpec::max_sequences`] sequences, and the same `llama_decode` calls
//! the other llama.cpp paths of this crate make. It does not replace
//! [`crate::batching::BatchEngine`], which keeps its own scheduler; it is the
//! backend a caller uses when it drives prefill and decode itself, the way the
//! ds4 engine does.
//!
//! Compiled only with `bundled-llama`.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::kv_migration::{ModelFingerprint, SequenceExport, SequenceImport};
use crate::model_backend::{
    BackendBudget, BackendCaps, BackendStats, MemoryNeeds, ModelBackend, ModelSpec, Prefill, PrefixError, SampleParams,
    SeqId,
};
use crate::prompt::render_chatml_prompt;
use crate::result::ChatMessage;

/// Headroom a llama.cpp model is given beyond its weights: compute buffers
/// and the system. An estimate, not a measurement; the KV cache is allocated
/// by llama.cpp from the context size inside it.
pub const HEADROOM_BYTES: u64 = 1 << 30;

/// Largest piece a token can spell, in bytes.
const PIECE_BYTES: usize = 128;

/// A llama.cpp model and the context holding its sequences.
pub struct LlamaCppBackend {
    // dropped first: the context borrows the model below
    ctx: LlamaContext<'static>,
    model: Box<LlamaModel>,
    _backend: Arc<LlamaBackend>,
    batch: LlamaBatch<'static>,
    n_batch: usize,
    context_size: u32,
    positions: Vec<usize>,
    decode_seen: Vec<bool>,
    /// Row of the last decode that holds each sequence's logits.
    logit_row: Vec<Option<i32>>,
    stats: BackendStats,
    /// Set by [`Self::with_prefix_support`]: the weights' identity and the
    /// sequence id kept free for staging a save or restore.
    prefix: Option<(ModelFingerprint, i32)>,
}

// SAFETY: the context is owned by this value and used only through `&mut
// self` (or `&self` reads that do not touch llama.cpp state); the model it
// points to is `Send + Sync` and lives in the box next to it.
unsafe impl Send for LlamaCppBackend {}

impl std::fmt::Debug for LlamaCppBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaCppBackend")
            .field("context_size", &self.context_size)
            .field("sequences", &self.positions.len())
            .finish_non_exhaustive()
    }
}

impl LlamaCppBackend {
    /// Load `spec` into an already initialised llama.cpp `backend` (a process
    /// can initialise it once; [`ModelBackend::load`] does it for a caller
    /// that has none).
    ///
    /// # Errors
    /// [`Error::Inference`] when the budget is below the needs, or llama.cpp
    /// refuses the file or the context.
    pub fn load_with(backend: Arc<LlamaBackend>, spec: &ModelSpec, budget: &BackendBudget) -> Result<Self> {
        Self::load_with_microbatch(backend, spec, budget, None)
    }

    /// As [`Self::load_with`], with an optional cap on the physical rows
    /// per graph. Logical batch and KV capacity stay unchanged. Benchmark
    /// prefill and decode before choosing a cap for a particular model.
    ///
    /// # Errors
    /// As [`Self::load_with`]. A cap requires a causal decoder.
    pub fn load_with_microbatch(
        backend: Arc<LlamaBackend>,
        spec: &ModelSpec,
        budget: &BackendBudget,
        cap: Option<NonZeroU32>,
    ) -> Result<Self> {
        let needs = Self::needs(spec)?;
        if budget.total_bytes() < needs.floor_bytes() {
            return Err(Error::InsufficientMemory {
                model_id: spec.path.display().to_string(),
                required_mb: needs.floor_bytes() >> 20,
                available_mb: budget.total_bytes() >> 20,
            });
        }
        // The backend defaults to -1 (offload every layer), even when
        // callers explicitly request a CPU reference.
        let mp = LlamaModelParams::default().with_n_gpu_layers(if spec.accelerated { u32::MAX } else { 0 });
        let model = Box::new(
            LlamaModel::load_from_file(&backend, &spec.path, &mp)
                .map_err(|e| Error::Inference(format!("loading {}: {e}", spec.path.display())))?,
        );
        let seqs = spec.max_sequences.max(1);
        let n_ctx = spec.context_size.saturating_mul(seqs);
        let mut cp = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_seq_max(seqs)
            .with_offload_kqv(spec.accelerated)
            .with_op_offload(spec.accelerated);
        if let Some(cap) = cap {
            if model.has_encoder() || !model.has_decoder() || model.is_diffusion() {
                return Err(Error::Inference("microbatch tuning requires a causal decoder".into()));
            }
            let rows = cap.get().min(cp.n_ubatch());
            cp = cp.with_n_ubatch(rows);
        }
        if spec.threads > 0 {
            let t = i32::try_from(spec.threads).unwrap_or(i32::MAX);
            cp = cp.with_n_threads(t).with_n_threads_batch(t);
        }
        // SAFETY: the model is heap-allocated and never moved or dropped
        // before the context: `ctx` is the first field, so it drops first.
        let model_ref: &'static LlamaModel = unsafe { &*std::ptr::from_ref::<LlamaModel>(&*model) };
        let ctx = model_ref
            .new_context(&backend, cp)
            .map_err(|e| Error::Inference(format!("llama.cpp context: {e}")))?;
        let n_batch = ctx.n_batch() as usize;
        Ok(Self {
            ctx,
            model,
            _backend: backend,
            batch: LlamaBatch::new(n_batch.max(seqs as usize), 1),
            n_batch,
            context_size: spec.context_size,
            positions: vec![0; seqs as usize],
            decode_seen: vec![false; seqs as usize],
            logit_row: vec![None; seqs as usize],
            stats: BackendStats::default(),
            prefix: None,
        })
    }

    /// Inspect metadata and buffer placement without opening a second copy.
    #[must_use]
    pub fn model(&self) -> &LlamaModel {
        &self.model
    }

    /// Let the prefix store save and restore sequences of this backend.
    ///
    /// `model` is the identity of the weights (the digest the host fetched
    /// them by, or [`ModelFingerprint::of_file`]); `scratch` is a sequence id
    /// of the context that [`ModelBackend::save_prefix`] and
    /// [`ModelBackend::restore_prefix`] stage through. It must be below the
    /// context's sequence count and never be served as a sequence, so load
    /// with `max_sequences` one above the sequences served. Without this call
    /// both return [`PrefixError::Unsupported`].
    #[must_use]
    pub fn with_prefix_support(mut self, model: ModelFingerprint, scratch: u32) -> Self {
        self.prefix = i32::try_from(scratch).ok().map(|s| (model, s));
        self
    }

    /// Decode `tokens` onto sequence `seq` after the positions it holds, and
    /// leave the logits of the last token.
    fn prefill_from(&mut self, i: usize, seq: SeqId, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill> {
        let started = Instant::now();
        self.logit_row.iter_mut().for_each(|r| *r = None);
        let seq_id = i32::try_from(seq).map_err(batch_err)?;
        let base = self.positions[i];
        let mut done = 0;
        while done < tokens.len() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Prefill::Cancelled);
            }
            let chunk = &tokens[done..tokens.len().min(done + self.n_batch)];
            self.batch.clear();
            for (j, t) in chunk.iter().enumerate() {
                let last = done + j + 1 == tokens.len();
                let pos = i32::try_from(base + done + j).map_err(batch_err)?;
                self.batch.add(LlamaToken(*t), pos, &[seq_id], last).map_err(batch_err)?;
            }
            self.ctx
                .decode(&mut self.batch)
                .map_err(|e| Error::Inference(format!("prefill decode failed: {e}")))?;
            done += chunk.len();
            self.positions[i] = base + done;
            if done == tokens.len() {
                self.logit_row[i] = Some(self.batch.n_tokens() - 1);
            }
        }
        self.stats.record_prefill(tokens.len(), started.elapsed().as_secs_f64());
        Ok(Prefill::Done)
    }

    fn slot(&self, seq: SeqId) -> Result<usize> {
        let i = seq as usize;
        if i < self.positions.len() {
            Ok(i)
        } else {
            Err(Error::Inference(format!("sequence {seq} is out of range")))
        }
    }
}

/// Enumerate the conventional GGUF split that llama.cpp loads implicitly.
/// Callers can use this same list for admission and checkpoint digests.
///
/// # Errors
/// A numbered checkpoint must be opened at its first shard.
pub fn weight_files(path: &std::path::Path) -> Result<Vec<std::path::PathBuf>> {
    let split = path.file_name().and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(".gguf"))
        .and_then(|base| base.rsplit_once("-of-"))
        .and_then(|(first, total)| first.rsplit_once('-').map(|(stem, part)| (stem, part, total)))
        .filter(|(_, part, total)| part.len() == 5 && total.len() == 5
            && part.bytes().chain(total.bytes()).all(|b| b.is_ascii_digit()));
    let Some((stem, part, total)) = split else {
        return Ok(vec![path.to_owned()]);
    };
    let n: u16 = total.parse().map_err(batch_err)?;
    if part != "00001" || n == 0 {
        return Err(Error::Inference("open the first GGUF shard (-00001-of-NNNNN.gguf)".into()));
    }
    Ok((1..=n).map(|i| path.with_file_name(format!("{stem}-{i:05}-of-{total}.gguf"))).collect())
}

fn batch_err(e: impl std::fmt::Display) -> Error {
    Error::Inference(format!("llama.cpp batch: {e}"))
}

impl ModelBackend for LlamaCppBackend {
    type Error = Error;

    fn kind() -> Backend {
        Backend::LlamaCpp
    }

    fn needs(spec: &ModelSpec) -> Result<MemoryNeeds> {
        let weights = weight_files(&spec.path)?.iter().try_fold(0u64, |sum, path| {
            let bytes = std::fs::metadata(path)?.len();
            sum.checked_add(bytes).ok_or_else(|| Error::Inference("GGUF size overflow".into()))
        })?;
        Ok(MemoryNeeds { resident_bytes: weights, kv_bytes: 0, headroom_bytes: HEADROOM_BYTES, min_expert_cache_bytes: 0 })
    }

    fn load(spec: &ModelSpec, budget: &BackendBudget) -> Result<Self> {
        let backend = LlamaBackend::init().map_err(|e| Error::Inference(format!("llama.cpp backend: {e}")))?;
        Self::load_with(Arc::new(backend), spec, budget)
    }

    fn capabilities(&self) -> BackendCaps {
        BackendCaps {
            max_sequences: u32::try_from(self.positions.len()).unwrap_or(u32::MAX),
            context_size: self.context_size,
            stages: false,
        }
    }

    fn encode_chat(&mut self, system: Option<&str>, prompt: &str) -> Result<Vec<i32>> {
        let mut messages = Vec::new();
        if let Some(s) = system {
            messages.push(ChatMessage::new("system", s));
        }
        messages.push(ChatMessage::new("user", prompt));
        let text = render_chatml_prompt(&messages);
        let tokens = self
            .model
            .str_to_token(&text, AddBos::Always)
            .map_err(|e| Error::Inference(format!("tokenizing the prompt: {e}")))?;
        Ok(tokens.into_iter().map(|t| t.0).collect())
    }

    fn prefill(&mut self, seq: SeqId, tokens: &[i32], cancel: &AtomicBool) -> Result<Prefill> {
        let i = self.slot(seq)?;
        self.logit_row.iter_mut().for_each(|r| *r = None);
        self.ctx
            .clear_kv_cache_seq(Some(seq), None, None)
            .map_err(|e| Error::Inference(format!("clearing sequence {seq}: {e}")))?;
        self.positions[i] = 0;
        self.prefill_from(i, seq, tokens, cancel)
    }

    fn decode(&mut self, batch: &[(SeqId, i32)]) -> Result<()> {
        if batch.len() > self.positions.len() {
            return Err(Error::Inference(format!("{} entries for {} sequences", batch.len(), self.positions.len())));
        }
        self.decode_seen.fill(false);
        for &(seq, _) in batch {
            let i = self.slot(seq)?;
            if self.decode_seen[i] {
                return Err(Error::Inference(format!("sequence {seq} twice in one batch")));
            }
            self.decode_seen[i] = true;
        }
        let started = Instant::now();
        self.batch.clear();
        for &(seq, token) in batch {
            let i = seq as usize;
            let pos = i32::try_from(self.positions[i]).map_err(batch_err)?;
            let seq_id = i32::try_from(seq).map_err(batch_err)?;
            self.batch.add(LlamaToken(token), pos, &[seq_id], true).map_err(batch_err)?;
        }
        self.ctx.decode(&mut self.batch).map_err(|e| Error::Inference(format!("decode failed: {e}")))?;
        self.logit_row.iter_mut().for_each(|r| *r = None);
        for (row, &(seq, _)) in batch.iter().enumerate() {
            let i = seq as usize;
            self.positions[i] += 1;
            self.logit_row[i] = Some(i32::try_from(row).map_err(batch_err)?);
        }
        self.stats.record_decode(batch.len(), started.elapsed().as_secs_f64());
        Ok(())
    }

    fn sample(&mut self, seq: SeqId, params: &SampleParams, rng: &mut u64) -> i32 {
        let Some(row) = self.slot(seq).ok().and_then(|i| self.logit_row[i]) else {
            return self.model.token_eos().0;
        };
        // xorshift64*: the caller's state advances, the draw is seeded from it
        *rng ^= *rng >> 12;
        *rng ^= *rng << 25;
        *rng ^= *rng >> 27;
        // Preserve the caller's RNG progression, including greedy draws.
        if params.temperature <= 0.0 {
            if let Some(token) = crate::sampling::unique_argmax(self.ctx.get_logits_ith(row)) {
                return token;
            }
        }
        let seed = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32;
        let mut sampler = if params.temperature <= 0.0 {
            LlamaSampler::greedy()
        } else {
            let mut stages = vec![LlamaSampler::temp(params.temperature), LlamaSampler::top_p(params.top_p, 1)];
            if params.min_p > 0.0 {
                stages.push(LlamaSampler::min_p(params.min_p, 1));
            }
            stages.push(LlamaSampler::dist(seed));
            LlamaSampler::chain_simple(stages)
        };
        sampler.sample(&self.ctx, row).0
    }

    fn is_stop(&self, token: i32) -> bool {
        self.model.is_eog_token(LlamaToken(token))
    }

    fn token_bytes(&self, token: i32) -> Vec<u8> {
        self.model.token_to_piece_bytes(LlamaToken(token), PIECE_BYTES, false, None).unwrap_or_default()
    }

    fn position(&self, seq: SeqId) -> usize {
        self.slot(seq).map_or(0, |i| self.positions[i])
    }

    fn tokenize_plain(&mut self, text: &str) -> Result<Option<Vec<i32>>> {
        let tokens = self
            .model
            .str_to_token(text, AddBos::Never)
            .map_err(|e| Error::Inference(format!("tokenizing option text: {e}")))?;
        Ok(Some(tokens.into_iter().map(|t| t.0).collect()))
    }

    fn token_logits(&mut self, seq: SeqId, tokens: &[i32]) -> Result<Option<Vec<f32>>> {
        let i = self.slot(seq)?;
        let row = self.logit_row[i].ok_or_else(|| Error::Inference(format!("sequence {seq} holds no logits")))?;
        let logits = self.ctx.get_logits_ith(row);
        tokens
            .iter()
            .map(|&t| {
                usize::try_from(t)
                    .ok()
                    .and_then(|u| logits.get(u).copied())
                    .ok_or_else(|| Error::Inference(format!("token {t} is outside the vocabulary")))
            })
            .collect::<Result<Vec<f32>>>()
            .map(Some)
    }

    fn stats(&self) -> BackendStats {
        self.stats
    }

    fn model_digest(&self) -> Option<[u8; 32]> {
        self.prefix.map(|(m, _)| m.0)
    }

    fn save_prefix(&mut self, seq: SeqId, tokens: &[i32]) -> std::result::Result<Vec<u8>, PrefixError<Error>> {
        let (model, scratch) = self.prefix.ok_or(PrefixError::Unsupported)?;
        let i = self.slot(seq).map_err(PrefixError::Backend)?;
        let seq_id = i32::try_from(seq).map_err(|e| PrefixError::Blob(e.to_string()))?;
        if self.positions[i] != tokens.len() || seq_id == scratch {
            return Err(PrefixError::Blob(format!(
                "sequence {seq} does not hold exactly the {} tokens to save",
                tokens.len()
            )));
        }
        let ids: Vec<LlamaToken> = tokens.iter().map(|t| LlamaToken(*t)).collect();
        // wraps the KV-transfer blob of kv_migration; the payload is llama.cpp's own sequence state
        SequenceExport::new(model, seq_id, scratch).export(&mut self.ctx, &ids).map_err(PrefixError::Backend)
    }

    fn restore_prefix(&mut self, seq: SeqId, blob: &[u8]) -> std::result::Result<Vec<i32>, PrefixError<Error>> {
        let (model, scratch) = self.prefix.ok_or(PrefixError::Unsupported)?;
        let i = self.slot(seq).map_err(PrefixError::Backend)?;
        let seq_id = i32::try_from(seq).map_err(|e| PrefixError::Blob(e.to_string()))?;
        if seq_id == scratch {
            return Err(PrefixError::Blob(format!("sequence {seq} is the staging sequence")));
        }
        self.logit_row[i] = None;
        self.positions[i] = 0;
        self.ctx
            .clear_kv_cache_seq(Some(seq), None, None)
            .map_err(|e| PrefixError::Backend(Error::Inference(format!("clearing sequence {seq}: {e}"))))?;
        match SequenceImport::new(model, seq_id, scratch).apply(&mut self.ctx, blob) {
            Ok(b) => {
                self.positions[i] = b.tokens.len();
                Ok(b.tokens)
            }
            Err(e @ (Error::KvBlob(_) | Error::ModelMismatch { .. } | Error::KvSequence(_))) => {
                let _ = self.ctx.clear_kv_cache_seq(Some(seq), None, None);
                Err(PrefixError::Blob(e.to_string()))
            }
            Err(e) => Err(PrefixError::Backend(e)),
        }
    }

    fn prefill_suffix(
        &mut self,
        seq: SeqId,
        tokens: &[i32],
        cancel: &AtomicBool,
    ) -> std::result::Result<Prefill, PrefixError<Error>> {
        let i = self.slot(seq).map_err(PrefixError::Backend)?;
        self.prefill_from(i, seq, tokens, cancel).map_err(PrefixError::Backend)
    }

    fn trim_to(&mut self, seq: SeqId, keep: usize) -> std::result::Result<(), PrefixError<Error>> {
        let i = self.slot(seq).map_err(PrefixError::Backend)?;
        let held = self.positions[i];
        if keep > held {
            return Err(PrefixError::Blob(format!("sequence {seq} holds {held} tokens, fewer than the {keep} to keep")));
        }
        if keep == held {
            return Ok(());
        }
        let from = u32::try_from(keep).map_err(|e| PrefixError::Blob(e.to_string()))?;
        self.ctx
            .clear_kv_cache_seq(Some(seq), Some(from), None)
            .map_err(|e| PrefixError::Backend(Error::Inference(format!("trimming sequence {seq} to {keep}: {e}"))))?;
        self.positions[i] = keep;
        self.logit_row[i] = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_counts_the_complete_split_before_opening_a_model() {
        let dir = std::env::temp_dir().join(format!("praecise-shards-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let first = dir.join("test-Q4-00001-of-00002.gguf");
        let last = dir.join("test-Q4-00002-of-00002.gguf");
        std::fs::write(&first, [0; 23]).unwrap();
        let spec = ModelSpec::new(&first);
        assert!(LlamaCppBackend::needs(&spec).is_err());
        std::fs::write(&last, [0; 45]).unwrap();
        assert_eq!(LlamaCppBackend::needs(&spec).unwrap().resident_bytes, 68);
        assert!(LlamaCppBackend::needs(&ModelSpec::new(&last)).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The decision readout on a real instruct model, for the model gate.
    /// `PRAECISE_TEST_DECIDE_MODEL` is the path of a small instruct GGUF.
    #[test]
    #[ignore = "needs a small instruct GGUF: PRAECISE_TEST_DECIDE_MODEL"]
    fn decide_reads_option_probabilities_from_a_real_model() {
        use crate::decide::{DecideConfig, DecideRequest, decide};
        let path = std::env::var("PRAECISE_TEST_DECIDE_MODEL").expect("PRAECISE_TEST_DECIDE_MODEL");
        let mut spec = ModelSpec::new(&path);
        spec.max_sequences = 2; // one served, one for staging a saved prefix
        let needs = LlamaCppBackend::needs(&spec).unwrap();
        let budget = BackendBudget {
            resident_bytes: needs.resident_bytes,
            kv_bytes: needs.kv_bytes,
            headroom_bytes: needs.headroom_bytes,
            expert_cache_bytes: 0,
        };
        let mut backend = LlamaCppBackend::load(&spec, &budget)
            .unwrap()
            .with_prefix_support(ModelFingerprint::of_file(&path).unwrap(), 1);
        let request = DecideRequest::parse(
            r#"{"model":"test","state":"Paris is the capital of France and sits on the Seine.",
                "questions":{
                  "city":{"type":"choice","instructions":"Which city does the text say is the capital of France?",
                          "criteria":{"paris":"Paris","rome":"Rome","madrid":"Madrid"}},
                  "river":{"type":"noul","instructions":"Does the text mention a river?"}}}"#,
        )
        .unwrap();
        let response = decide(&mut backend, &request, &DecideConfig::deterministic(), None).unwrap();
        let city = &response.answers["city"];
        let sum: f64 = city.probabilities.values().sum();
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        assert_eq!(city.choice.as_deref(), Some("paris"));
        assert!(city.decision_digest.is_some());
        let again = decide(&mut backend, &request, &DecideConfig::deterministic(), None).unwrap();
        assert_eq!(again.answers["city"].decision_digest, city.decision_digest, "same inputs, same digest");
    }

    #[test]
    fn needs_read_the_file_size_and_nothing_else() {
        let f = std::env::temp_dir().join(format!("praecise-llama-needs-{}.gguf", std::process::id()));
        std::fs::write(&f, vec![0u8; 4096]).unwrap();
        let n = LlamaCppBackend::needs(&ModelSpec::new(&f)).unwrap();
        assert_eq!(n.resident_bytes, 4096);
        assert_eq!(n.headroom_bytes, HEADROOM_BYTES);
        assert_eq!(n.min_expert_cache_bytes, 0, "llama.cpp has no expert cache of its own");
        std::fs::remove_file(&f).unwrap();
        assert!(LlamaCppBackend::needs(&ModelSpec::new(&f)).is_err());
    }

    #[test]
    fn a_budget_below_the_needs_is_refused_before_the_file_is_read() {
        let f = std::env::temp_dir().join(format!("praecise-llama-budget-{}.gguf", std::process::id()));
        std::fs::write(&f, vec![0u8; 4096]).unwrap();
        let backend = LlamaBackend::init();
        // the backend can be initialised once per process: another test may hold it
        let Ok(backend) = backend else {
            std::fs::remove_file(&f).unwrap();
            return;
        };
        let e = LlamaCppBackend::load_with(Arc::new(backend), &ModelSpec::new(&f), &BackendBudget::default()).unwrap_err();
        assert!(matches!(e, Error::InsufficientMemory { .. }), "{e}");
        std::fs::remove_file(&f).unwrap();
    }

    #[test]
    fn the_backend_is_llama_cpp() {
        assert_eq!(LlamaCppBackend::kind(), Backend::LlamaCpp);
    }
}
