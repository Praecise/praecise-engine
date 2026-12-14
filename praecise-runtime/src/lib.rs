//! Praecise general inference-acceleration runtime.
//!
//! Backend-agnostic acceleration on top of an inference backend (llama.cpp
//! first). Provides the generation API — configuration, results, sampling and
//! speculative-decode orchestration (block/DFlash and multi-token-prediction).
//!
//! ## Backend loading is configurable — never loaded twice
//!
//! The llama.cpp backend is an **optional** dependency, enabled by the
//! `bundled-llama` feature:
//!
//! - **Standalone consumer** — enable `bundled-llama` (or an accelerator
//!   feature such as `cuda`, which implies it). Praecise pulls, builds and
//!   initialises the backend.
//! - **Host that already links llama-cpp-2** — depend on this crate WITHOUT
//!   `bundled-llama` and pass in the host's existing backend and model handles.
//!   The native `libllama` and its GPU context are then loaded exactly once
//!   instead of a second copy contending for the device.
//!
//! The backend-agnostic surface — [`config::GenerationConfig`],
//! [`result::InferenceResult`], [`result::StopReason`], [`error::Error`] —
//! compiles and is usable with or without a bundled backend.

/// Stage attestation: hashes of what a stage computed, a chain digest, a replay
/// verifier and a seeded spot-check sampler. Backend-agnostic.
pub mod attestation;
/// Admission and queueing: a two-term cost model (prefill and decode learned
/// separately), a queue-wait SLO instead of an end-to-end deadline, and a
/// scheduler that answers with an ETA before it ever refuses. Backend-agnostic.
pub mod admission;
/// Backend selection: which inference runtime executes a request, and what
/// each one is actually capable of. Backend-agnostic by construction.
pub mod backend;
/// Allocator simulation — **retired**. Its cost model was refuted by
/// measurement; kept as a record of a self-consistent simulation being wrong.
pub mod bench_alloc;
/// Concurrency sweep: valid output per hour at each level, a marginal-gain
/// stopping rule, a validity gate, and a pinned configuration. Backend-agnostic.
pub mod concurrency_sweep;
pub mod config;
pub mod denoise;
pub mod ds4;
/// Published speculative drafters, their licences, and the known ways a
/// deployment silently underperforms. Backend-agnostic catalogue data.
pub mod drafters;
/// Entropy-routed speculation: deciding which positions are worth drafting at
/// all, rather than how to draft them better. Backend-agnostic.
pub mod entropy;
pub mod error;
/// The hardware layer: which accelerators the machine has (every vendor),
/// which backend drives each, and the decode ceiling their memory sets.
pub use praecise_hardware as hardware;
/// Moving a live sequence's KV cache between engine instances of the same
/// model: versioned, integrity-checked, incremental blobs. The format and its
/// checks are backend-agnostic; export and import need a bundled backend.
pub mod kv_migration;
/// N-gram self-speculation. Backend-agnostic: it drafts from token history
/// alone, so it compiles and is useful with or without a bundled backend.
pub mod ngram;
/// PRAX — **retired**. Draft-block sizing, measured on hardware to have no
/// effect on throughput (~5% across a 16x range, non-monotonic). Kept for the
/// negative result; nothing calls it. See the module docs.
pub mod model_backend;
pub mod prax;
/// Prefix reuse across requests: what each kind of model memory can rewind,
/// where checkpoints go, and whose cache a request may match. Backend-agnostic.
pub mod prefix_cache;
/// A persistent prefix store: backend state for prompt prefixes kept on disk,
/// found by longest prefix, bounded by a budget.
pub mod prefix_store;
/// Layer-pipeline serving: one model's blocks split across machines on a LAN.
pub mod pipeline;
pub mod prompt;
/// Speculation policy: which drafting method and how long a block, given the
/// model, the hardware and the current load. Backend-agnostic — it is a
/// decision, not a mechanism.
pub mod spec_policy;
pub mod result;
/// Request shaping: grouping and rewriting requests so a batch is cheap before
/// it reaches a backend. Backend-agnostic.
pub mod shaping;
/// Draft verification: acceptance relations, and multi-draft sampling without
/// replacement. Backend-agnostic.
pub mod verify;
/// Standby weights: resident in host RAM without engine or device memory, and
/// a fast activation into a serving model. Unix only.
#[cfg(unix)]
pub mod staging;
pub mod stream;
pub mod toploc;

/// llama.cpp sampler-chain assembly. Compiled only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod sampling;

/// Chat turns rendered through the model's own template, and replies read
/// back into answer, reasoning and tool calls. Compiled only with a bundled
/// backend.
#[cfg(feature = "bundled-llama")]
pub mod chat_format;

/// Continuous batching engine. Compiled only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod batching;

#[cfg(feature = "bundled-llama")]
pub mod denoise_engine;

/// llama.cpp as a [`model_backend::ModelBackend`]. Compiled only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod llama_backend;

/// Loaded model + drafter handles. Compiled only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod loaded;

/// N-gram self-speculative decode. Compiled only with a bundled backend;
/// the cache itself (`ngram`) is backend-agnostic.
#[cfg(feature = "bundled-llama")]
pub mod ngram_decode;

/// Self-speculative decode (DFlash / MTP). Compiled only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod speculative;

/// Cross-encoder reranking. Compiled only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod rerank;

/// The decision request and answer types and the probability arithmetic, with
/// no backend.
pub mod decision_types;

/// Typed decisions from any instruct model: option scores read in one
/// forward pass, with order rotation, shared-state batching and a digest.
pub mod decide;
/// What a set of typed questions would cost on this machine now, by the way
/// they are run, before any is run: queue delay, runtime, memory and an expiry.
pub mod quote;
/// Calibration of the `decide` probabilities: temperature fit, ECE,
/// abstain and the option-subset ensemble.
pub mod decide_calibration;

/// Decision models: typed questions answered in one forward pass. Compiled
/// only with a bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod decision;

/// Pooled embeddings of text, pictures and video. Compiled only with a
/// bundled backend.
#[cfg(feature = "bundled-llama")]
pub mod embed;

/// Pictures and video frames as input. Compiled only with `mtmd`.
#[cfg(feature = "mtmd")]
pub mod media;

/// Speech synthesis through an audio projector. Compiled only with `mtmd`.
#[cfg(feature = "mtmd")]
pub mod speech;

/// Full-duplex speech sessions: turn-taking and barge-in over a live stream.
pub mod duplex;

/// Spoken replies from an omni model: the reading model writes, the talker
/// speaks while it writes. Compiled only with `mtmd`.
#[cfg(feature = "mtmd")]
pub mod omni;

/// Image generation on a language backbone (discrete image tokens and in-sequence flow
/// matching). Compiled only with `image-gen`.
#[cfg(feature = "image-gen")]
pub mod image_gen;

pub use admission::{
    Class as AdmissionClass, Client as AdmissionClient, CostModel, Decision as AdmissionDecision, Estimate, Observation,
    Policy as AdmissionPolicy, Refusal as AdmissionRefusal, Scheduler, Shape,
};
pub use config::GenerationConfig;
pub use backend::{plan_for as plan_speculation_for, Backend, Capabilities, Integration};
pub use drafters::{preflight as preflight_drafter, DeploymentIntent, Drafter, Licence, Trap};
pub use entropy::{block_size_for, EntropyThresholds, Regime, RegimeTracker};
pub use error::{Error, Result};
pub use shaping::{group_by_class, BatchClass, Rewrite};
pub use prax::{Allocation, Prax, Signals};
pub use verify::{acceptance_rate, expected_tokens, MultiDraftSampling};
pub use kv_migration::{ImportChain, KvBlob, ModelFingerprint, KV_BLOB_VERSION};
#[cfg(feature = "bundled-llama")]
pub use kv_migration::{SequenceExport, SequenceImport};
#[cfg(unix)]
pub use staging::StagedWeights;
pub use ngram::NgramCache;
pub use spec_policy::{plan as plan_speculation, LoadState, ModelProfile, SpecMethod, SpecPlan, SpecPolicy};
pub use prompt::render_chatml_prompt;
pub use result::{ChatMessage, InferenceResult, ParsedReply, ParsedToolCall, ReplyDelta, StopReason};
pub use stream::{matched_stop_len, Reply, ReplyFormat, ReplyReader, StopStream};

#[cfg(feature = "bundled-llama")]
pub use batching::{
    max_slots, BatchEngine, BatchLimits, BatchPrompt, BatchRequest, ScoreRows, SequenceHandoff, SequenceResume,
    SequenceTicket,
};
#[cfg(feature = "bundled-llama")]
pub use chat_format::{ChatFormat, ChatStream, ChatTemplateSource, ChatTurn};
#[cfg(feature = "bundled-llama")]
pub use loaded::{attach_adapter, AdapterSpec, LoadedDrafter, LoadedModel};
#[cfg(feature = "bundled-llama")]
pub use sampling::{build_sampler_chain, build_sampler_chain_with_grammar};
#[cfg(feature = "bundled-llama")]
pub use ngram_decode::{generate_ngram_speculative, NgramStats};
#[cfg(feature = "bundled-llama")]
pub use speculative::generate_speculative;
