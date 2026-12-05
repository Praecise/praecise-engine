//! The ds4 engine: Amazon Ergo (1.1T parameters) on one machine, experts
//! streamed from the SSD.
//!
//! ds4 (antirez/ds4, MIT) runs the file layout its author converted Ergo to,
//! and upstream llama.cpp cannot serve that size on one box: its CPU-only
//! mmap path reads prompts at 0.3 tokens/s and the hybrid GPU+CPU path tries
//! to allocate the whole model as anonymous memory. ds4 keeps about 39.5 GiB
//! resident and caches the hot experts, reading the rest from the SSD.
//!
//! The pieces:
//!
//! - [`probe`]: read-only GGUF header probe that decides, from the header
//!   alone, whether a file is ds4 layout ([`Backend::Ds4`]) or upstream
//!   layout (stays on llama.cpp).
//! - [`plan`]: ds4's memory needs and the two settings ds4 is opened with
//!   (`--gpu-vram`, the expert cache); the node's budget is split by
//!   `praecise-host`'s `BudgetManager`.
//! - [`engine`]: [`Ds4Engine`], the single-session engine over a [`ModelBackend`]
//!   (cancellation, streaming, counts, busy refusal).
//! - [`stage`]: layer-range stages of Ergo ([`StageRunner`], the `f32` hidden
//!   state API; [`native::Ds4Stage`] over ds4, [`FakeStage`] for tests).
//! - `native` (feature `ds4`): the [`ModelBackend`] over the linked ds4 library.
//!
//! [`Backend::Ds4`]: crate::backend::Backend::Ds4
//! [`ModelBackend`]: crate::model_backend::ModelBackend

pub mod engine;
#[cfg(feature = "ds4")]
pub mod native;
#[cfg(feature = "ds4")]
mod native_stage;
pub mod plan;
pub mod probe;
pub mod stage;

pub use engine::{Ds4Engine, Ds4Output, Ds4Request, Finish};
pub use plan::{MemoryPlan, ds4_needs};
pub use probe::{Layout, Probe, probe_file, select_backend};
pub use stage::{ERGO_LAYERS, FakeStage, HIDDEN, StageInfo, StageRunner};

/// Errors from the ds4 engine.
#[derive(Debug, thiserror::Error)]
pub enum Ds4Error {
    /// The engine serves one request at a time and one is running.
    #[error("the ds4 engine is busy with another request")]
    Busy,
    /// The memory budget cannot hold ds4's resident set and a cache.
    #[error(
        "memory budget of {budget} bytes is below the {needed} bytes ds4 needs (resident set, headroom and a minimum expert cache)"
    )]
    BudgetTooSmall {
        /// The budget offered.
        budget: u64,
        /// The least that works.
        needed: u64,
    },
    /// The prompt does not fit the context.
    #[error("prompt of {tokens} tokens does not fit the context of {context}")]
    PromptTooLong {
        /// Prompt tokens.
        tokens: usize,
        /// Context size.
        context: usize,
    },
    /// A stage was asked for something that cannot work: a bad layer range, a
    /// partial hidden row, too many rows, a missing embedding or head.
    #[error("ds4 stage: {0}")]
    Stage(String),
    /// ds4 refused or failed an operation.
    #[error("ds4: {0}")]
    Engine(String),
    /// A GGUF header could not be read.
    #[error("gguf probe: {0}")]
    Probe(String),
    /// Filesystem error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Result type of the ds4 engine.
pub type Result<T> = std::result::Result<T, Ds4Error>;
