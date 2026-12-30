//! Resident workers. Network access requires an operator allowlist and per-job consent.
//! The caller owns the worker configurations. Jobs never supply commands or paths.

mod client;
mod receipt;
pub use client::{Aborted, Economics, Policy, QueuePreference, Quote, Telemetry};
pub use receipt::{Receipt, generate_key};
#[cfg(feature = "native")]
mod native;
mod wire;
use anyhow::{Result, ensure};
pub use client::{Cluster, Node, Plan, Run, Timing};
pub use praecise_remote::Allow;
use serde::{Deserialize, Serialize};
pub use wire::{Hello, Output, Phase, serve};

/// A model family or one independently resident Wan component.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Engine {
    Gguf,
    Trellis,
    Zimage,
    Flux2,
    Flux3,
    QwenImage,
    QwenEdit,
    Wan,
    Cosmos3,
    Ltx,
    WanText,
    WanDit,
    WanVae,
    Experts,
}

/// Backend required by the operator. A mismatch fails before dispatch.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Device {
    Cpu,
    Metal,
    Cuda,
    Router,
}

/// One request. No destination is remote unless the caller explicitly opts in.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Logical name from the operator plan.
    pub model: String,
    /// Optional ordered node names. Empty selects one eligible node automatically.
    #[serde(default)]
    pub route: Vec<String>,
    /// Permit the configured remote workers to receive this job.
    #[serde(default)]
    pub remote: bool,
    /// Optional per-job ceiling for aggregate binary responses, including intermediates.
    #[serde(default)]
    pub max_transfer_bytes: Option<usize>,
    /// Placement, quotation and recovery constraints.
    #[serde(default)]
    pub policy: Policy,
    /// Task to execute.
    pub task: Task,
}

/// Text completion uses plain continuation tokens by default. Media seeds are explicit.
#[allow(missing_docs)]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Task {
    Text {
        prompt: String,
        tokens: u32,
        #[serde(default)]
        chat: bool,
    },
    Embed {
        instruction: String,
        inputs: Vec<String>,
    },
    Decide {
        request: serde_json::Value,
    },
    Image {
        prompt: String,
        width: u32,
        height: u32,
        steps: u32,
        seed: u64,
        guidance: f32,
    },
    Video {
        prompt: String,
        width: u32,
        height: u32,
        steps: u32,
        seed: u64,
        guidance: f32,
        frames: u32,
        fps: f32,
    },
    Mesh {
        width: u32,
        height: u32,
        seed: u64,
    },
    Experts {
        layer: u32,
        hidden: Vec<f32>,
    },
}
impl Task {
    pub(crate) fn validate(&self) -> Result<()> {
        match self {
            Self::Mesh { width, height, .. } => ensure!(
                (1..=4096).contains(width) && (1..=4096).contains(height),
                "invalid RGBA input size"
            ),
            Self::Text { prompt, tokens, .. } => ensure!(
                !prompt.is_empty() && (1..=32768).contains(tokens),
                "invalid generation length or empty prompt"
            ),
            Self::Embed { inputs, .. } => ensure!(
                !inputs.is_empty() && inputs.len() <= 256,
                "invalid embedding count"
            ),
            Self::Decide { request } => {
                ensure!(request.is_object(), "decision request must be an object")
            }
            Self::Experts { hidden, .. } => ensure!(
                !hidden.is_empty() && hidden.iter().all(|v| v.is_finite()),
                "invalid expert inputs"
            ),
            Self::Image {
                width,
                height,
                steps,
                guidance,
                prompt,
                ..
            }
            | Self::Video {
                width,
                height,
                steps,
                guidance,
                prompt,
                ..
            } => {
                ensure!(
                    !prompt.is_empty()
                        && (1..=200).contains(steps)
                        && (0.0..=50.0).contains(guidance),
                    "invalid sampler settings"
                );
                ensure!(
                    (16..=4096).contains(width) && (16..=4096).contains(height),
                    "invalid resolution"
                );
                if let Self::Video { frames, fps, .. } = self {
                    ensure!(
                        (1..=513).contains(frames)
                            && (1.0..=120.).contains(fps)
                            && u64::from(*width) * u64::from(*height) * u64::from(*frames)
                                <= 120_000_000,
                        "invalid clip"
                    );
                }
            }
        }
        Ok(())
    }
    fn supports(&self, engine: Engine, phase: Phase) -> bool {
        use Engine::{
            Cosmos3, Flux2, Flux3, Gguf, Ltx, QwenEdit, QwenImage, Wan, WanDit, WanText, WanVae,
        };
        use Phase::{Decode, Denoise, Encode, Prefill, Render, Whole};
        matches!(
            (self, engine, phase),
            (Self::Text { .. }, Gguf, Whole | Prefill | Decode)
                | (Self::Embed { .. } | Self::Decide { .. }, Gguf, Whole)
                | (Self::Mesh { .. }, Engine::Trellis, Whole)
                | (
                    Self::Image { .. },
                    Engine::Zimage | Flux2 | Flux3 | QwenImage | QwenEdit,
                    Whole
                )
                | (Self::Video { .. }, Wan | Cosmos3 | Ltx, Whole)
                | (Self::Video { .. }, WanText, Encode)
                | (Self::Video { .. }, WanDit, Denoise)
                | (Self::Video { .. }, WanVae, Render)
                | (Self::Experts { .. }, Engine::Experts, Whole)
        )
    }
    // Normalise only within each task. Keep decode and prompt costs separate.
    fn cost(&self) -> (usize, f64) {
        match self {
            Self::Text { prompt, tokens, .. } => {
                (0, f64::from(*tokens) + prompt.len() as f64 / 64.)
            }
            Self::Embed { inputs, .. } => {
                (1, inputs.iter().map(|s| 1. + s.len() as f64 / 128.).sum())
            }
            Self::Decide { .. } => (2, 1.),
            Self::Image {
                width,
                height,
                steps,
                ..
            } => (
                3,
                f64::from(*steps) * f64::from(*width) * f64::from(*height) / 262_144.,
            ),
            Self::Video {
                width,
                height,
                steps,
                frames,
                ..
            } => (
                4,
                f64::from(*steps) * f64::from(*width) * f64::from(*height) * f64::from(*frames)
                    / 262_144.,
            ),
            Self::Mesh { .. } => (6, 1.),
            Self::Experts { hidden, .. } => (5, hidden.len() as f64 / 1024.),
        }
    }
}

/// Serve a worker with a trusted, worker-local profile. The controller cannot
/// change its weights or backend.
///
/// # Errors
/// Returns an error before announcing readiness on load or placement failure.
#[cfg(feature = "native")]
pub fn worker(path: &std::path::Path) -> Result<()> {
    native::worker(path)
}

/// Construct the manifest for a complete, materialized media checkpoint.
/// Write the output outside the checkpoint directory before hashing the manifest.
///
/// # Errors
/// Invalid or unreadable files.
#[cfg(feature = "native")]
pub fn media_manifest(path: &std::path::Path) -> Result<String> {
    native::manifest::build(path)
}
