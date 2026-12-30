//! Wan2.2 video generation: text (and optionally a first frame) to video.
//!
//! The prompt is whitespace-normalised, tokenized (with the end token) and
//! encoded by the multilingual T5 encoder over its real tokens; the states are
//! zero-padded to [`TEXT_TOKENS`] and cross-attended without a mask, so the
//! padding rows take part through the transformer's text projection. The
//! video is generated in a 48-channel latent at 1/16 of the resolution and
//! 1/4 of the frame rate (plus the first frame), sampled with flow-shifted
//! `UniPC` under classifier-free guidance, and decoded frame by frame by the
//! causal autoencoder.
//!
//! A conditioning image becomes the first latent frame: it is encoded, its
//! tokens carry timestep 0, and it stays clean through sampling (zero
//! velocity keeps a `UniPC` sample fixed).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "tensor and kernel math: sizes, indices and counts move between usize, i64, u32 and f32 within bounds the tensor shapes fix; a checked conversion at each site would change no value"
)]

use std::time::Instant;

use serde_json::Value;

use crate::error::{Error, Result};
use crate::ggml::{Backend, Graph, Weights};
use crate::pipeline::{parse, CheckpointFiles, LoadOptions, Precision, RgbImage, Timings};
use crate::safetensors::SafeTensors;
use crate::schedule;
use crate::umt5::{self, Umt5Config};
use crate::unipc::{flow_sigmas_schedule, UniPc, UniPcConfig};
use crate::video::{to_rgb8, Cosmos3, Video, VideoRequest};
use crate::wan::{self, WanVaeConfig};
use crate::wan_dit::{self, WanDitConfig};
use crate::world::{ChunkRequest, WorldModel};

/// Text states the transformer attends to: the prompt's, then zeros.
pub const TEXT_TOKENS: usize = 512;

/// A loaded Wan2.2 single-transformer checkpoint (the 5B text/image-to-video
/// layout).
pub struct Wan22 {
    backend: Backend,
    cfg: WanDitConfig,
    tf: Weights,
    pe: Weights,
    te_cfg: Umt5Config,
    te: Weights,
    vae_cfg: WanVaeConfig,
    vae: Weights,
    sched: UniPcConfig,
    tokenizer: tokenizers::Tokenizer,
    exact: bool,
}

impl std::fmt::Debug for Wan22 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Wan22").field("backend", &self.backend.name()).field("layers", &self.cfg.num_layers).finish_non_exhaustive()
    }
}

/// Collapse whitespace runs to one space and trim, as the reference prompt
/// cleaning does for plain text.
#[must_use]
pub fn clean_prompt(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Wan22 {
    /// Load a checkpoint in the diffusers layout. Two-expert checkpoints
    /// (a second transformer switched at a boundary timestep) are refused.
    ///
    /// # Errors
    /// Configuration, weight or backend failures, each named.
    pub fn load(files: &CheckpointFiles, opts: LoadOptions) -> Result<Self> {
        let (cfg, te_cfg, vae_cfg, sched) = layout(files)?;
        let backend = opts.backend()?;
        tracing::info!(backend = backend.name(), gpu = backend.is_gpu(), "video backend selected");
        let exact = opts.precision == Precision::F32;
        let wt = opts.precision.wtype();
        let tf_files = SafeTensors::open(&files.weights("transformer")?)?;
        let tf = Weights::load(&backend, &tf_files, &cfg.weight_specs(wt))?;
        let pe = Weights::from_host(&backend, &cfg.patch_weights(&tf_files)?)?;
        drop(tf_files);
        let te_files = SafeTensors::open(&files.weights("text_encoder")?)?;
        let te = Weights::load(&backend, &te_files, &te_cfg.weight_specs(wt))?;
        drop(te_files);
        let vae_files = SafeTensors::open(&files.weights("vae")?)?;
        let vae = Weights::from_host(&backend, &vae_cfg.host_tensors(&vae_files, exact)?)?;
        drop(vae_files);
        let tok_path = files.root.join("tokenizer/tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| Error::Tokenizer(format!("{}: {e}", tok_path.display())))?;
        Ok(Self { backend, cfg, tf, pe, te_cfg, te, vae_cfg, vae, sched, tokenizer, exact })
    }

    /// Device bytes held by the weights.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.tf.bytes() + self.pe.bytes() + self.te.bytes() + self.vae.bytes()
    }

    /// The backend device name.
    #[must_use]
    pub fn device(&self) -> &str {
        self.backend.name()
    }

    /// Token ids of a cleaned prompt with the end token, at most
    /// [`TEXT_TOKENS`].
    pub(crate) fn tokens(&self, prompt: &str) -> Result<Vec<i32>> {
        tokens(&self.tokenizer, prompt)
    }

    /// Text states of `ids` (see [`text_states`]).
    fn context(&self, ids: &[i32]) -> Result<Vec<f32>> {
        text_states(&self.backend, &self.te_cfg, &self.te, ids)
    }

    /// Generate one video.
    ///
    /// # Errors
    /// [`Error::Request`] for a size, length or step count the model cannot
    /// serve; backend failures otherwise.
    pub fn generate(&mut self, req: &VideoRequest) -> Result<Video> {
        Cosmos3::check(req)?;
        let (lt, lh, lw) = grid(req);
        let noise = schedule::gaussian(req.seed, self.cfg.in_channels as usize * lt * lh * lw);
        self.generate_from(req, noise)
    }

    /// [`Self::generate`] from given starting noise `[z][T][H][W]`.
    pub(crate) fn generate_from(&mut self, req: &VideoRequest, noise: Vec<f32>) -> Result<Video> {
        let t0 = Instant::now();
        let (latents, evaluations, encode_ms, denoise_ms) = self.sample(req, noise, t0)?;
        let t2 = Instant::now();
        let px = wan::decode(&self.backend, &self.vae_cfg, &self.vae, &latents, grid(req))?;
        let decode_ms = t2.elapsed().as_millis() as u64;
        let (rgb, frames) = to_rgb8(&px, req.width as usize, req.height as usize);
        Ok(Video {
            width: req.width,
            height: req.height,
            frames: frames as u32,
            fps: req.fps,
            rgb,
            seed: req.seed,
            evaluations,
            timings: Timings { encode_ms, denoise_ms, decode_ms },
        })
    }

    /// Final normalised latents `[z][T][H][W]` from `latents` (starting
    /// noise), the transformer evaluations run, and encode/denoise times.
    pub(crate) fn sample(&self, req: &VideoRequest, latents: Vec<f32>, t0: Instant) -> Result<(Vec<f32>, u32, u64, u64)> {
        self.sample_traced(req, latents, t0, None)
    }

    /// [`Self::sample`], also keeping the guided velocity and the latents
    /// after every step in `trace`.
    pub(crate) fn sample_traced(&self, req: &VideoRequest, mut latents: Vec<f32>, t0: Instant, trace: Option<&mut Vec<Vec<f32>>>) -> Result<(Vec<f32>, u32, u64, u64)> {
        Cosmos3::check(req)?;
        let shape = grid(req);
        let (lt, lh, lw) = shape;
        if latents.len() != self.cfg.in_channels as usize * lt * lh * lw {
            return Err(Error::Request("starting noise does not match the latent grid".into()));
        }
        let negative = req.negative_prompt.clone().unwrap_or_default();
        let contexts = self.contexts(&req.prompt, &negative, req.guidance_scale > 1.0)?;
        let held = match &req.image {
            Some(img) => {
                let first = wan::encode_frames(&self.backend, &self.vae_cfg, &self.vae, std::slice::from_ref(img))?;
                place_frame(&mut latents, &first, 0, lt, lh * lw);
                1
            }
            None => 0,
        };
        let encode_ms = t0.elapsed().as_millis() as u64;
        let t1 = Instant::now();
        let positions: Vec<usize> = (0..lt).collect();
        let evaluations = self.denoise(&contexts, &mut latents, shape, &positions, held, req.steps, req.guidance_scale, trace)?;
        Ok((latents, evaluations, encode_ms, t1.elapsed().as_millis() as u64))
    }

    /// The prompt's text states, then the negative prompt's under guidance.
    fn contexts(&self, prompt: &str, negative: &str, guided: bool) -> Result<Vec<Vec<f32>>> {
        let mut contexts = vec![self.context(&self.tokens(prompt)?)?];
        if guided {
            contexts.push(self.context(&self.tokens(negative)?)?);
        }
        Ok(contexts)
    }

    /// Denoise `latents` `[z][T][H][W]` in place. The first `held` latent
    /// frames are clean conditioning: their tokens carry timestep 0 and
    /// their velocity is zeroed, so they do not move. `positions` gives each
    /// latent frame's time position for the rotary embedding. Guidance runs
    /// when two contexts are given. Returns the transformer evaluations.
    #[allow(clippy::too_many_arguments)]
    fn denoise(&self, contexts: &[Vec<f32>], latents: &mut Vec<f32>, (lt, lh, lw): (usize, usize, usize), positions: &[usize], held: usize, steps: u32, guidance: f32, trace: Option<&mut Vec<Vec<f32>>>) -> Result<u32> {
        denoise_parts(&self.backend, &self.cfg, &self.tf, &self.pe, &self.sched, self.exact, contexts,
            latents, (lt, lh, lw), positions, held, steps, guidance, trace)
    }
}

/// Wan2.2 continues a video from the most recent frames it is given: the
/// memory is placed first as clean frames, re-based to time 0 (it trains on
/// contiguous clips), and the chunk is generated after it. It takes no
/// actions.
impl WorldModel for Wan22 {
    type Context = Vec<Vec<f32>>;
    type Stream = wan::Decoder;

    fn latent_channels(&self) -> usize {
        self.cfg.in_channels as usize
    }

    fn action_dims(&self) -> usize {
        0
    }

    fn spatial_stride(&self) -> usize {
        16
    }

    fn context(&self, prompt: &str, negative: &str, guided: bool) -> Result<Self::Context> {
        self.contexts(prompt, negative, guided)
    }

    fn encode_image(&self, image: &RgbImage) -> Result<Vec<f32>> {
        wan::encode_frames(&self.backend, &self.vae_cfg, &self.vae, std::slice::from_ref(image))
    }

    fn rollout(&self, ctx: &Self::Context, req: &ChunkRequest<'_>) -> Result<(Vec<f32>, u32)> {
        if !req.actions.is_empty() {
            return Err(Error::Request("this model takes no actions".into()));
        }
        let (lh, lw) = req.grid;
        let plane = lh * lw;
        let z = self.latent_channels();
        let held = req.memory.len();
        let lt = held + req.new_frames;
        let mut latents = schedule::gaussian(req.seed, z * lt * plane);
        for (i, f) in req.memory.iter().enumerate() {
            place_frame(&mut latents, &f.data, i, lt, plane);
        }
        let positions: Vec<usize> = (0..lt).collect();
        let evaluations = self.denoise(ctx, &mut latents, (lt, lh, lw), &positions, held, req.steps, req.guidance_scale, None)?;
        let out = (0..z).flat_map(|c| latents[(c * lt + held) * plane..(c + 1) * lt * plane].iter().copied()).collect();
        Ok((out, evaluations))
    }

    fn open_stream(&self, (lh, lw): (usize, usize)) -> Result<Self::Stream> {
        wan::Decoder::new(&self.backend, &self.vae_cfg, lh, lw)
    }

    fn decode_next(&self, stream: &mut Self::Stream, latent: &[f32]) -> Result<Vec<f32>> {
        stream.push(&self.backend, &self.vae_cfg, &self.vae, latent)
    }
}

/// Token ids of a cleaned prompt with the end token, at most
/// [`TEXT_TOKENS`].
pub(crate) fn tokens(tokenizer: &tokenizers::Tokenizer, prompt: &str) -> Result<Vec<i32>> {
    let enc = tokenizer.encode(clean_prompt(prompt), true).map_err(|e| Error::Tokenizer(e.to_string()))?;
    let mut ids: Vec<i32> = enc.get_ids().iter().map(|&i| i as i32).collect();
    ids.truncate(TEXT_TOKENS);
    Ok(ids)
}

/// Text states `[text_dim][TEXT_TOKENS]` (token-major): the prompt's,
/// then zeros.
pub(crate) fn text_states(backend: &Backend, te_cfg: &Umt5Config, te: &Weights, ids: &[i32]) -> Result<Vec<f32>> {
    let n = ids.len();
    let mut g = Graph::new(backend)?;
    let io = umt5::build(&mut g, te_cfg, te, n as i64);
    g.finish(&[io.out])?;
    g.set_i32(io.ids, ids);
    g.set_i32(io.buckets, &te_cfg.buckets(n));
    g.compute()?;
    let mut states = g.read_f32(io.out);
    states.resize(te_cfg.d_model as usize * TEXT_TOKENS, 0.0);
    Ok(states)
}

/// Latent grid `(frames, rows, cols)` of a request.
fn grid(req: &VideoRequest) -> (usize, usize, usize) {
    (1 + (req.num_frames as usize - 1) / 4, req.height as usize / 16, req.width as usize / 16)
}

/// Write one latent frame `[z][plane]` over frame `t` of `[z][T][plane]`.
pub(crate) fn place_frame(latents: &mut [f32], frame: &[f32], t: usize, lt: usize, plane: usize) {
    for (c, src) in frame.chunks_exact(plane).enumerate() {
        let at = (c * lt + t) * plane;
        latents[at..at + plane].copy_from_slice(src);
    }
}

/// Zero the first `held` frames of `[z][T][plane]`.
pub(crate) fn zero_frames(v: &mut [f32], held: usize, lt: usize, plane: usize) {
    let z = v.len() / (lt * plane);
    for c in 0..z {
        v[c * lt * plane..(c * lt + held) * plane].fill(0.0);
    }
}

#[cfg(test)]
mod parity;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_are_whitespace_normalised() {
        assert_eq!(clean_prompt("  a  red\tboat \n"), "a red boat");
    }

    #[test]
    fn the_first_frame_is_placed_and_held() {
        let (lt, plane, z) = (3, 4, 2);
        let mut lat = vec![1.0; z * lt * plane];
        place_frame(&mut lat, &[5.0; 8], 0, lt, plane);
        place_frame(&mut lat, &[6.0; 8], 1, lt, plane);
        assert_eq!(&lat[0..4], &[5.0; 4]);
        assert_eq!(&lat[4..8], &[6.0; 4]);
        assert_eq!(&lat[12..16], &[5.0; 4]);
        assert_eq!(lat[8], 1.0);
        zero_frames(&mut lat, 2, lt, plane);
        assert_eq!(&lat[12..20], &[0.0; 8]);
        assert_eq!(lat[20], 1.0);
        assert_eq!(lat[8], 1.0);
    }
}

fn layout(
    files: &CheckpointFiles,
) -> Result<(WanDitConfig, Umt5Config, WanVaeConfig, UniPcConfig)> {
    let index = files.json("model_index.json")?;
    let class = index
        .get("_class_name")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if class != "WanPipeline" {
        return Err(Error::Config(format!(
            "pipeline class {class:?} is not WanPipeline"
        )));
    }
    let two_expert = index
        .get("transformer_2")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().any(|v| !v.is_null()))
        || index.get("boundary_ratio").is_some_and(|v| !v.is_null());
    if two_expert {
        return Err(Error::Config(
            "two-expert checkpoints are not supported".into(),
        ));
    }
    if index.get("expand_timesteps").and_then(Value::as_bool) != Some(true) {
        return Err(Error::Config(
            "only per-token timestep checkpoints (expand_timesteps) are supported".into(),
        ));
    }
    let cfg: WanDitConfig = parse(files.json("transformer/config.json")?, "transformer config")?;
    cfg.validate()?;
    let te_cfg: Umt5Config = parse(
        files.json("text_encoder/config.json")?,
        "text encoder config",
    )?;
    te_cfg.validate()?;
    let vae_cfg: WanVaeConfig = parse(files.json("vae/config.json")?, "vae config")?;
    vae_cfg.validate()?;
    if vae_cfg.z_dim != cfg.in_channels
        || cfg.in_channels != cfg.out_channels
        || te_cfg.d_model != cfg.text_dim
    {
        return Err(Error::Config(
            "transformer, text encoder and autoencoder widths disagree".into(),
        ));
    }
    let sched: UniPcConfig = parse(
        files.json("scheduler/scheduler_config.json")?,
        "scheduler config",
    )?;
    sched.validate()?;
    if !sched.use_flow_sigmas
        || sched.use_karras_sigmas
        || sched.use_dynamic_shifting
        || sched.shift_terminal.is_some()
        || sched.final_sigmas_type != "zero"
    {
        return Err(Error::Config(
            "only shifted flow sigmas ending at zero are supported".into(),
        ));
    }

    Ok((cfg, te_cfg, vae_cfg, sched))
}

// One sampler for both whole and partitioned generation.
#[allow(clippy::too_many_arguments)]
fn denoise_parts(
    backend: &Backend,
    cfg: &WanDitConfig,
    tf: &Weights,
    pe: &Weights,
    sched: &UniPcConfig,
    exact: bool,
    contexts: &[Vec<f32>],
    latents: &mut Vec<f32>,
    (lt, lh, lw): (usize, usize, usize),
    positions: &[usize],
    held: usize,
    steps: u32,
    guidance: f32,
    mut trace: Option<&mut Vec<Vec<f32>>>,
) -> Result<u32> {
    let (rows, cols) = (lh / 2, lw / 2);
    let n = lt * rows * cols;
    let time_tokens = if held > 0 { n } else { 1 };
    let (cos, sin) = cfg.rotary_tables_at(positions, rows, cols);
    // Both contexts are padded to TEXT_TOKENS. They differ only in
    // values, so sequential guidance passes can share one allocation.
    let mut g = Graph::new(backend)?;
    let io = wan_dit::build(
        &mut g,
        cfg,
        tf,
        pe,
        lt as i64,
        n as i64,
        TEXT_TOKENS as i64,
        time_tokens as i64,
        exact,
    );
    g.finish(&[io.out])?;
    let (sigmas, timesteps) =
        flow_sigmas_schedule(steps as usize, sched.flow_shift, sched.num_train_timesteps);
    let mut sampler = UniPc::new(sigmas);
    let mut evaluations = 0u32;
    let clean = held * rows * cols;
    for &t in &timesteps {
        let t = t as f32;
        let time = wan_dit::patch_times(time_tokens, clean, t);
        let patches = wan_dit::patchify(cfg, latents, lt, lh, lw);
        let mut preds = Vec::with_capacity(contexts.len());
        for ctx in contexts {
            g.set_f32(io.patches, &patches);
            g.set_f32(io.time, &time);
            g.set_f32(io.context, ctx);
            g.set_f32(io.cos, &cos);
            g.set_f32(io.sin, &sin);
            g.compute()?;
            evaluations += 1;
            preds.push(wan_dit::unpatchify(cfg, &g.read_f32(io.out), lt, lh, lw));
        }
        let mut v = crate::video::combine_predictions(preds, guidance);
        zero_frames(&mut v, held, lt, lh * lw);
        *latents = sampler.step(&v, latents)?;
        if let Some(trace) = trace.as_deref_mut() {
            trace.push(v);
            trace.push(latents.clone());
        }
    }
    Ok(evaluations)
}

/// Independently resident parts of the text-to-video path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WanRole {
    /// UMT5 prompt states.
    Text,
    /// Entire transformer and scheduler loop.
    Denoiser,
    /// Causal VAE and frame conversion.
    Decoder,
}

/// A single Wan stage. Only its own weight files are opened.
pub struct WanPartition {
    role: WanRole,
    backend: Backend,
    cfg: WanDitConfig,
    te_cfg: Umt5Config,
    vae_cfg: WanVaeConfig,
    sched: UniPcConfig,
    weights: Weights,
    patch: Option<Weights>,
    tokenizer: Option<tokenizers::Tokenizer>,
    exact: bool,
}

impl std::fmt::Debug for WanPartition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WanPartition")
            .field("role", &self.role)
            .finish_non_exhaustive()
    }
}

impl WanPartition {
    /// Load one part. All config files must describe the same checkpoint.
    ///
    /// # Errors
    /// Invalid metadata, missing weights or backend failure.
    pub fn load(files: &CheckpointFiles, opts: LoadOptions, role: WanRole) -> Result<Self> {
        let (cfg, te_cfg, vae_cfg, sched) = layout(files)?;
        let backend = opts.backend()?;
        let wt = opts.precision.wtype();
        let exact = opts.precision == Precision::F32;
        let mut tokenizer = None;
        let mut patch = None;
        let weights = match role {
            WanRole::Text => {
                let st = SafeTensors::open(&files.weights("text_encoder")?)?;
                tokenizer = Some(
                    tokenizers::Tokenizer::from_file(files.root.join("tokenizer/tokenizer.json"))
                        .map_err(|e| Error::Tokenizer(e.to_string()))?,
                );
                Weights::load(&backend, &st, &te_cfg.weight_specs(wt))?
            }
            WanRole::Denoiser => {
                let st = SafeTensors::open(&files.weights("transformer")?)?;
                patch = Some(Weights::from_host(&backend, &cfg.patch_weights(&st)?)?);
                Weights::load(&backend, &st, &cfg.weight_specs(wt))?
            }
            WanRole::Decoder => {
                let st = SafeTensors::open(&files.weights("vae")?)?;
                Weights::from_host(&backend, &vae_cfg.host_tensors(&st, exact)?)?
            }
        };
        Ok(Self {
            role,
            backend,
            cfg,
            te_cfg,
            vae_cfg,
            sched,
            weights,
            patch,
            tokenizer,
            exact,
        })
    }

    /// The selected backend.
    #[must_use]
    pub fn device(&self) -> &str {
        self.backend.name()
    }

    /// Weights resident on this worker.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.weights.bytes() + self.patch.as_ref().map_or(0, Weights::bytes)
    }

    /// Encode, denoise or decode according to the loaded partition. Boundaries
    /// carry dense little-endian f32 values, and the final output is MP4.
    ///
    /// # Errors
    /// Shape, input, device or codec errors.
    pub fn run(&self, req: &VideoRequest, bytes: &[u8]) -> Result<Vec<u8>> {
        Cosmos3::check(req)?;
        if req.image.is_some() || !req.guidance_scale.is_finite() {
            return Err(Error::Request(
                "partitioned Wan expects text conditioning and finite guidance".into(),
            ));
        }
        let shape = grid(req);
        let (lt, lh, lw) = shape;
        let size = [lt, lh, lw, self.cfg.in_channels as usize]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&n| n <= 128 * 1024 * 1024)
            .ok_or_else(|| Error::Request("latent grid exceeds transfer limit".into()))?;
        let guided = req.guidance_scale > 1.;
        match self.role {
            WanRole::Text => {
                if !bytes.is_empty() {
                    return Err(Error::Request("unexpected input to Wan text stage".into()));
                }
                let tokenizer = self
                    .tokenizer
                    .as_ref()
                    .ok_or_else(|| Error::Config("missing tokenizer".into()))?;
                let mut out = Vec::new();
                for text in [
                    req.prompt.as_str(),
                    req.negative_prompt.as_deref().unwrap_or_default(),
                ]
                .into_iter()
                .take(1 + usize::from(guided))
                {
                    let ids = tokens(tokenizer, text)?;
                    if ids.is_empty() {
                        return Err(Error::Request("empty token sequence".into()));
                    }
                    let states = text_states(&self.backend, &self.te_cfg, &self.weights, &ids)?;
                    out.extend(states.into_iter().flat_map(f32::to_le_bytes));
                }
                Ok(out)
            }
            WanRole::Denoiser => {
                let width = TEXT_TOKENS * self.cfg.text_dim as usize;
                let data = boundary(bytes, width * (1 + usize::from(guided)))?;
                let contexts = data
                    .chunks_exact(width)
                    .map(<[f32]>::to_vec)
                    .collect::<Vec<_>>();
                let mut latents = schedule::gaussian(req.seed, size);
                let patch = self
                    .patch
                    .as_ref()
                    .ok_or_else(|| Error::Config("missing patch projection".into()))?;
                denoise_parts(
                    &self.backend,
                    &self.cfg,
                    &self.weights,
                    patch,
                    &self.sched,
                    self.exact,
                    &contexts,
                    &mut latents,
                    shape,
                    &(0..lt).collect::<Vec<_>>(),
                    0,
                    req.steps,
                    req.guidance_scale,
                    None,
                )?;
                Ok(latents.into_iter().flat_map(f32::to_le_bytes).collect())
            }
            WanRole::Decoder => {
                let latents = boundary(bytes, size)?;
                let px = wan::decode(&self.backend, &self.vae_cfg, &self.weights, &latents, shape)?;
                let (rgb, frames) = to_rgb8(&px, req.width as usize, req.height as usize);
                Video {
                    width: req.width,
                    height: req.height,
                    frames: frames as u32,
                    fps: req.fps,
                    rgb,
                    seed: req.seed,
                    evaluations: req.steps.saturating_mul(1 + u32::from(guided)),
                    timings: Timings {
                        encode_ms: 0,
                        denoise_ms: 0,
                        decode_ms: 0,
                    },
                }
                .mp4(None)
            }
        }
    }
}

fn boundary(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if n.checked_mul(4) != Some(bytes.len()) {
        return Err(Error::Request("Wan boundary shape mismatch".into()));
    }
    bytes
        .chunks_exact(4)
        .map(|b| {
            let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if v.is_finite() {
                Ok(v)
            } else {
                Err(Error::Request("nonfinite Wan boundary".into()))
            }
        })
        .collect()
}

#[test]
fn wan_boundary_checks_size_and_values() {
    assert_eq!(boundary(&3.25f32.to_le_bytes(), 1).unwrap(), [3.25]);
    assert!(boundary(&[0; 5], 1).is_err());
    assert!(boundary(&f32::NAN.to_le_bytes(), 1).is_err());
}
