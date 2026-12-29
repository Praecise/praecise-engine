//! FLUX.2 [klein] text-to-image: prompt encoding, the denoising loop and the
//! decode, run on one backend with every weight resident once.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "tensor and kernel math: sizes, indices and counts move between usize, i64, u32 and f32 within bounds the tensor shapes fix; a checked conversion at each site would change no value"
)]

use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::flux2::{self, Flux2Config};
use crate::ggml::{Backend, Device, Graph, WType, Weights};
use crate::qwen3::{self, Qwen3Config};
use crate::safetensors::SafeTensors;
use crate::schedule;
use crate::vae::{self, VaeConfig};

/// Maximum prompt length in tokens, template included.
pub const MAX_PROMPT_TOKENS: usize = 512;
/// Hidden-state layers (1-based) whose outputs form the prompt conditioning.
pub const PROMPT_LAYERS: [usize; 3] = [9, 18, 27];
/// Time-axis position step between reference images: the `k`-th reference
/// (1-based) sits at `t = 10 k`, the generated image at `t = 0`.
const REFERENCE_T_STEP: f32 = 10.0;
/// Padding token of the prompt encoder's vocabulary.
const PAD_TOKEN: u32 = 151_643;

/// Numeric format of the transformer and text-encoder linear weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// The checkpoints' own bfloat16.
    #[default]
    Bf16,
    /// 8-bit blocks, quantised deterministically at load.
    Q8_0,
    /// float32 weights and float32 matrix products: the exact reference the
    /// faster formats are measured against.
    F32,
}

impl Precision {
    pub(crate) fn wtype(self) -> WType {
        match self {
            Self::Bf16 => WType::Bf16,
            Self::Q8_0 => WType::Q8_0,
            Self::F32 => WType::F32,
        }
    }
}

/// Load-time options.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LoadOptions {
    /// Weight format for the transformer and the text encoder.
    pub precision: Precision,
    /// CPU threads, used only when the backend is the CPU.
    pub cpu_threads: usize,
    /// Device to run on; `None` reads `PRAECISE_DEVICE` (unset = automatic).
    #[serde(default)]
    pub device: Option<Device>,
}

impl LoadOptions {
    /// The backend these options select.
    ///
    /// # Errors
    /// As [`Backend::select_device`], or [`Error::Config`] for an unknown
    /// `PRAECISE_DEVICE` value.
    pub fn backend(&self) -> crate::error::Result<Backend> {
        let device = match self.device {
            Some(d) => d,
            None => Device::from_env()?,
        };
        Backend::select_device(device, self.cpu_threads)
    }
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { precision: Precision::Bf16, cpu_threads: std::thread::available_parallelism().map_or(4, usize::from), device: None }
    }
}

/// An 8-bit RGB image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RgbImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major RGB, three bytes per pixel.
    pub rgb: Vec<u8>,
}

impl RgbImage {
    /// Resampled to `width x height` with a Lanczos-3 filter, computed as
    /// PIL's 8-bit resampler does it (fixed-point weights with 22 fraction
    /// bits, horizontal pass first, rounding and clipping after each pass),
    /// so the result matches `Image.resize(.., LANCZOS)` byte for byte. The
    /// same size returns a copy.
    ///
    /// # Panics
    /// A zero-sized target, or a pixel buffer that disagrees with its size.
    #[must_use]
    pub fn lanczos(&self, width: u32, height: u32) -> Self {
        assert!(width > 0 && height > 0 && self.rgb.len() == 3 * self.width as usize * self.height as usize);
        let (sw, sh, dw, dh) = (self.width as usize, self.height as usize, width as usize, height as usize);
        let mut img = self.rgb.clone();
        let mut w = sw;
        if dw != sw {
            let taps = lanczos_taps(sw, dw);
            let mut out = vec![0u8; 3 * dw * sh];
            for y in 0..sh {
                for (x, (x0, k)) in taps.iter().enumerate() {
                    for c in 0..3 {
                        let acc = k.iter().enumerate().fold(1i64 << (LANCZOS_BITS - 1), |a, (i, &kk)| a + i64::from(img[(y * sw + x0 + i) * 3 + c]) * i64::from(kk));
                        out[(y * dw + x) * 3 + c] = clip8(acc);
                    }
                }
            }
            img = out;
            w = dw;
        }
        if dh != sh {
            let taps = lanczos_taps(sh, dh);
            let mut out = vec![0u8; 3 * w * dh];
            for (y, (y0, k)) in taps.iter().enumerate() {
                for x in 0..w {
                    for c in 0..3 {
                        let acc = k.iter().enumerate().fold(1i64 << (LANCZOS_BITS - 1), |a, (i, &kk)| a + i64::from(img[((y0 + i) * w + x) * 3 + c]) * i64::from(kk));
                        out[(y * w + x) * 3 + c] = clip8(acc);
                    }
                }
            }
            img = out;
        }
        Self { width, height, rgb: img }
    }
}

const LANCZOS_BITS: u32 = 22;

fn clip8(acc: i64) -> u8 {
    (acc >> LANCZOS_BITS).clamp(0, 255) as u8
}

/// Per output index: the first source index and the fixed-point weights.
fn lanczos_taps(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    };
    let filter = |x: f64| if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
    let scale = input as f64 / output as f64;
    let fscale = scale.max(1.0);
    let support = 3.0 * fscale;
    (0..output)
        .map(|o| {
            let centre = (o as f64 + 0.5) * scale;
            // C casts truncate toward zero.
            let lo = ((centre - support + 0.5) as i64).max(0) as usize;
            let hi = ((centre + support + 0.5) as i64).min(input as i64) as usize;
            let k: Vec<f64> = (lo..hi).map(|i| filter((i as f64 - centre + 0.5) / fscale)).collect();
            let sum: f64 = k.iter().sum();
            let k = k
                .iter()
                .map(|&v| {
                    let v = if sum == 0.0 { v } else { v / sum } * f64::from(1u32 << LANCZOS_BITS);
                    if v < 0.0 { (v - 0.5) as i32 } else { (v + 0.5) as i32 }
                })
                .collect();
            (lo, k)
        })
        .collect()
}

/// Largest reference image, in pixels; larger ones must be resized first.
pub const MAX_REFERENCE_PIXELS: u32 = 1024 * 1024;

/// A generation request: a prompt, and optionally reference images the
/// output is conditioned on (editing and multi-reference generation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Request {
    /// Prompt.
    pub prompt: String,
    /// Reference images, each at most [`MAX_REFERENCE_PIXELS`] with sides a
    /// multiple of 16.
    pub references: Vec<RgbImage>,
    /// Output width in pixels, a multiple of 16.
    pub width: u32,
    /// Output height in pixels, a multiple of 16.
    pub height: u32,
    /// Denoising steps.
    pub steps: u32,
    /// Classifier-free guidance scale; ignored by step-distilled checkpoints.
    pub guidance_scale: f32,
    /// Seed for the starting noise.
    pub seed: u64,
}

/// Wall-clock time spent in each stage.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Timings {
    /// Prompt encoding.
    pub encode_ms: u64,
    /// The denoising loop.
    pub denoise_ms: u64,
    /// Latent decode.
    pub decode_ms: u64,
}

/// A generated image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Image {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major 8-bit RGB.
    pub rgb: Vec<u8>,
    /// Seed used.
    pub seed: u64,
    /// Transformer evaluations run (steps, doubled under guidance).
    pub evaluations: u32,
    /// Per-stage timings.
    pub timings: Timings,
}

/// Paths of one checkpoint in the diffusers directory layout.
#[derive(Debug, Clone)]
pub struct CheckpointFiles {
    pub(crate) root: PathBuf,
}

impl CheckpointFiles {
    /// A checkpoint rooted at `root` (holding `model_index.json`).
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub(crate) fn json(&self, rel: &str) -> Result<Value> {
        let p = self.root.join(rel);
        let bytes = std::fs::read(&p).map_err(|e| Error::Config(format!("{}: {e}", p.display())))?;
        serde_json::from_slice(&bytes).map_err(|e| Error::Config(format!("{}: {e}", p.display())))
    }

    pub(crate) fn weights(&self, dir: &str) -> Result<Vec<PathBuf>> {
        let d = self.root.join(dir);
        let mut files: Vec<PathBuf> = std::fs::read_dir(&d)
            .map_err(|e| Error::Weights(format!("{}: {e}", d.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors" || x == "gguf"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(Error::Weights(format!("no safetensors or GGUF files in {}", d.display())));
        }
        Ok(files)
    }
}

/// A loaded FLUX.2 [klein] pipeline.
pub struct Flux2Klein {
    backend: Backend,
    dit_cfg: Flux2Config,
    dit: Weights,
    te_cfg: Qwen3Config,
    te_theta: f32,
    te: Weights,
    ae: Autoencoder,
    tokenizer: tokenizers::Tokenizer,
    distilled: bool,
}

impl std::fmt::Debug for Flux2Klein {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Flux2Klein")
            .field("backend", &self.backend)
            .field("distilled", &self.distilled)
            .field("resident_bytes", &self.resident_bytes())
            .finish_non_exhaustive()
    }
}

pub(crate) fn parse<T: for<'de> Deserialize<'de>>(v: Value, what: &str) -> Result<T> {
    serde_json::from_value(v).map_err(|e| Error::Config(format!("{what}: {e}")))
}

impl Flux2Klein {
    /// Load a checkpoint. Refuses to run on the CPU when the host has GPU
    /// hardware this build cannot drive.
    ///
    /// # Errors
    /// Configuration, weight or backend failures, each named.
    pub fn load(files: &CheckpointFiles, opts: LoadOptions) -> Result<Self> {
        let index = files.json("model_index.json")?;
        let class = index.get("_class_name").and_then(Value::as_str).unwrap_or_default();
        if class != "Flux2KleinPipeline" {
            return Err(Error::Config(format!("pipeline class {class:?} is not Flux2KleinPipeline")));
        }
        let distilled = index.get("is_distilled").and_then(Value::as_bool).unwrap_or(false);
        let sched = files.json("scheduler/scheduler_config.json")?;
        if sched.get("time_shift_type").and_then(Value::as_str) != Some("exponential")
            || sched.get("use_dynamic_shifting").and_then(Value::as_bool) != Some(true)
        {
            return Err(Error::Config("expected an exponential, dynamically shifted flow-match schedule".into()));
        }

        let dit_cfg: Flux2Config = parse(files.json("transformer/config.json")?, "transformer config")?;
        dit_cfg.validate()?;
        let te_cfg: Qwen3Config = parse(files.json("text_encoder/config.json")?, "text encoder config")?;
        let te_theta = te_cfg.theta()? as f32;
        let vae_cfg = Autoencoder::config(files)?;
        let want_ctx = te_cfg.hidden_size * PROMPT_LAYERS.len() as u64;
        if dit_cfg.joint_attention_dim != want_ctx {
            return Err(Error::Config(format!(
                "transformer expects {}-wide text conditioning, the encoder gives {want_ctx}",
                dit_cfg.joint_attention_dim
            )));
        }
        if dit_cfg.in_channels != vae_cfg.latent_channels * 4 {
            return Err(Error::Config("transformer and autoencoder latent widths disagree".into()));
        }

        let backend = opts.backend()?;
        tracing::info!(backend = backend.name(), gpu = backend.is_gpu(), "diffusion backend selected");
        let linear = opts.precision.wtype();

        let dit_files = SafeTensors::open(&files.weights("transformer")?)?;
        let dit = Weights::load(&backend, &dit_files, &dit_cfg.weight_specs(linear))?;
        drop(dit_files);

        let last = *PROMPT_LAYERS.iter().max().expect("non-empty");
        let te_files = SafeTensors::open(&files.weights("text_encoder")?)?;
        let te = Weights::load(&backend, &te_files, &te_cfg.weight_specs(qwen3::Layout::CAUSAL_LM, last, linear)?)?;
        drop(te_files);

        let ae = Autoencoder::load(&backend, files, vae_cfg)?;

        let tok_path = files.root.join("tokenizer/tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", tok_path.display())))?;

        Ok(Self { backend, dit_cfg, dit, te_cfg, te_theta, te, ae, tokenizer, distilled })
    }

    /// Device bytes held by the weights.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.dit.bytes() + self.te.bytes() + self.ae.w.bytes()
    }

    /// Backend device name.
    #[must_use]
    pub fn device(&self) -> &str {
        self.backend.name()
    }

    /// Whether the checkpoint is step-distilled (guidance has no effect).
    #[must_use]
    pub fn is_distilled(&self) -> bool {
        self.distilled
    }

    fn tokens(&self, prompt: &str) -> Result<(Vec<i32>, usize)> {
        let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let enc = self.tokenizer.encode(text, false).map_err(|e| Error::Tokenizer(e.to_string()))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        ids.truncate(MAX_PROMPT_TOKENS);
        let real = ids.len();
        ids.resize(MAX_PROMPT_TOKENS, PAD_TOKEN);
        Ok((ids.into_iter().map(|t| t as i32).collect(), real))
    }

    /// Prompt conditioning `[MAX_PROMPT_TOKENS][hidden * layers]`.
    fn encode(&self, prompt: &str) -> Result<Vec<f32>> {
        let (ids, real) = self.tokens(prompt)?;
        let n = ids.len();
        let mut g = Graph::new(&self.backend)?;
        let io = qwen3::build(&mut g, &self.te_cfg, &self.te, qwen3::Layout::CAUSAL_LM, n as i64, &PROMPT_LAYERS, self.te_theta, false);
        g.finish(&[io.out])?;
        g.set_i32(io.tokens, &ids);
        let pos: Vec<i32> = (0..n as i32).collect();
        g.set_i32(io.positions, &pos);
        g.set_f16(io.mask, &qwen3::mask(n, real));
        g.compute()?;
        Ok(g.read_f32(io.out))
    }

    /// Generate one image.
    ///
    /// # Errors
    /// [`Error::Request`] for dimensions or step counts the model cannot
    /// serve; backend failures otherwise.
    pub fn generate(&mut self, req: &Request) -> Result<Image> {
        let cell = self.ae.cell();
        if req.width == 0 || req.height == 0 || !req.width.is_multiple_of(cell) || !req.height.is_multiple_of(cell) {
            return Err(Error::Request(format!("width and height must be positive multiples of {cell}")));
        }
        if req.steps == 0 {
            return Err(Error::Request("steps must be at least 1".into()));
        }
        for (i, r) in req.references.iter().enumerate() {
            if r.width == 0 || r.height == 0 || r.width % cell != 0 || r.height % cell != 0 {
                return Err(Error::Request(format!("reference {i}: sides must be positive multiples of {cell}")));
            }
            check_reference_size(i, r, MAX_REFERENCE_PIXELS)?;
        }
        let n = (req.width / cell) as usize * (req.height / cell) as usize * self.dit_cfg.in_channels as usize;
        let noise = schedule::gaussian(req.seed, n);
        self.run(req, noise)
    }

    /// The denoising pipeline from a given starting latent, laid out
    /// `[tokens][channels]` with tokens in row-major order.
    fn run(&mut self, req: &Request, noise: Vec<f32>) -> Result<Image> {
        let cell = self.ae.cell();
        let use_cfg = !self.distilled && req.guidance_scale > 1.0;

        let t0 = Instant::now();
        let cond = self.encode(&req.prompt)?;
        let uncond = if use_cfg { Some(self.encode("")?) } else { None };
        let mut grids = vec![(0.0f32, (req.height / cell) as usize, (req.width / cell) as usize)];
        let mut reference_tokens = Vec::new();
        for (k, r) in req.references.iter().enumerate() {
            reference_tokens.extend(self.ae.encode(&self.backend, r)?);
            grids.push((REFERENCE_T_STEP * (k + 1) as f32, (r.height / cell) as usize, (r.width / cell) as usize));
        }
        let encode_ms = t0.elapsed().as_millis() as u64;

        let (_, gh, gw) = grids[0];
        let n_img = gh * gw;
        let n_all = grids.iter().map(|g| g.1 * g.2).sum::<usize>();
        let ch = self.dit_cfg.in_channels as usize;
        let n_txt = MAX_PROMPT_TOKENS;

        let t1 = Instant::now();
        let mut g = Graph::new(&self.backend)?;
        let io = flux2::build(&mut g, &self.dit_cfg, &self.dit, n_txt as i64, n_all as i64);
        g.finish(&[io.out])?;
        let pos = flux2::rope_positions(&flux2::positions(n_txt, &grids));
        let freq_factors = flux2::rope_freq_factors(&self.dit_cfg);
        let sig = schedule::sigmas(req.steps as usize, n_img);
        debug_assert_eq!(noise.len(), n_img * ch);
        let mut tokens = noise;
        tokens.extend_from_slice(&reference_tokens);
        drop(reference_tokens);
        let mut v = vec![0.0; n_img * ch];
        let mut vu = if use_cfg { vec![0.0; n_img * ch] } else { Vec::new() };
        let mut evaluations = 0u32;
        // The allocator reuses an input's memory once the graph has consumed
        // it, so every input is written before every evaluation.
        let evaluate = |tokens: &[f32], feat: &[f32], txt: &[f32], out: &mut [f32]| -> Result<()> {
            g.set_i32(io.pos, &pos);
            g.set_f32(io.freq_factors, &freq_factors);
            g.set_f32(io.t_feat, feat);
            g.set_f32(io.img, tokens);
            g.set_f32(io.txt, txt);
            g.compute()?;
            g.read_f32_prefix(io.out, out);
            Ok(())
        };
        for i in 0..req.steps as usize {
            let feat = flux2::timestep_features(sig[i] * 1000.0, self.dit_cfg.timestep_guidance_channels as usize);
            evaluate(&tokens, &feat, &cond, &mut v)?;
            evaluations += 1;
            if let Some(u) = &uncond {
                evaluate(&tokens, &feat, u, &mut vu)?;
                evaluations += 1;
                for (a, &b) in v.iter_mut().zip(&vu) {
                    *a = b + req.guidance_scale * (*a - b);
                }
            }
            let dt = sig[i + 1] - sig[i];
            for (xi, vi) in tokens.iter_mut().zip(&v) {
                *xi += dt * vi;
            }
        }
        let x = &tokens[..n_img * ch];
        drop(g);
        let denoise_ms = t1.elapsed().as_millis() as u64;

        let t2 = Instant::now();
        let rgb = self.ae.decode(&self.backend, x, gh, gw)?;
        let decode_ms = t2.elapsed().as_millis() as u64;

        Ok(Image {
            width: req.width,
            height: req.height,
            rgb,
            seed: req.seed,
            evaluations,
            timings: Timings { encode_ms, denoise_ms, decode_ms },
        })
    }
}

/// A reference of at most `max_pixels` whose buffer holds exactly its
/// pixels, counted wide enough that no side can wrap the product.
pub(crate) fn check_reference_size(i: usize, r: &RgbImage, max_pixels: u32) -> Result<()> {
    let pixels = u64::from(r.width) * u64::from(r.height);
    if pixels > u64::from(max_pixels) {
        return Err(Error::Request(format!("reference {i}: larger than {max_pixels} pixels")));
    }
    if r.rgb.len() as u64 != pixels * 3 {
        return Err(Error::Request(format!("reference {i}: pixel buffer does not match its size")));
    }
    Ok(())
}

/// The FLUX.2 autoencoder with its latent statistics, as FLUX.2 [klein] and
/// FLUX 3 Image Klein use it: images to normalised, 2x2-patched latent
/// tokens and back.
pub(crate) struct Autoencoder {
    pub(crate) cfg: VaeConfig,
    pub(crate) w: Weights,
    bn_mean: Vec<f32>,
    bn_std: Vec<f32>,
}

impl Autoencoder {
    /// `vae/config.json`, checked for the patched latent statistics and the
    /// post-quantisation convolution this implementation covers.
    pub(crate) fn config(files: &CheckpointFiles) -> Result<VaeConfig> {
        let cfg: VaeConfig = parse(files.json("vae/config.json")?, "vae config")?;
        cfg.validate()?;
        if cfg.patch_size != [2, 2] || !cfg.use_post_quant_conv {
            return Err(Error::Config("expected patched latent statistics and a post-quantisation convolution".into()));
        }
        Ok(cfg)
    }

    /// Encoder and decoder weights and the latent statistics from `vae/`.
    pub(crate) fn load(backend: &Backend, files: &CheckpointFiles, cfg: VaeConfig) -> Result<Self> {
        Self::load_from(backend, SafeTensors::open(&files.weights("vae")?)?, cfg)
    }

    /// As [`Autoencoder::load`], from tensors already opened under the
    /// diffusers names.
    pub(crate) fn load_from(backend: &Backend, vae_files: SafeTensors, cfg: VaeConfig) -> Result<Self> {
        let mut specs = cfg.weight_specs();
        specs.extend(cfg.encoder_weight_specs());
        let w = Weights::load(backend, &vae_files, &specs)?;
        let (bn_mean, bn_std) = vae::latent_stats(&vae_files, &cfg)?;
        Ok(Self { cfg, w, bn_mean, bn_std })
    }

    /// The configuration of a FLUX.2 autoencoder given as JSON text.
    pub(crate) fn config_from_json(text: &str) -> Result<VaeConfig> {
        let cfg: VaeConfig = parse(serde_json::from_str(text).map_err(|e| Error::Config(format!("vae config: {e}")))?, "vae config")?;
        cfg.validate()?;
        if cfg.patch_size != [2, 2] || !cfg.use_post_quant_conv {
            return Err(Error::Config("expected patched latent statistics and a post-quantisation convolution".into()));
        }
        Ok(cfg)
    }

    /// Pixels per latent token along each side.
    pub(crate) fn cell(&self) -> u32 {
        self.cfg.scale_factor() as u32 * 2
    }

    /// 8-bit RGB of patched latent tokens `[gh * gw][channels]`.
    pub(crate) fn decode(&self, backend: &Backend, x: &[f32], gh: usize, gw: usize) -> Result<Vec<u8>> {
        let lat = self.unpatch(x, gh, gw);
        let mut g = Graph::new(backend)?;
        let io = vae::build_decoder(&mut g, &self.cfg, &self.w, (2 * gw) as i64, (2 * gh) as i64);
        g.finish(&[io.out])?;
        g.set_f32(io.latents, &lat);
        g.compute()?;
        let px = g.read_f32(io.out);
        let f = self.cfg.scale_factor() as usize;
        Ok(to_rgb(&px, 2 * gw * f, 2 * gh * f))
    }

    /// Encode a reference image to normalised, patched latent tokens
    /// `[tokens][channels]` in row-major order.
    pub(crate) fn encode(&self, backend: &Backend, r: &RgbImage) -> Result<Vec<f32>> {
        let (w, h) = (r.width as usize, r.height as usize);
        let mut px = vec![0f32; 3 * w * h];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    px[c * h * w + y * w + x] = f32::from(r.rgb[(y * w + x) * 3 + c]) / 127.5 - 1.0;
                }
            }
        }
        let mut g = Graph::new(backend)?;
        let io = vae::build_encoder(&mut g, &self.cfg, &self.w, w as i64, h as i64);
        g.finish(&[io.mean])?;
        g.set_f32(io.pixels, &px);
        g.compute()?;
        let mean = g.read_f32(io.mean);
        let f = self.cfg.scale_factor() as usize;
        Ok(self.patch(&mean, h / f / 2, w / f / 2))
    }

    /// The 2x2 patching and latent normalisation: a `[W, H, C]` latent image
    /// to tokens `[gh * gw][c * 4]`. Inverse of [`Self::unpatch`].
    fn patch(&self, lat: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let pc = self.cfg.latent_channels as usize * 4;
        let (w, h) = (2 * gw, 2 * gh);
        let mut out = vec![0f32; gh * gw * pc];
        for ty in 0..gh {
            for tx in 0..gw {
                let tok = ty * gw + tx;
                for k in 0..pc {
                    let (cl, ph, pw) = (k / 4, (k / 2) % 2, k % 2);
                    let v = lat[cl * h * w + (2 * ty + ph) * w + 2 * tx + pw];
                    out[tok * pc + k] = (v - self.bn_mean[k]) / self.bn_std[k];
                }
            }
        }
        out
    }

    /// Undo the latent normalisation and the 2x2 patching: tokens
    /// `[gh * gw][c * 4]` to a `[W, H, C]` latent image.
    pub(crate) fn unpatch(&self, x: &[f32], gh: usize, gw: usize) -> Vec<f32> {
        let pc = self.cfg.latent_channels as usize * 4;
        let c = pc / 4;
        let (w, h) = (2 * gw, 2 * gh);
        let mut out = vec![0f32; c * h * w];
        for ty in 0..gh {
            for tx in 0..gw {
                let tok = ty * gw + tx;
                for k in 0..pc {
                    let v = x[tok * pc + k] * self.bn_std[k] + self.bn_mean[k];
                    let (cl, ph, pw) = (k / 4, (k / 2) % 2, k % 2);
                    let (yy, xx) = (2 * ty + ph, 2 * tx + pw);
                    out[cl * h * w + yy * w + xx] = v;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod parity;

fn to_rgb(px: &[f32], w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let v = px[c * h * w + y * w + x];
                let u = ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                rgb[(y * w + x) * 3 + c] = u;
            }
        }
    }
    rgb
}

#[cfg(test)]
mod size_tests {
    use super::*;

    #[test]
    fn a_reference_whose_pixel_count_wraps_u32_is_refused() {
        let huge = RgbImage { width: 65536, height: 65536, rgb: Vec::new() };
        let err = check_reference_size(0, &huge, MAX_REFERENCE_PIXELS).unwrap_err().to_string();
        assert!(err.contains("larger than"), "{err}");
        let small = RgbImage { width: 16, height: 16, rgb: vec![0; 16 * 16 * 3] };
        assert!(check_reference_size(0, &small, MAX_REFERENCE_PIXELS).is_ok());
        let short = RgbImage { rgb: vec![0; 3], ..small };
        assert!(check_reference_size(0, &short, MAX_REFERENCE_PIXELS).is_err());
    }
}
