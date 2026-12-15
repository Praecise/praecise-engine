//! Gemma 4 decoder used as a prompt encoder (LTX-2.5).
//!
//! The prompt conditioning is every hidden state of the decoder: the scaled
//! token embeddings, the output of each layer, and in place of the last
//! layer's output its final-normalised form. Layers are sliding-window or
//! full causal attention. Where Gemma 3 differs:
//!
//! - every norm scales by `weight` itself, not `1 + weight`;
//! - attention takes no `1/sqrt(width)` scale (queries and keys are
//!   RMS-normalised per head), and values are RMS-normalised per head
//!   without a weight;
//! - full layers are wider (`global_head_dim`) with their own key head count
//!   (`num_global_key_value_heads`), and with `attention_k_eq_v` they have no
//!   value projection: the values are the key projection, before the key norm
//!   and rotation;
//! - the full layers' rotation is proportional: only the first
//!   `partial_rotary_factor` of each head's pairs turn, with frequencies taken
//!   over the full head width; the rest stay put;
//! - each layer's output is multiplied by its learned `layer_scalar`.
//!
//! Only the prompt tokens are encoded. Padding before them is hidden from
//! every query in the reference, so leaving it out changes nothing except
//! the absolute positions, which are passed in.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    reason = "tensor and kernel math: sizes, indices and counts move between usize, i64, u32 and f32 within bounds the tensor shapes fix; a checked conversion at each site would change no value"
)]

use serde::Deserialize;
use serde_json::Value;

use crate::error::{Error, Result};
use crate::ggml::{Backend, Graph, Tn, WType, WeightSpec, Weights};
use crate::pipeline::{parse, LoadOptions, Precision};
use crate::safetensors::SafeTensors;
use llama_cpp_sys_2 as sys;

/// Tensor-name prefix of the decoder in the released file.
const PREFIX: &str = "model.";

/// Rotary settings of one attention kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotary {
    /// Rotary base.
    pub theta: f64,
    /// Share of the head's pairs that turn (1 for every pair).
    pub proportion: f64,
}

/// Text configuration (`text_config` of the `gemma_config` header entry).
#[derive(Debug, Clone, Deserialize)]
#[allow(missing_docs, clippy::struct_excessive_bools)]
pub struct Gemma4Config {
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    #[serde(default)]
    pub global_head_dim: Option<u64>,
    #[serde(default)]
    pub num_global_key_value_heads: Option<u64>,
    #[serde(default)]
    pub attention_k_eq_v: bool,
    pub num_hidden_layers: usize,
    pub rms_norm_eps: f64,
    pub vocab_size: u64,
    pub sliding_window: Option<u64>,
    pub layer_types: Vec<String>,
    pub rope_parameters: Value,
    #[serde(default)]
    pub hidden_activation: Option<String>,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub hidden_size_per_layer_input: Option<u64>,
    #[serde(default)]
    pub num_kv_shared_layers: Option<usize>,
    #[serde(default)]
    pub enable_moe_block: bool,
    #[serde(default)]
    pub use_double_wide_mlp: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
}

impl Gemma4Config {
    /// Read from the `gemma_config` header entry (or its `text_config`).
    ///
    /// # Errors
    /// [`Error::Config`] when it does not parse or asks for something this
    /// encoder does not implement.
    pub fn from_json(v: Value) -> Result<Self> {
        let v = match v.get("text_config") {
            Some(t) => t.clone(),
            None => v,
        };
        let c: Self = parse(v, "Gemma 4 text encoder config")?;
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        let unsupported = [
            (self.attention_bias, "attention biases"),
            (self.hidden_size_per_layer_input.is_some_and(|n| n > 0), "per-layer input embeddings"),
            (self.num_kv_shared_layers.is_some_and(|n| n > 0), "shared key-value layers"),
            (self.enable_moe_block, "mixture-of-experts blocks"),
            (self.use_double_wide_mlp, "double-wide feed-forward"),
        ];
        for (on, what) in unsupported {
            if on {
                return Err(Error::Config(format!("Gemma 4 text encoder: {what} not implemented")));
            }
        }
        if let Some(a) = &self.hidden_activation
            && a != "gelu_pytorch_tanh"
        {
            return Err(Error::Config(format!("activation {a:?} is not implemented")));
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(Error::Config("layer_types disagrees with num_hidden_layers".into()));
        }
        if self.layer_types.iter().any(|t| t != "sliding_attention" && t != "full_attention") {
            return Err(Error::Config("layer types other than sliding_attention and full_attention".into()));
        }
        let kinds = self.layer_types();
        for sliding in [true, false].into_iter().filter(|k| kinds.contains(k)) {
            let (hd, kv) = self.head(sliding);
            if !self.num_attention_heads.is_multiple_of(kv) || !hd.is_multiple_of(2) {
                return Err(Error::Config("text encoder head layout".into()));
            }
            self.rotary(sliding)?;
        }
        Ok(())
    }

    /// Whether each layer uses sliding-window attention.
    #[must_use]
    pub fn layer_types(&self) -> Vec<bool> {
        self.layer_types.iter().map(|s| s == "sliding_attention").collect()
    }

    /// Head width and key head count of the sliding (`true`) or full layers.
    #[must_use]
    pub fn head(&self, sliding: bool) -> (u64, u64) {
        if sliding {
            return (self.head_dim, self.num_key_value_heads);
        }
        let hd = self.global_head_dim.unwrap_or(self.head_dim);
        let kv = if self.attention_k_eq_v { self.num_global_key_value_heads.unwrap_or(self.num_key_value_heads) } else { self.num_key_value_heads };
        (hd, kv)
    }

    /// Whether the full layers take their values from the key projection.
    #[must_use]
    pub fn values_are_keys(&self, sliding: bool) -> bool {
        self.attention_k_eq_v && !sliding
    }

    /// Rotary settings of the sliding (`true`) or full layers.
    ///
    /// # Errors
    /// On a missing entry or an unimplemented scheme.
    pub fn rotary(&self, sliding: bool) -> Result<Rotary> {
        let key = if sliding { "sliding_attention" } else { "full_attention" };
        let p = self.rope_parameters.get(key).ok_or_else(|| Error::Config(format!("rope_parameters lacks {key}")))?;
        let theta = p.get("rope_theta").and_then(Value::as_f64).ok_or_else(|| Error::Config(format!("rope_parameters.{key} lacks rope_theta")))?;
        if p.get("factor").and_then(Value::as_f64).is_some_and(|f| (f - 1.0).abs() > f64::EPSILON) {
            return Err(Error::Config("scaled rotary positions are not implemented".into()));
        }
        match p.get("rope_type").and_then(Value::as_str) {
            None | Some("default") => Ok(Rotary { theta, proportion: 1.0 }),
            Some("proportional") => Ok(Rotary { theta, proportion: p.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0) }),
            Some(other) => Err(Error::Config(format!("rope type {other:?} is not implemented"))),
        }
    }

    /// Every weight of the decoder under `prefix`.
    #[must_use]
    pub fn weight_specs(&self, prefix: &str, embed: WType, linear: WType) -> Vec<WeightSpec> {
        let d = self.hidden_size;
        let ff = self.intermediate_size;
        let mut v = vec![
            WeightSpec::new(format!("{prefix}embed_tokens.weight"), &[self.vocab_size, d], embed),
            WeightSpec::new(format!("{prefix}norm.weight"), &[d], WType::F32),
        ];
        for (i, sliding) in self.layer_types().into_iter().enumerate() {
            let (hd, nkv) = self.head(sliding);
            let q = self.num_attention_heads * hd;
            let kv = nkv * hd;
            let p = format!("{prefix}layers.{i}");
            for n in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                v.push(WeightSpec::new(format!("{p}.{n}.weight"), &[d], WType::F32));
            }
            v.push(WeightSpec::new(format!("{p}.layer_scalar"), &[1], WType::F32));
            v.push(WeightSpec::new(format!("{p}.self_attn.q_proj.weight"), &[q, d], linear));
            v.push(WeightSpec::new(format!("{p}.self_attn.k_proj.weight"), &[kv, d], linear));
            if !self.values_are_keys(sliding) {
                v.push(WeightSpec::new(format!("{p}.self_attn.v_proj.weight"), &[kv, d], linear));
            }
            v.push(WeightSpec::new(format!("{p}.self_attn.o_proj.weight"), &[d, q], linear));
            v.push(WeightSpec::new(format!("{p}.self_attn.q_norm.weight"), &[hd], WType::F32));
            v.push(WeightSpec::new(format!("{p}.self_attn.k_norm.weight"), &[hd], WType::F32));
            v.push(WeightSpec::new(format!("{p}.mlp.gate_proj.weight"), &[ff, d], linear));
            v.push(WeightSpec::new(format!("{p}.mlp.up_proj.weight"), &[ff, d], linear));
            v.push(WeightSpec::new(format!("{p}.mlp.down_proj.weight"), &[d, ff], linear));
        }
        v
    }

    /// Rotary tables `(cos, sin)` over `[token][head width]` for positions
    /// `start..start + n` of the sliding (`true`) or full layers, computed in
    /// float32 as the reference does. Pairs past the rotated share have
    /// frequency zero (cos 1, sin 0).
    ///
    /// # Errors
    /// As [`Self::rotary`].
    pub fn rotary_tables(&self, sliding: bool, start: usize, n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let r = self.rotary(sliding)?;
        let hd = self.head(sliding).0 as usize;
        let half = hd / 2;
        let turned = ((r.proportion * hd as f64) as usize / 2).min(half);
        let inv: Vec<f32> = (0..half).map(|i| if i < turned { 1.0f32 / (r.theta as f32).powf((2 * i) as f32 / hd as f32) } else { 0.0 }).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(n * hd), Vec::with_capacity(n * hd));
        for t in start..start + n {
            for j in 0..hd {
                let a = t as f32 * inv[j % half];
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
        Ok((cos, sin))
    }

    /// Additive causal mask `[query][key]` over `n` consecutive tokens,
    /// limited to the sliding window when `sliding`.
    #[must_use]
    pub fn mask(&self, n: usize, sliding: bool) -> Vec<f32> {
        let w = if sliding { self.sliding_window.map_or(usize::MAX, |w| w as usize) } else { usize::MAX };
        let mut m = vec![0f32; n * n];
        for q in 0..n {
            for k in 0..n {
                if k > q || q - k >= w {
                    m[q * n + k] = f32::NEG_INFINITY;
                }
            }
        }
        m
    }
}

/// `x * weight` after an RMS norm.
fn norm(g: &mut Graph, x: Tn, w: Tn, eps: f32) -> Tn {
    let h = g.rms_norm(x, eps);
    g.mul(h, w)
}

/// A loaded Gemma 4 prompt encoder.
pub struct Gemma4Encoder {
    backend: Backend,
    cfg: Gemma4Config,
    w: Weights,
    embed_scale: f32,
    exact: bool,
}

impl std::fmt::Debug for Gemma4Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gemma4Encoder").field("backend", &self.backend.name()).finish_non_exhaustive()
    }
}

impl Gemma4Encoder {
    /// Bytes its weights hold on its backend.
    pub(crate) fn bytes(&self) -> usize {
        self.w.bytes()
    }

    /// Whether it runs on the host processor.
    #[must_use]
    pub fn on_host(&self) -> bool {
        !self.backend.is_gpu()
    }

    /// Load the encoder from the released single file (`model.*` decoder
    /// tensors, the configuration in its `gemma_config` header entry).
    ///
    /// # Errors
    /// On an unsupported configuration, missing weights or no usable backend.
    pub fn load(st: &SafeTensors, opts: LoadOptions) -> Result<Self> {
        let raw = st.metadata("gemma_config").ok_or_else(|| Error::Config("Gemma 4 file has no gemma_config".into()))?;
        let v: Value = serde_json::from_str(raw).map_err(|e| Error::Config(format!("gemma_config: {e}")))?;
        let cfg = Gemma4Config::from_json(v)?;
        let backend = opts.backend()?;
        let exact = opts.precision == Precision::F32;
        let embed = if exact { WType::F32 } else { WType::F16 };
        let w = Weights::load(&backend, st, &cfg.weight_specs(PREFIX, embed, opts.precision.wtype()))?;
        // The reference multiplies by sqrt(width) held in the weights' type.
        let s = (cfg.hidden_size as f32).sqrt();
        let embed_scale = if exact { s } else { half::bf16::from_f32(s).to_f32() };
        Ok(Self { backend, cfg, w, embed_scale, exact })
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &Gemma4Config {
        &self.cfg
    }

    /// Every hidden state of `tokens` placed at positions
    /// `start..start + tokens.len()`, as `[token][width][state]` with
    /// `num_hidden_layers + 1` states (embeddings first, final-normalised
    /// last).
    ///
    /// # Errors
    /// When there are no tokens, a token is outside the vocabulary, or the
    /// backend fails.
    pub fn forward(&self, tokens: &[u32], start: usize) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        if n == 0 || tokens.iter().any(|&t| u64::from(t) >= cfg.vocab_size) {
            return Err(Error::Request("prompt tokens outside the vocabulary".into()));
        }
        let d = cfg.hidden_size as i64;
        let nh = cfg.num_attention_heads as i64;
        let eps = cfg.rms_norm_eps as f32;
        let ni = n as i64;
        let w = &self.w;
        let kinds = cfg.layer_types();

        let mut g = Graph::new(&self.backend)?;
        let ids = g.input(sys::GGML_TYPE_I32, &[ni]);
        // Index 0: sliding, 1: full, for the kinds the model has; each kind
        // has its own head width.
        let tables: Vec<Option<(Tn, Tn, Tn)>> = [true, false]
            .into_iter()
            .map(|sliding| {
                kinds.contains(&sliding).then(|| {
                    let hd = cfg.head(sliding).0 as i64;
                    (g.input(sys::GGML_TYPE_F32, &[hd, 1, ni]), g.input(sys::GGML_TYPE_F32, &[hd, 1, ni]), g.input(sys::GGML_TYPE_F16, &[ni, ni]))
                })
            })
            .collect();
        let x = g.get_rows(w.get(&format!("{PREFIX}embed_tokens.weight")), ids);
        let mut x = g.scale_bias(x, self.embed_scale, 0.0);
        let mut states = vec![x];
        for (i, &sliding) in kinds.iter().enumerate() {
            let (cos, sin, mask) = tables[usize::from(!sliding)].ok_or_else(|| Error::Config("layer kind without rotary tables".into()))?;
            let (hd, nkv) = cfg.head(sliding);
            let (hd, nkv) = (hd as i64, nkv as i64);
            let p = format!("{PREFIX}layers.{i}");
            let wn = |s: &str| w.get(&format!("{p}.{s}"));
            let h = norm(&mut g, x, wn("input_layernorm.weight"), eps);
            let q = g.linear(wn("self_attn.q_proj.weight"), h);
            let kp = g.linear(wn("self_attn.k_proj.weight"), h);
            let vp = if cfg.values_are_keys(sliding) { kp } else { g.linear(wn("self_attn.v_proj.weight"), h) };
            let q = g.reshape(q, &[hd, nh, ni]);
            let k = g.reshape(kp, &[hd, nkv, ni]);
            let v = g.reshape(vp, &[hd, nkv, ni]);
            let q = norm(&mut g, q, wn("self_attn.q_norm.weight"), eps);
            let k = norm(&mut g, k, wn("self_attn.k_norm.weight"), eps);
            let v = g.rms_norm(v, eps);
            let q = g.rotate_half_rope(q, cos, sin);
            let k = g.rotate_half_rope(k, cos, sin);
            let q = g.permute(q, [0, 2, 1, 3]);
            let k = g.permute(k, [0, 2, 1, 3]);
            let v = g.permute(v, [0, 2, 1, 3]);
            let o = if self.exact {
                g.attention_exact(q, k, v, Some(mask), 1.0)
            } else {
                let k = g.cast(k, sys::GGML_TYPE_F16);
                let v = g.cast(v, sys::GGML_TYPE_F16);
                g.attention(q, k, v, Some(mask), 1.0, true)
            };
            let o = g.reshape(o, &[hd * nh, ni]);
            let o = g.linear(wn("self_attn.o_proj.weight"), o);
            let o = norm(&mut g, o, wn("post_attention_layernorm.weight"), eps);
            x = g.add(x, o);
            let h = norm(&mut g, x, wn("pre_feedforward_layernorm.weight"), eps);
            let gate = g.linear(wn("mlp.gate_proj.weight"), h);
            let gate = if self.exact { g.gelu_tanh_exact(gate) } else { g.gelu_tanh(gate) };
            let up = g.linear(wn("mlp.up_proj.weight"), h);
            let m = g.mul(gate, up);
            let m = g.linear(wn("mlp.down_proj.weight"), m);
            let m = norm(&mut g, m, wn("post_feedforward_layernorm.weight"), eps);
            x = g.add(x, m);
            x = g.mul(x, wn("layer_scalar"));
            states.push(x);
        }
        let last = states.len() - 1;
        states[last] = norm(&mut g, x, w.get(&format!("{PREFIX}norm.weight")), eps);
        g.finish(&states)?;
        g.set_i32(ids, &tokens.iter().map(|&t| t as i32).collect::<Vec<_>>());
        for (j, &(cos, sin, mask)) in tables.iter().enumerate().filter_map(|(j, t)| t.as_ref().map(|t| (j, t))) {
            let sliding = j == 0;
            let (c, s) = cfg.rotary_tables(sliding, start, n)?;
            g.set_f32(cos, &c);
            g.set_f32(sin, &s);
            g.set_f16(mask, &cfg.mask(n, sliding));
        }
        g.compute()?;
        let du = d as usize;
        let l = states.len();
        let mut out = vec![0f32; n * du * l];
        for (si, &t) in states.iter().enumerate() {
            let s = g.read_f32(t);
            for (tok, row) in s.chunks_exact(du).enumerate() {
                for (c, &v) in row.iter().enumerate() {
                    out[(tok * du + c) * l + si] = v;
                }
            }
        }
        Ok(out)
    }
}

/// The tokenizer the released file carries in its `tokenizer_json` tensor.
///
/// # Errors
/// When the file has no tokenizer or it does not parse.
pub fn embedded_tokenizer(st: &SafeTensors) -> Result<tokenizers::Tokenizer> {
    let t = st.get("tokenizer_json").ok_or_else(|| Error::Tokenizer("the Gemma 4 file carries no tokenizer_json".into()))?;
    tokenizers::Tokenizer::from_bytes(t.bytes).map_err(|e| Error::Tokenizer(format!("embedded tokenizer: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Gemma4Config {
        Gemma4Config::from_json(serde_json::json!({ "text_config": {
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 4, "global_head_dim": 8, "num_global_key_value_heads": 1, "attention_k_eq_v": true,
            "num_hidden_layers": 3, "rms_norm_eps": 1e-6, "vocab_size": 10, "sliding_window": 2,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}}
        }}))
        .unwrap()
    }

    #[test]
    fn full_layers_are_wider_and_take_values_from_keys() {
        let c = cfg();
        assert_eq!(c.head(true), (4, 1));
        assert_eq!(c.head(false), (8, 1));
        assert!(c.values_are_keys(false) && !c.values_are_keys(true));
        let specs = c.weight_specs("model.", WType::F32, WType::F32);
        assert!(specs.iter().any(|s| s.name == "model.layers.0.self_attn.v_proj.weight"));
        assert!(!specs.iter().any(|s| s.name == "model.layers.2.self_attn.v_proj.weight"));
    }

    #[test]
    fn proportional_rotation_turns_only_its_share() {
        let c = cfg();
        // Full layers: width 8, a quarter turns: one of four pairs.
        let (cos, sin) = c.rotary_tables(false, 3, 1).unwrap();
        assert!((cos[0] - 3f32.cos()).abs() < 1e-6 && (sin[0] - 3f32.sin()).abs() < 1e-6);
        for j in [1, 2, 3, 5, 6, 7] {
            assert_eq!((cos[j], sin[j]), (1.0, 0.0), "pair {j}");
        }
        // Sliding layers turn every pair.
        let (_, sin) = c.rotary_tables(true, 3, 1).unwrap();
        assert!(sin[1] != 0.0);
    }

    #[test]
    fn unimplemented_variants_are_refused() {
        let mut v = serde_json::to_value(serde_json::json!({
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 4, "num_hidden_layers": 1, "rms_norm_eps": 1e-6, "vocab_size": 10,
            "layer_types": ["full_attention"], "rope_parameters": {"full_attention": {"rope_theta": 1e6}},
            "enable_moe_block": true
        }))
        .unwrap();
        assert!(Gemma4Config::from_json(v.clone()).is_err());
        v["enable_moe_block"] = Value::Bool(false);
        assert!(Gemma4Config::from_json(v).is_ok());
    }
}

/// Agreement with the reference on fixtures produced by
/// `tests/parity/make_gemma4_fixtures.py`: a random checkpoint with the
/// released layout (both attention kinds, a biting sliding window, wider full
/// layers whose keys are also the values, proportional rotation, layer
/// scalars) at tiny widths.
///
/// Run with `PRAECISE_GEMMA4_PARITY=<fixture dir> cargo test -p
/// praecise-diffusion -- --ignored gemma4_parity`.
#[cfg(test)]
mod parity {
    use std::path::PathBuf;

    use super::*;

    fn run(precision: Precision, min_cos: f64, max_rel: f64) {
        let d = PathBuf::from(std::env::var("PRAECISE_GEMMA4_PARITY").expect("PRAECISE_GEMMA4_PARITY names the fixture dir"));
        let m: Value = serde_json::from_slice(&std::fs::read(d.join("meta.json")).unwrap()).unwrap();
        let opts = LoadOptions { precision, cpu_threads: std::thread::available_parallelism().map_or(8, usize::from), device: Some(crate::ggml::Device::Cpu) };
        let st = SafeTensors::open(&[d.join("encoder.safetensors")]).unwrap();
        let e = Gemma4Encoder::load(&st, opts).unwrap();
        assert!(e.on_host());
        for case in m["cases"].as_array().unwrap() {
            let tag = case["tag"].as_str().unwrap();
            let tokens: Vec<u32> = case["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
            let ours = e.forward(&tokens, case["start"].as_u64().unwrap() as usize).unwrap();
            let reference: Vec<f32> = std::fs::read(d.join(format!("out_{tag}.bin"))).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            assert_eq!(ours.len(), reference.len(), "length");
            let (mut dot, mut na, mut nb, mut maxerr, mut maxref) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for (a, b) in ours.iter().zip(&reference) {
                let (a, b) = (f64::from(*a), f64::from(*b));
                dot += a * b;
                na += a * a;
                nb += b * b;
                maxerr = maxerr.max((a - b).abs());
                maxref = maxref.max(b.abs());
            }
            let (cos, rel) = (dot / (na.sqrt() * nb.sqrt()), maxerr / maxref);
            eprintln!("{tag}: cosine {cos:.6}, max relative error {rel:.6}");
            assert!(cos >= min_cos && rel <= max_rel, "{tag}: cosine {cos}, max relative error {rel}");
        }
    }

    #[test]
    #[ignore = "needs the reference fixtures"]
    fn gemma4_parity_f32() {
        run(Precision::F32, 0.999_999, 1e-4);
    }

    /// The reference's own bfloat16 run lands at cosine 0.9990 and a max
    /// relative error of 0.07 to 0.11 from its float32 run on these fixtures;
    /// this bound is tighter than that.
    #[test]
    #[ignore = "needs the reference fixtures"]
    fn gemma4_parity_bf16() {
        run(Precision::Bf16, 0.9995, 5e-2);
    }
}
