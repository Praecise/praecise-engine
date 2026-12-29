//! llama.cpp sampler-chain assembly.
//!
//! Backend-gated: this references the bundled llama.cpp backend, so it is
//! compiled only under the `bundled-llama` feature. A host that provides its
//! own backend builds its sampler chain with its own binding.

use llama_cpp_2::sampling::LlamaSampler;

use crate::config::GenerationConfig;

/// Assemble the llama.cpp sampler chain for a request.
///
/// Stage order mirrors llama.cpp's own default (penalties before truncation,
/// truncation before the distribution draw). The optional `top_k` and `min_p`
/// stages are omitted entirely when unset rather than passed a neutral value,
/// so a request that does not ask for them samples exactly as it did before
/// those knobs existed.
/// Candidates kept before the sorting stages when a request names no `top_k`.
const DEFAULT_TOP_K: i32 = crate::denoise::DEFAULT_TOP_K as i32;

pub fn build_sampler_chain(config: &GenerationConfig, n_vocab: i32) -> LlamaSampler {
    build_sampler_chain_with_grammar(config, None, n_vocab)
}

/// [`build_sampler_chain`] with an optional grammar stage in front.
///
/// The grammar goes first so it masks the tokens that would spell a malformed
/// constrained output before any truncation or temperature stage sees the
/// distribution — constraining after a truncation stage has already discarded
/// candidates can leave nothing legal to draw from. `None` reproduces
/// [`build_sampler_chain`] exactly.
pub fn build_sampler_chain_with_grammar(
    config: &GenerationConfig,
    grammar: Option<LlamaSampler>,
    n_vocab: i32,
) -> LlamaSampler {
    let mut stages = Vec::new();
    if let Some(g) = grammar {
        stages.push(g);
    }
    stages.push(LlamaSampler::penalties(
        n_vocab,
        config.repeat_last_n as i32,
        config.repeat_penalty,
        config.frequency_penalty,
        config.presence_penalty,
    ));
    // Truncate before anything that sorts. `top_p` over a whole vocabulary is a
    // full sort per token per sequence, on the thread that schedules the GPU:
    // on qwen3.8-27b (248k tokens) with sixteen sequences that thread spent a
    // fifth of its time sampling while the GPU waited. llama-server truncates
    // to 40 by default for the same reason, and the Qwen3.8 card recommends 20.
    // A caller that names top_k gets exactly that.
    stages.push(LlamaSampler::top_k(config.top_k.map_or(DEFAULT_TOP_K, |k| k as i32)));
    stages.push(LlamaSampler::temp(config.temperature as f32));
    stages.push(LlamaSampler::top_p(config.top_p as f32, 1));
    if let Some(p) = config.min_p {
        stages.push(LlamaSampler::min_p(p as f32, 1));
    }
    stages.push(LlamaSampler::dist(config.seed as u32));
    LlamaSampler::chain_simple(stages)
}

/// Only the unmodified greedy distribution may skip the sampler chain.
pub(crate) fn plain_greedy(c: &crate::config::GenerationConfig) -> bool {
    c.temperature == 0.0
        && c.repeat_penalty == 1.0
        && c.frequency_penalty == 0.0
        && c.presence_penalty == 0.0
        && c.top_k.is_none()
        && c.min_p.is_none()
        && (0.0..=1.0).contains(&c.top_p)
        && c.response_format.is_none()
        && c.draft_n.is_none()
        && c.commitment_k.is_none()
}

#[test]
fn compact_decode_preserves_sampler_controls() {
    let mut c = crate::config::GenerationConfig {
        temperature: 0.0, repeat_penalty: 1.0, ..Default::default()
    };
    assert!(plain_greedy(&c));
    c.frequency_penalty = 0.25;
    assert!(!plain_greedy(&c));
    c.frequency_penalty = 0.0;
    c.commitment_k = Some(5);
    assert!(!plain_greedy(&c));
    c.commitment_k = None;
    c.temperature = 0.5;
    assert!(!plain_greedy(&c));
}

/// Select a unique, finite winner without materializing a candidate array.
/// Separate the reduction and index lookup so the compiler can vectorize
/// both loops. Ties and nonfinite rows stay on the original sampler path.
pub(crate) fn unique_argmax(logits: &[f32]) -> Option<i32> {
    const LANES: usize = 16;
    if logits.is_empty() || logits.len() > i32::MAX as usize {
        return None;
    }
    let (chunks, tail) = logits.as_chunks::<LANES>();
    let mut peaks = [f32::NEG_INFINITY; LANES];
    let mut magnitudes = [0u32; LANES];
    for values in chunks {
        for lane in 0..LANES {
            let v = values[lane];
            peaks[lane] = v.max(peaks[lane]);
            // Positive IEEE 754 bit patterns sort infinities and all NaNs
            // above finite values, including NaNs ignored by f32::max.
            magnitudes[lane] = v.abs().to_bits().max(magnitudes[lane]);
        }
    }
    if magnitudes.iter().any(|&v| v >= f32::INFINITY.to_bits()) || !tail.iter().all(|v| v.is_finite()) {
        return None;
    }
    let best = peaks.into_iter().chain(tail.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
    let mut count = 0u32;
    let mut winner = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        let hit = u32::from(v == best);
        count += hit;
        winner |= (i as u32) * hit;
    }
    (count == 1).then_some(winner as i32)
}

#[test]
fn compact_answer_requires_a_unique_finite_winner() {
    assert_eq!(unique_argmax(&[-2., -2., -1.]), Some(2));
    assert_eq!(unique_argmax(&[0., -0., -1.]), None);
    assert_eq!(unique_argmax(&[f32::NAN, 1.]), None);
    assert_eq!(unique_argmax(&[]), None);
}

#[test]
fn fast_path_matches_a_scalar_scan_across_blocks_and_tails() {
    for len in 1..=97 {
        let mut row = vec![-9.0; len];
        for i in 0..len {
            row[i] = -3.0;
            assert_eq!(unique_argmax(&row), Some(i as i32));
            for j in [0, len - 1, (i + 1) % len, (i + 16) % len] {
                if i != j {
                    row[j] = -3.0;
                    assert_eq!(unique_argmax(&row), None);
                    row[j] = -9.0;
                }
            }
            for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                row[i] = bad;
                assert_eq!(unique_argmax(&row), None);
            }
            row[i] = -9.0;
        }
    }
}
