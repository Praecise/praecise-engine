//! Run one layer-range stage of Ergo through the Rust API and write the hidden
//! state it produ    Ok(bytes.as_chunks::<4>().0.to_vec())es, so the stage equivalence experiment can be repeated
//! through `Ds4Stage` (compare the output with the full model's dump using
//! `ergo_stage_compare.py`).
//!
//! ```text
//! cargo run --release -p praecise-runtime --features ds4-cuda --example ds4_stage_check -- \
//!     MODEL.gguf --lo 10 --hi 11 (--in HIDDEN.f32 | --tokens IDS.i32) --out OUT.f32 \
//!     [--logits-out LOGITS.f32] [--vram-gib 60] [--cache-gib 8] [--ctx 512] [--pos0 0] [--cpu]
//! ```
//!
//! `--in` is raw little-endian f32 rows of 8192 (the dump of the hidden state
//! entering layer `lo`); `--tokens` is raw little-endian i32 token ids (first
//! stage only: the embedding is looked up first). The rows go through the
//! stage in chunks of at most `max_tokens`. On a last stage the logits of the
//! last row are printed as `stage topK id ID logit L` and optionally written.

use std::path::PathBuf;

use praecise_runtime::ds4::native::{Ds4Stage, OpenOptions};
use praecise_runtime::ds4::plan::GIB;
use praecise_runtime::ds4::{HIDDEN, MemoryPlan, StageRunner};

fn main() {
    if let Err(e) = run() {
        eprintln!("ds4_stage_check: {e}");
        std::process::exit(1);
    }
}

fn read_words(path: &str) -> Result<Vec<[u8; 4]>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(format!("{path}: not a non-empty array of 4-byte values").into());
    }
    Ok(bytes.as_chunks::<4>().0.to_vec())
}

fn write_f32(path: &str, values: &[f32]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend(v.to_le_bytes());
    }
    std::fs::write(path, bytes)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: ds4_stage_check MODEL.gguf --lo N --hi N (--in HIDDEN.f32 | --tokens IDS.i32) --out OUT.f32 [--logits-out F] [--vram-gib N] [--cache-gib N] [--ctx N] [--pos0 N] [--cpu]";
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or(usage)?);
    let (mut lo, mut hi) = (None, None);
    let (mut input, mut tokens, mut out, mut logits_out) = (None, None, None, None);
    let (mut vram, mut cache, mut ctx, mut pos0, mut cpu) = (60u64, 8u64, 512u32, 0u32, false);
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--lo" => lo = Some(value("--lo")?.parse::<u32>()?),
            "--hi" => hi = Some(value("--hi")?.parse::<u32>()?),
            "--in" => input = Some(value("--in")?),
            "--tokens" => tokens = Some(value("--tokens")?),
            "--out" => out = Some(value("--out")?),
            "--logits-out" => logits_out = Some(value("--logits-out")?),
            "--vram-gib" => vram = value("--vram-gib")?.parse()?,
            "--cache-gib" => cache = value("--cache-gib")?.parse()?,
            "--ctx" => ctx = value("--ctx")?.parse()?,
            "--pos0" => pos0 = value("--pos0")?.parse()?,
            "--cpu" => cpu = true,
            other => return Err(format!("unknown argument {other}\n{usage}").into()),
        }
    }
    let (lo, hi, out) = (
        lo.ok_or("--lo is required")?,
        hi.ok_or("--hi is required")?,
        out.ok_or("--out is required")?,
    );
    if input.is_some() == tokens.is_some() {
        return Err("give exactly one of --in and --tokens".into());
    }
    let memory = MemoryPlan {
        gpu_vram_bytes: vram * GIB,
        cache_bytes: cache * GIB,
    };
    let mut options = OpenOptions::new(memory);
    options.context_size = ctx;
    if cpu {
        options.use_cpu();
    }
    let t = std::time::Instant::now();
    let mut stage = Ds4Stage::open_with(&model, lo, hi, &options)?;
    let info = stage.info();
    eprintln!(
        "OK layers {}..{} of {} hidden {} max_tokens {} embedding {} head {} (opened in {:.1} s, backend {})",
        info.lo,
        info.hi,
        info.n_layer,
        info.hidden,
        info.max_tokens,
        info.has_embedding,
        info.has_head,
        t.elapsed().as_secs_f64(),
        options.backend_name()
    );

    let hidden: Vec<f32> = if let Some(path) = &tokens {
        let ids: Vec<i32> = read_words(path)?
            .into_iter()
            .map(i32::from_le_bytes)
            .collect();
        eprintln!("embedding {} tokens", ids.len());
        stage.embed(&ids)?
    } else {
        let path = input.as_deref().unwrap_or_default();
        read_words(path)?
            .into_iter()
            .map(f32::from_le_bytes)
            .collect()
    };
    if !hidden.len().is_multiple_of(HIDDEN) {
        return Err(format!("{} floats are not whole rows of {HIDDEN}", hidden.len()).into());
    }
    let rows = hidden.len() / HIDDEN;
    let chunk = info.max_tokens as usize;
    let mut result = Vec::with_capacity(hidden.len());
    let t = std::time::Instant::now();
    let mut pos = pos0;
    for part in hidden.chunks(chunk * HIDDEN) {
        result.extend(stage.forward(pos, part)?);
        pos += u32::try_from(part.len() / HIDDEN)?;
    }
    eprintln!(
        "{rows} rows through layers {lo}..{hi} in {:.2} s",
        t.elapsed().as_secs_f64()
    );
    write_f32(&out, &result)?;
    eprintln!("wrote {out} ({} floats)", result.len());

    if info.has_head {
        let logits = stage.logits(&result[result.len() - HIDDEN..])?;
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        for (k, &id) in order.iter().take(5).enumerate() {
            println!("stage top{} id {id} logit {:.6}", k + 1, logits[id]);
        }
        if let Some(path) = logits_out {
            write_f32(&path, &logits)?;
        }
    }
    Ok(())
}
