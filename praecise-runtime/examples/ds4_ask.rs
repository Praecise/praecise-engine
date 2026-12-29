//! Ask a ds4 model one question through the engine and print the reply and
//! the measured speeds.
//!
//! ```text
//! cargo run --release -p praecise-runtime --features ds4-cuda --example ds4_ask -- \
//!     MODEL.gguf --budget-gib 80 [--ctx 8192] [--max-tokens 64] [--prompt TEXT] [--cpu]
//! ```
//!
//! The reply goes to stdout; the probe result, the memory plan and the speeds
//! go to stderr. Greedy (temperature 0).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use praecise_runtime::ds4::native::{OpenOptions, open};
use praecise_runtime::ds4::plan::GIB;
use praecise_host::BudgetManager;
use praecise_runtime::ds4::{Ds4Request, MemoryPlan, ds4_needs, probe_file};

fn main() {
    if let Err(e) = run() {
        eprintln!("ds4_ask: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().ok_or("usage: ds4_ask MODEL.gguf --budget-gib N [--ctx N] [--max-tokens N] [--prompt TEXT] [--cpu]")?);
    let mut budget_gib = 80u64;
    let mut ctx = 8192u32;
    let mut max_tokens = 64u32;
    let mut prompt = String::from("What is the capital of Portugal? Answer in one sentence.");
    let mut cpu = false;
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--budget-gib" => budget_gib = value("--budget-gib")?.parse()?,
            "--ctx" => ctx = value("--ctx")?.parse()?,
            "--max-tokens" => max_tokens = value("--max-tokens")?.parse()?,
            "--prompt" => prompt = value("--prompt")?,
            "--cpu" => cpu = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let probe = probe_file(&model)?;
    eprintln!("probe: layout {:?}, backend {}", probe.layout(), probe.backend());
    let granted = BudgetManager::new(budget_gib * GIB).grant("ds4", &ds4_needs(None), None)?;
    let memory = MemoryPlan::from(&granted);
    eprintln!(
        "plan: resident (gpu-vram) {:.1} GiB, expert cache {:.1} GiB",
        memory.gpu_vram_bytes as f64 / GIB as f64,
        memory.cache_bytes as f64 / GIB as f64
    );
    let mut options = OpenOptions::new(memory);
    options.context_size = ctx;
    if cpu {
        options.use_cpu();
    }
    let t = Instant::now();
    let engine = open(&model, &options)?;
    eprintln!("loaded in {:.1} s (backend {})", t.elapsed().as_secs_f64(), options.backend_name());
    let request = Ds4Request { prompt, max_tokens, temperature: 0.0, ..Ds4Request::default() };
    let out = engine.generate(&request, &AtomicBool::new(false), |piece| {
        print!("{piece}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    })?;
    println!();
    eprintln!(
        "prompt_tokens={} completion_tokens={} finish={:?} prefill_tok_s={:.2} decode_tok_s={:.2}",
        out.prompt_tokens,
        out.completion_tokens,
        out.finish,
        out.prefill_tokens_per_second(),
        out.decode_tokens_per_second()
    );
    Ok(())
}
