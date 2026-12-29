//! Reproducible, synchronous greedy decode sweep over a local GGUF.
//! See docs/frontier-acceleration.md for scope and interpretation.
use std::collections::BTreeMap;
use std::io::Read;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use llama_cpp_2::LlamaBackendDeviceType;
use llama_cpp_2::llama_backend::LlamaBackend;
use praecise_runtime::concurrency_sweep::{
    Attempt, LevelRun, LlmGate, Payload, Report, RunPin, SweepPlan, score_level,
};
use praecise_runtime::kv_migration::ModelFingerprint;
use praecise_runtime::llama_backend::{LlamaCppBackend, weight_files};
use praecise_runtime::model_backend::{BackendBudget, ModelBackend, ModelSpec, SampleParams};
use sha2::{Digest, Sha256};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const GREEDY: SampleParams = SampleParams {
    temperature: 0.0,
    top_p: 1.0,
    min_p: 0.0,
};

// Use actual block weights, not the set of devices registered by the driver.
// Attention and SSM names differ. Unknown storage fails closed.
fn placement(be: &LlamaCppBackend, gpu: bool) -> Result<(BTreeMap<String, usize>, String)> {
    let model = be.model();
    let mut observed = BTreeMap::new();
    let devices = llama_cpp_2::list_llama_ggml_backend_devices();
    let mut hardware = Vec::new();
    for i in 0..model.n_layer() {
        let device = [
            "attn_q",
            "attn_qkv",
            "attn_q_a",
            "ssm_in",
            "ffn_down",
            "ffn_down_exps",
            "attn_norm",
        ]
        .iter()
        .find_map(|name| model.tensor_device(&format!("blk.{i}.{name}.weight")));
        if let Some(name) = device {
            *observed.entry(name).or_insert(0) += 1;
        }
    }
    for name in observed.keys() {
        let device = devices
            .iter()
            .find(|d| d.name == *name)
            .ok_or("unknown weight device")?;
        let matches = if gpu {
            matches!(
                device.device_type,
                LlamaBackendDeviceType::Gpu | LlamaBackendDeviceType::IntegratedGpu
            )
        } else {
            device.device_type == LlamaBackendDeviceType::Cpu
        };
        if !matches {
            return Err(format!("unexpected block weight placement on {name}").into());
        }
        hardware.push(format!("{} {} {}", name, device.backend, device.description));
    }
    if observed.is_empty() {
        return Err("could not verify weight placement".into());
    }
    Ok((observed, hardware.join(", ")))
}

// Each slot starts with the same prompt and its own KV. Sampling each row
// completes asynchronous GPU work. Do not count prefill or its first token.
fn round(be: &mut LlamaCppBackend, prompt: &[i32], n: u32, steps: usize) -> Result<(Vec<Vec<i32>>, f64)> {
    let mut batch = Vec::new();
    let mut rng = 1;
    for seq in 0..n {
        be.prefill(seq, prompt, &AtomicBool::new(false))?;
        let first = be.sample(seq, &GREEDY, &mut rng);
        if be.is_stop(first) {
            return Err("prompt immediately produced a stop token".into());
        }
        batch.push((seq, first));
    }
    let mut rows = vec![Vec::with_capacity(steps + 1); n as usize];
    for (row, (_, first)) in rows.iter_mut().zip(&batch) {
        row.push(*first);
    }
    let start = Instant::now();
    for _ in 0..steps {
        be.decode(&batch)?;
        for (row, (seq, token)) in rows.iter_mut().zip(&mut batch) {
            *token = be.sample(*seq, &GREEDY, &mut rng);
            if be.is_stop(*token) {
                return Err("short generation, use a longer continuation prompt or fewer steps".into());
            }
            row.push(*token);
        }
    }
    Ok((rows, start.elapsed().as_secs_f64()))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, device, budget, slots, steps, threads, latency_ms, microbatch] = args.as_slice() else {
        return Err(
            "usage: decode_sweep MODEL.gguf cpu|gpu BUDGET_MiB MAX_SLOTS STEPS THREADS MAX_MS MICROBATCH < prompt.txt"
                .into(),
        );
    };
    let mut spec = ModelSpec::new(path);
    spec.accelerated = match device.as_str() {
        "gpu" => true,
        "cpu" => false,
        _ => return Err("expected cpu or gpu".into()),
    };
    spec.threads = threads.parse()?;
    spec.max_sequences = slots.parse()?;
    let steps: usize = steps.parse()?;
    let cap = std::num::NonZeroU32::new(microbatch.parse()?);
    let latency_ms: u32 = latency_ms.parse()?;
    if !spec.max_sequences.is_power_of_two()
        || spec.max_sequences > 64
        || !(1..=512).contains(&steps)
        || spec.threads > 1024
    {
        return Err("use 1,2,4,8,16,32 or 64 slots, 1..512 steps and 0..1024 threads".into());
    }
    spec.context_size = 1024;
    let budget = BackendBudget {
        resident_bytes: budget.parse::<u64>()?.checked_mul(1 << 20).ok_or("budget overflow")?,
        ..Default::default()
    };
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text)?;
    if text.trim().is_empty() {
        return Err("supply a raw continuation prompt on stdin".into());
    }
    let backend = Arc::new(LlamaBackend::init()?);
    let mut be = LlamaCppBackend::load_with_microbatch(backend, &spec, &budget, cap)?;
    let (observed, hardware) = placement(&be, spec.accelerated)?;
    let prompt = be.tokenize_plain(&text)?.ok_or("text tokenizer unavailable")?;
    if prompt.is_empty() || prompt.len() + steps > spec.context_size as usize {
        return Err("prompt and decode must fit in 1024 positions".into());
    }
    let mut weights = Vec::new();
    for file in weight_files(&spec.path)? {
        weights.push(hex::encode(ModelFingerprint::of_file(file)?.0));
    }
    let (reference, _) = round(&mut be, &prompt, 1, steps)?;
    let tokens = reference[0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let pin = RunPin::new()
        .with("model_digest", &weights.join(","))
        .with(
            "build",
            &hex::encode(ModelFingerprint::of_file(std::env::current_exe()?)?.0),
        )
        .with("hardware", &hardware)
        .with("architecture", &be.model().meta_val_str("general.architecture")?)
        .with("layers", &be.model().n_layer().to_string())
        .with("sampled_blocks_per_device", &serde_json::to_string(&observed)?)
        .with(
            "shape",
            &format!(
                "ctx=1024,slots={slots},prefill={},decode={steps},threads={threads},microbatch_cap={microbatch}",
                prompt.len()
            ),
        )
        .with("prompt_digest", &hex::encode(Sha256::digest(text.as_bytes())))
        .with("greedy_digest", &hex::encode(Sha256::digest(tokens)));
    let plan = SweepPlan {
        levels: (0..=spec.max_sequences.ilog2()).map(|i| 1 << i).collect(),
        requests_per_level: 3 * spec.max_sequences as usize,
        latency_budget_s: (latency_ms > 0).then_some(f64::from(latency_ms) / 1000.0),
        ..Default::default()
    };
    let mut levels = Vec::new();
    for &n in &plan.levels {
        round(&mut be, &prompt, n as u32, steps)?;
        let mut run = LevelRun {
            wall_s: 0.0,
            attempts: Vec::new(),
        };
        for _ in 0..plan.requests_per_level / n {
            let (rows, latency_s) = round(&mut be, &prompt, n as u32, steps)?;
            run.wall_s += latency_s;
            for row in rows {
                let error = (row != reference[0]).then(|| "greedy tokens differ from one slot".to_owned());
                run.attempts.push(Attempt {
                    latency_s,
                    units: steps as f64,
                    error,
                    payload: Payload::Tokens(row.into_iter().map(|t| t as u32).collect()),
                });
            }
        }
        levels.push(score_level(n, &run, &LlmGate::default()));
    }
    let mut report = Report::from_levels(&pin, &plan, levels);
    if report.chosen.is_some_and(|choice| {
        report
            .levels
            .iter()
            .any(|l| l.concurrency <= choice && l.valid != l.attempts)
    }) {
        report.chosen = None;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    if report.chosen.is_none() {
        return Err("no fully validated recommendation within the latency budget".into());
    }
    Ok(())
}
