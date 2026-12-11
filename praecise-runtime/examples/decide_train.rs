//! Fine-tunes a `LoRA` adapter with Praecise Train so a model answers typed decisions in the exact
//! prompt `decide` builds, and exports the adapter as GGUF.
//!
//! ```text
//! cargo run --release -p praecise-runtime --features bundled-llama --example decide_train -- \
//!     <model.gguf> <train.json> <out_dir> [--steps N] [--batch N] [--lr F] [--rank N] [--alpha F]
//!     [--seed N] [--n-ctx N] [--threads N] [--gpu]
//! ```
//!
//! `train.json` has the format of `evals/decide/decide-eval-v1.json` (`items`, each with `kind`,
//! `state`, `instructions`, `options`, `answer`). Every step draws `batch` items with a seeded
//! generator, lists each item's options in a seeded random order, renders the same `ChatML` prompt
//! as `decide` (system prompt, state, question, lettered options) and trains the cross-entropy of
//! the one letter token that labels the right option; no other token counts in the loss. The run
//! writes `adapter.gguf`, `steps.jsonl` (loss and gradient norm per step) and `manifest.json`
//! (recipe, seed, sha256 of the model, the data and the adapter).
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss, clippy::cast_precision_loss)]

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::PathBuf;

use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::train::write_lora_gguf;
use praecise_runtime::decide::{user_prompt, DecideRequest, SYSTEM_PROMPT};
use praecise_runtime::{render_chatml_prompt, ChatMessage};
use praecise_train::engine::{init_lora_weights, EngineConfig, LoraTrainer, SftExample, StepBatch};
use praecise_train::hash::sha256;
use praecise_train::philox::Philox;
use praecise_train::recipe::{AdapterSpec, Objective, OptimizerSpec, Precision, Recipe};
use serde_json::{json, Value};

struct Args {
    model: PathBuf,
    data: PathBuf,
    out: PathBuf,
    steps: usize,
    batch: usize,
    lr: f32,
    rank: u32,
    alpha: f32,
    seed: u64,
    n_ctx: u32,
    threads: i32,
    gpu: bool,
}

fn args() -> Args {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 4, "usage: decide_train <model.gguf> <train.json> <out_dir> [flags]");
    let flag = |name: &str| a.iter().position(|x| x == name).map(|i| a[i + 1].clone());
    Args {
        model: a[1].clone().into(),
        data: a[2].clone().into(),
        out: a[3].clone().into(),
        steps: flag("--steps").map_or(600, |v| v.parse().unwrap()),
        batch: flag("--batch").map_or(8, |v| v.parse().unwrap()),
        lr: flag("--lr").map_or(2e-4, |v| v.parse().unwrap()),
        rank: flag("--rank").map_or(16, |v| v.parse().unwrap()),
        alpha: flag("--alpha").map_or(32.0, |v| v.parse().unwrap()),
        seed: flag("--seed").map_or(1211, |v| v.parse().unwrap()),
        n_ctx: flag("--n-ctx").map_or(512, |v| v.parse().unwrap()),
        threads: flag("--threads").map_or(8, |v| v.parse().unwrap()),
        gpu: a.iter().any(|x| x == "--gpu"),
    }
}

/// One training item rendered as token ids, with the index of the letter token.
struct Rendered {
    tokens: Vec<i32>,
}

fn question_json(x: &Value) -> Value {
    let kind = x["kind"].as_str().unwrap();
    let opts = x["options"].as_array().cloned().unwrap_or_default();
    match kind {
        "choice" => {
            let criteria: BTreeMap<String, Value> =
                opts.iter().map(|o| (o["key"].as_str().unwrap().to_string(), o["description"].clone())).collect();
            json!({"type":"choice","instructions":x["instructions"],"criteria":criteria})
        }
        "score" => {
            let levels: Vec<Value> = opts.iter().map(|o| o["description"].clone()).collect();
            json!({"type":"score","instructions":x["instructions"],"criteria":levels})
        }
        _ => json!({"type":"noul","instructions":x["instructions"]}),
    }
}

/// Index of the right option among the question's options as `decide` lists them.
fn truth(x: &Value, q: &praecise_runtime::decision_types::Question) -> usize {
    match x["kind"].as_str().unwrap() {
        "noul" => usize::from(x["answer"].as_bool().unwrap()),
        "score" => usize::try_from(x["answer"].as_u64().unwrap()).unwrap(),
        _ => q.options.iter().position(|o| Some(o.key.as_str()) == x["answer"].as_str()).expect("answer is an option"),
    }
}

/// A seeded permutation of `0..n` (Fisher-Yates on Philox words).
fn permutation(rng: &Philox, stream: u32, n: usize) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.word(stream, 1, i as u64) % (i as u32 + 1)) as usize;
        p.swap(i, j);
    }
    p
}

fn render(model: &LlamaModel, x: &Value, order_rng: &Philox, draw: u32, n_ctx: u32) -> Option<Rendered> {
    let req = json!({"model":"train","state":x["state"],"questions":{"q":question_json(x)}});
    let req = DecideRequest::parse(&req.to_string()).expect("request");
    let (state, qs) = req.prepared().expect("prepared");
    let q = &qs[0];
    let order = permutation(order_rng, draw, q.options.len());
    let right = truth(x, q);
    let pos = order.iter().position(|&i| i == right).unwrap();
    let letter = char::from(b'A' + pos as u8).to_string();
    let text = render_chatml_prompt(&[ChatMessage::new("system", SYSTEM_PROMPT), ChatMessage::new("user", user_prompt(&state, q, &order))]);
    let mut tokens: Vec<i32> = model.str_to_token(&text, AddBos::Always).unwrap().into_iter().map(|t| t.0).collect();
    let lt = model.str_to_token(&letter, AddBos::Never).unwrap();
    assert_eq!(lt.len(), 1, "letter {letter} is one token");
    tokens.push(lt[0].0);
    (tokens.len() <= n_ctx as usize).then_some(Rendered { tokens })
}

fn main() {
    let a = args();
    std::fs::create_dir_all(&a.out).unwrap();
    let data_bytes = std::fs::read(&a.data).expect("train file");
    let v: Value = serde_json::from_slice(&data_bytes).expect("json");
    let items = v["items"].as_array().expect("items").clone();

    let backend = LlamaBackend::init().unwrap();
    let mut mp = LlamaModelParams::default().with_use_extra_bufts(false);
    if a.gpu {
        mp = mp.with_n_gpu_layers(999);
    }
    let model = LlamaModel::load_from_file(&backend, &a.model, &mp).unwrap();
    let arch = model.meta_val_str("general.architecture").unwrap();

    let recipe = Recipe {
        objective: Objective::Sft,
        optimizer: OptimizerSpec::AdamW { lr: a.lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0 },
        adapter: Some(AdapterSpec {
            rank: a.rank,
            alpha: a.alpha,
            targets: vec!["attn_q.weight".into(), "attn_k.weight".into(), "attn_v.weight".into(), "attn_output.weight".into()],
        }),
        precision: Precision::F32,
        seq_len: a.n_ctx,
        batch: a.batch as u32,
        grad_clip: 1.0,
    };
    let spec = recipe.adapter.clone().unwrap();
    let init = a.out.join("init.gguf");
    write_lora_gguf(&init, &arch, spec.alpha, &init_lora_weights(&model, &spec, a.seed).unwrap()).unwrap();
    let config = EngineConfig { n_ctx: a.n_ctx, n_threads: a.threads, deterministic: None, pooling: None };
    let mut trainer = LoraTrainer::new(&backend, &model, &init, recipe.clone(), config).expect("trainer");

    let pick = Philox::new(a.seed);
    let orders = Philox::new(a.seed ^ 0x5eed);
    let mut log = std::fs::File::create(a.out.join("steps.jsonl")).unwrap();
    let mut skipped = 0usize;
    let started = std::time::Instant::now();
    for step in 0..a.steps {
        let mut batch = Vec::with_capacity(a.batch);
        let mut k = 0u64;
        while batch.len() < a.batch {
            let idx = (pick.word(step as u32, 0, k) as usize) % items.len();
            let draw = (step * a.batch + batch.len()) as u32;
            k += 1;
            match render(&model, &items[idx], &orders, draw, a.n_ctx) {
                Some(r) => {
                    let n = r.tokens.len();
                    let target_mask = (0..n).map(|i| i == n - 1).collect();
                    batch.push(SftExample { tokens: r.tokens, target_mask });
                }
                None => skipped += 1,
            }
        }
        let o = trainer.step(&StepBatch::Sft(batch)).expect("step");
        writeln!(log, "{}", json!({"step": step, "loss": o.loss, "grad_norm": o.grad_norm, "secs": started.elapsed().as_secs_f64()})).unwrap();
        if step % 25 == 0 {
            println!("step {step} loss {:.4} grad {:.3} {:.0}s", o.loss, o.grad_norm, started.elapsed().as_secs_f64());
        }
    }
    let adapter = a.out.join("adapter.gguf");
    let digest = trainer.export_lora(&adapter, &arch).unwrap();
    let manifest = json!({
        "base_model": a.model.file_name().unwrap().to_string_lossy(),
        "base_model_sha256": hex::encode(sha256(&std::fs::read(&a.model).unwrap()).0),
        "train_file_sha256": hex::encode(sha256(&data_bytes).0),
        "train_items": items.len(),
        "adapter_sha256": hex::encode(digest.0),
        "arch": arch,
        "steps": a.steps, "batch": a.batch, "lr": a.lr, "rank": a.rank, "alpha": a.alpha, "seed": a.seed,
        "n_ctx": a.n_ctx, "targets": spec.targets, "gpu": a.gpu, "skipped_too_long": skipped,
        "secs": started.elapsed().as_secs_f64(),
    });
    std::fs::write(a.out.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    println!("adapter {} sha256 {}", adapter.display(), hex::encode(digest.0));
}
