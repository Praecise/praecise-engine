//! Trains and measures a retrieval embedding with Praecise Train.
//!
//! ```text
//! retrieval_model train <model.gguf> <pairs.json> <out_dir> [--steps N] [--batch N] [--lr F] [--rank N]
//!     [--alpha F] [--temp F] [--seed N] [--n-ctx N] [--threads N] [--gpu]
//! retrieval_model eval <model.gguf> <corpus.jsonl> <eval.json> <out.json> [--style qwen|bge]
//!     [--lora adapter.gguf] [--n-ctx N] [--threads N] [--gpu]
//! ```
//!
//! `train` runs `LoRA` with the `InfoNce` objective (in-batch negatives) on query and passage pairs and
//! writes `adapter.gguf`, `steps.jsonl` and `manifest.json`. `eval` embeds every corpus passage and every
//! query, ranks the corpus by cosine similarity and reports nDCG@10, Recall@5 and MRR@10 per query and on
//! average. Inputs are formatted as each model's own card says: `qwen` (an instruction line before the
//! query, the end-of-text token after every input, last-token pooling) or `bge` (a query prefix, the
//! model's own pooling). Inputs longer than `n_ctx` tokens are cut to it.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap, clippy::cast_sign_loss, clippy::cast_precision_loss)]

use std::io::Write as _;
use std::num::NonZeroU32;
use std::path::PathBuf;

use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::train::write_lora_gguf;
use praecise_train::engine::{init_lora_weights, ContrastivePair, EngineConfig, LoraTrainer, StepBatch};
use praecise_train::hash::sha256;
use praecise_train::philox::Philox;
use praecise_train::recipe::{AdapterSpec, Objective, OptimizerSpec, Precision, Recipe};
use serde_json::{json, Value};

const QWEN_TASK: &str = "Instruct: Given a question about Praecise products, services or documentation, retrieve the passage that answers it\nQuery:";
const BGE_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

fn flag(a: &[String], name: &str) -> Option<String> {
    a.iter().position(|x| x == name).map(|i| a[i + 1].clone())
}

#[derive(Clone, Copy, PartialEq)]
enum Style {
    Qwen,
    Bge,
}

fn tokens(model: &LlamaModel, style: Style, text: &str, query: bool, n_ctx: usize) -> Vec<i32> {
    let text = match (style, query) {
        (Style::Qwen, true) => format!("{QWEN_TASK}{text}"),
        (Style::Bge, true) => format!("{BGE_PREFIX}{text}"),
        _ => text.to_string(),
    };
    let add_bos = if style == Style::Bge { AddBos::Always } else { AddBos::Never };
    let mut t: Vec<i32> = model.str_to_token(&text, add_bos).unwrap().into_iter().map(|t| t.0).collect();
    if style == Style::Qwen {
        t.truncate(n_ctx - 1);
        t.push(model.token_eos().0);
    } else {
        t.truncate(n_ctx);
    }
    t
}

fn load(backend: &LlamaBackend, path: &str, gpu: bool) -> LlamaModel {
    let mut mp = LlamaModelParams::default().with_use_extra_bufts(false);
    if gpu {
        mp = mp.with_n_gpu_layers(999);
    }
    LlamaModel::load_from_file(backend, path, &mp).unwrap()
}

fn train(a: &[String]) {
    let (model_path, pairs_path, out) = (&a[2], &a[3], PathBuf::from(&a[4]));
    let steps: usize = flag(a, "--steps").map_or(300, |v| v.parse().unwrap());
    let batch: usize = flag(a, "--batch").map_or(16, |v| v.parse().unwrap());
    let lr: f32 = flag(a, "--lr").map_or(1e-4, |v| v.parse().unwrap());
    let rank: u32 = flag(a, "--rank").map_or(16, |v| v.parse().unwrap());
    let alpha: f32 = flag(a, "--alpha").map_or(32.0, |v| v.parse().unwrap());
    let temp: f64 = flag(a, "--temp").map_or(0.05, |v| v.parse().unwrap());
    let seed: u64 = flag(a, "--seed").map_or(1211, |v| v.parse().unwrap());
    let n_ctx: u32 = flag(a, "--n-ctx").map_or(384, |v| v.parse().unwrap());
    let threads: i32 = flag(a, "--threads").map_or(8, |v| v.parse().unwrap());
    let gpu = a.iter().any(|x| x == "--gpu");
    std::fs::create_dir_all(&out).unwrap();
    let data = std::fs::read(pairs_path).unwrap();
    let v: Value = serde_json::from_slice(&data).unwrap();
    let pairs = v["pairs"].as_array().unwrap().clone();

    let backend = LlamaBackend::init().unwrap();
    let model = load(&backend, model_path, gpu);
    let arch = model.meta_val_str("general.architecture").unwrap();
    let recipe = Recipe {
        objective: Objective::InfoNce { temperature: temp },
        optimizer: OptimizerSpec::AdamW { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.0 },
        adapter: Some(AdapterSpec {
            rank,
            alpha,
            targets: vec!["attn_q.weight".into(), "attn_k.weight".into(), "attn_v.weight".into(), "attn_output.weight".into()],
        }),
        precision: Precision::F32,
        seq_len: n_ctx,
        batch: batch as u32,
        grad_clip: 1.0,
    };
    let spec = recipe.adapter.clone().unwrap();
    let init = out.join("init.gguf");
    write_lora_gguf(&init, &arch, spec.alpha, &init_lora_weights(&model, &spec, seed).unwrap()).unwrap();
    let config = EngineConfig { n_ctx, n_threads: threads, deterministic: None, pooling: Some(LlamaPoolingType::Last) };
    let mut trainer = LoraTrainer::new(&backend, &model, &init, recipe, config).expect("trainer");
    let rng = Philox::new(seed);
    let mut log = std::fs::File::create(out.join("steps.jsonl")).unwrap();
    let started = std::time::Instant::now();
    for step in 0..steps {
        let mut seen = std::collections::HashSet::new();
        let mut b = Vec::with_capacity(batch);
        let mut k = 0u64;
        while b.len() < batch {
            let i = rng.word(step as u32, 0, k) as usize % pairs.len();
            k += 1;
            if !seen.insert(i) {
                continue;
            }
            let p = &pairs[i];
            b.push(ContrastivePair {
                query: tokens(&model, Style::Qwen, p["query"].as_str().unwrap(), true, n_ctx as usize),
                positive: tokens(&model, Style::Qwen, p["positive"].as_str().unwrap(), false, n_ctx as usize),
            });
        }
        let o = trainer.step(&StepBatch::Contrastive(b)).expect("step");
        writeln!(log, "{}", json!({"step": step, "loss": o.loss, "grad_norm": o.grad_norm, "secs": started.elapsed().as_secs_f64()})).unwrap();
        if step % 20 == 0 {
            println!("step {step} loss {:.4} grad {:.3} {:.0}s", o.loss, o.grad_norm, started.elapsed().as_secs_f64());
        }
    }
    let adapter = out.join("adapter.gguf");
    let digest = trainer.export_lora(&adapter, &arch).unwrap();
    let manifest = json!({
        "base_model": model_path, "base_model_sha256": hex::encode(sha256(&std::fs::read(model_path).unwrap()).0),
        "pairs_sha256": hex::encode(sha256(&data).0), "pairs": pairs.len(), "adapter_sha256": hex::encode(digest.0),
        "steps": steps, "batch": batch, "lr": lr, "rank": rank, "alpha": alpha, "temperature": temp, "seed": seed,
        "n_ctx": n_ctx, "targets": spec.targets, "gpu": gpu, "secs": started.elapsed().as_secs_f64(),
    });
    std::fs::write(out.join("manifest.json"), serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    println!("adapter sha256 {}", hex::encode(digest.0));
}

fn eval(a: &[String]) {
    let (model_path, corpus_path, eval_path, out_path) = (&a[2], &a[3], &a[4], &a[5]);
    let style = match flag(a, "--style").as_deref() {
        Some("bge") => Style::Bge,
        _ => Style::Qwen,
    };
    let n_ctx: u32 = flag(a, "--n-ctx").map_or(512, |v| v.parse().unwrap());
    let threads: i32 = flag(a, "--threads").map_or(8, |v| v.parse().unwrap());
    let gpu = a.iter().any(|x| x == "--gpu");
    let lora = flag(a, "--lora");
    let backend = LlamaBackend::init().unwrap();
    let model = load(&backend, model_path, gpu);
    let pooling = if style == Style::Qwen { LlamaPoolingType::Last } else { LlamaPoolingType::Unspecified };
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(n_ctx)
        .with_n_ubatch(n_ctx)
        .with_n_seq_max(1)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_embeddings(true)
        .with_pooling_type(pooling);
    let mut ctx = model.new_context(&backend, params).unwrap();
    let mut adapter = lora.as_ref().map(|p| model.lora_adapter_init(p).unwrap());
    if let Some(ad) = adapter.as_mut() {
        ctx.lora_adapter_set(ad, 1.0).unwrap();
    }
    let mut embed = |toks: &[i32]| -> Vec<f32> {
        ctx.clear_kv_cache();
        let mut b = LlamaBatch::new(toks.len(), 1);
        for (i, &t) in toks.iter().enumerate() {
            b.add(LlamaToken(t), i as i32, &[0], i == toks.len() - 1).unwrap();
        }
        ctx.decode(&mut b).unwrap();
        let v = ctx.embeddings_seq_ith(0).unwrap();
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        v.iter().map(|x| x / n).collect()
    };
    let corpus: Vec<Value> = std::fs::read_to_string(corpus_path).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let started = std::time::Instant::now();
    let docs: Vec<Vec<f32>> = corpus.iter().map(|p| embed(&tokens(&model, style, p["text"].as_str().unwrap(), false, n_ctx as usize))).collect();
    let ev: Value = serde_json::from_str(&std::fs::read_to_string(eval_path).unwrap()).unwrap();
    let mut per = Vec::new();
    let (mut s_ndcg, mut s_r5, mut s_mrr) = (0.0, 0.0, 0.0);
    let queries = ev["queries"].as_array().unwrap();
    for q in queries {
        let qv = embed(&tokens(&model, style, q["query"].as_str().unwrap(), true, n_ctx as usize));
        let rel: Vec<&str> = q["relevant"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        let mut scored: Vec<(f32, usize)> = docs.iter().enumerate().map(|(i, d)| (d.iter().zip(&qv).map(|(a, b)| a * b).sum(), i)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let ranks: Vec<usize> = scored.iter().enumerate().filter(|(_, (_, i))| rel.contains(&corpus[*i]["id"].as_str().unwrap())).map(|(r, _)| r).collect();
        let dcg: f64 = ranks.iter().filter(|&&r| r < 10).map(|&r| 1.0 / ((r + 2) as f64).log2()).sum();
        let idcg: f64 = (0..rel.len().min(10)).map(|r| 1.0 / ((r + 2) as f64).log2()).sum();
        let ndcg = dcg / idcg;
        let r5 = ranks.iter().filter(|&&r| r < 5).count() as f64 / rel.len() as f64;
        let mrr = ranks.iter().min().filter(|&&r| r < 10).map_or(0.0, |&r| 1.0 / (r + 1) as f64);
        s_ndcg += ndcg;
        s_r5 += r5;
        s_mrr += mrr;
        per.push(json!({"qid": q["qid"], "ndcg10": ndcg, "recall5": r5, "mrr10": mrr, "first_rank": ranks.iter().min()}));
    }
    let n = queries.len() as f64;
    let out = json!({
        "model": model_path, "model_sha256": hex::encode(sha256(&std::fs::read(model_path).unwrap()).0), "style": if style == Style::Qwen {"qwen"} else {"bge"},
        "lora": lora, "corpus": corpus.len(), "queries": queries.len(), "n_ctx": n_ctx, "gpu": gpu,
        "ndcg10": s_ndcg / n, "recall5": s_r5 / n, "mrr10": s_mrr / n, "secs": started.elapsed().as_secs_f64(), "per_query": per,
    });
    std::fs::write(out_path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    println!("ndcg@10 {:.4} recall@5 {:.4} mrr@10 {:.4}", s_ndcg / n, s_r5 / n, s_mrr / n);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("train") => train(&a),
        Some("eval") => eval(&a),
        _ => eprintln!("usage: retrieval_model train|eval ..."),
    }
}
