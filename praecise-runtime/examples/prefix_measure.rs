//! Measures the persistent prefix store on a real GGUF.
//!
//! ```text
//! cargo run --release -p praecise-runtime --features cuda --example prefix_measure -- \
//!     <model.gguf> <text.txt> <out.json> --digest <sha256 hex of model.gguf> --dir <store dir> \
//!     [--sizes 2000,20000] [--gen 32] [--ctx 24576] [--threads N] [--cpu]
//! ```
//!
//! For each prefix size N: the first N tokens of the text plus a short question are prefilled
//! cold (no store) and greedily continued; the same prompt is then run through
//! `prefill_cached` (a miss that saves the prefix), through a freshly opened store (a hit that
//! restores it), and a second question over the same prefix is run cold and restored. It
//! reports prefill seconds, blob size, whether the logits after prefill and the generated
//! tokens are identical, and the largest logit difference.
#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use praecise_runtime::kv_migration::ModelFingerprint;
use praecise_runtime::llama_backend::LlamaCppBackend;
use praecise_runtime::model_backend::{BackendBudget, ModelBackend, ModelSpec, SampleParams};
use praecise_runtime::prefix_cache::Namespace;
use praecise_runtime::prefix_store::{prefill_cached, PrefixBudget, PrefixStore};
use serde_json::{json, Value};

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn digest32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

/// Size of the logit vector: the first token id the backend refuses.
fn vocab_size(be: &mut LlamaCppBackend) -> usize {
    let (mut lo, mut hi) = (1usize, 1usize << 20);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if be.token_logits(0, &[i32::try_from(mid).unwrap()]).is_err() {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn logits(be: &mut LlamaCppBackend, n: usize) -> Vec<f32> {
    let ids: Vec<i32> = (0..n as i32).collect();
    be.token_logits(0, &ids).expect("logits").expect("some")
}

fn generate(be: &mut LlamaCppBackend, n: usize) -> Vec<i32> {
    let params = SampleParams { temperature: 0.0, top_p: 1.0, min_p: 0.0 };
    let mut rng = 1u64;
    let mut out = Vec::new();
    for _ in 0..n {
        let t = be.sample(0, &params, &mut rng);
        out.push(t);
        if be.is_stop(t) {
            break;
        }
        be.decode(&[(0, t)]).expect("decode");
    }
    out
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: prefix_measure <model.gguf> <text.txt> <out.json> --digest HEX --dir DIR [--sizes 2000,20000] [--gen 32] [--ctx N] [--threads N] [--cpu]");
        std::process::exit(2);
    }
    let (model, text_path, out_path) = (&args[1], &args[2], &args[3]);
    let digest = digest32(flag(&args, "--digest").expect("--digest"));
    let dir = flag(&args, "--dir").expect("--dir");
    let sizes: Vec<usize> =
        flag(&args, "--sizes").unwrap_or("2000,20000").split(',').map(|s| s.parse().expect("size")).collect();
    let n_gen: usize = flag(&args, "--gen").map_or(32, |v| v.parse().unwrap());
    let ctx: u32 = flag(&args, "--ctx").map_or(24576, |v| v.parse().unwrap());

    let mut spec = ModelSpec::new(model);
    spec.max_sequences = 2;
    spec.context_size = ctx;
    spec.accelerated = !args.iter().any(|a| a == "--cpu");
    spec.threads = flag(&args, "--threads").map_or(8, |v| v.parse().unwrap());
    let needs = LlamaCppBackend::needs(&spec).expect("needs");
    let budget = BackendBudget {
        resident_bytes: needs.resident_bytes,
        kv_bytes: needs.kv_bytes,
        headroom_bytes: needs.headroom_bytes,
        expert_cache_bytes: 0,
    };
    let t = Instant::now();
    let mut be = LlamaCppBackend::load(&spec, &budget)
        .expect("load")
        .with_prefix_support(ModelFingerprint::from_digest(digest), 1);
    let load_secs = t.elapsed().as_secs_f64();

    let text = std::fs::read_to_string(text_path).expect("text");
    let mut base = be.tokenize_plain(&text).expect("tokenize").expect("tokens");
    let need = sizes.iter().copied().max().unwrap_or(0);
    while base.len() < need {
        let again = base.clone();
        base.extend(again);
    }
    let q1 = be.tokenize_plain("\n\nIn one sentence, what is the text above about?\n").unwrap().unwrap();
    let q2 = be.tokenize_plain("\n\nList three terms that appear in the text above.\n").unwrap().unwrap();
    let cancel = AtomicBool::new(false);
    let scope = Namespace::default();

    // warm-up: first CUDA graph / kernel use should not be charged to the first measurement
    be.prefill(0, &base[..256.min(base.len())], &cancel).expect("warm-up");
    let nv = vocab_size(&mut be);

    let mut results = Vec::new();
    for &n in &sizes {
        let mut p1: Vec<i32> = base[..n].to_vec();
        p1.extend(&q1);
        let mut p2: Vec<i32> = base[..n].to_vec();
        p2.extend(&q2);
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let pb = PrefixBudget { disk_bytes: 40 << 30, max_entry_bytes: 16 << 30 };

        // cold, no store
        let t = Instant::now();
        be.prefill(0, &p1, &cancel).expect("cold prefill");
        let cold_secs = t.elapsed().as_secs_f64();
        let cold_logits = logits(&mut be, nv);
        let cold_gen = generate(&mut be, n_gen);
        let t = Instant::now();
        be.prefill(0, &p2, &cancel).expect("cold prefill 2");
        let cold2_secs = t.elapsed().as_secs_f64();
        let cold2_logits = logits(&mut be, nv);
        let cold2_gen = generate(&mut be, n_gen);

        // control: no store, but the same split as a restore (prefix block, then the rest)
        let m = (n.min(p1.len() - 1) / 256) * 256;
        let t = Instant::now();
        be.prefill(0, &p1[..m], &cancel).expect("split prefix");
        be.prefill_suffix(0, &p1[m..], &cancel).expect("split suffix");
        let split_secs = t.elapsed().as_secs_f64();
        let split_logits = logits(&mut be, nv);
        let split_gen = generate(&mut be, n_gen);
        be.prefill(0, &p2[..m], &cancel).expect("split prefix 2");
        be.prefill_suffix(0, &p2[m..], &cancel).expect("split suffix 2");
        let split2_logits = logits(&mut be, nv);
        let split2_gen = generate(&mut be, n_gen);

        // store miss: prefill that saves the prefix
        let mut store = PrefixStore::open(dir, pb).expect("open");
        let t = Instant::now();
        let miss = prefill_cached(&mut store, &mut be, 0, &scope, &p1, Some(n), &cancel).expect("miss");
        let miss_secs = t.elapsed().as_secs_f64();
        let miss_logits = logits(&mut be, nv);
        let miss_gen = generate(&mut be, n_gen);
        let blob_bytes: u64 = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.metadata().map_or(0, |m| m.len()))
            .sum();
        let entries = store.len();
        drop(store);

        // store hit through a freshly opened store (reads the files back from disk)
        let mut store = PrefixStore::open(dir, pb).expect("reopen");
        let t = Instant::now();
        let hit = prefill_cached(&mut store, &mut be, 0, &scope, &p1, Some(n), &cancel).expect("hit");
        let hit_secs = t.elapsed().as_secs_f64();
        let hit_logits = logits(&mut be, nv);
        let hit_gen = generate(&mut be, n_gen);

        // same prefix, another question
        let t = Instant::now();
        let hit2 = prefill_cached(&mut store, &mut be, 0, &scope, &p2, Some(n), &cancel).expect("hit2");
        let hit2_secs = t.elapsed().as_secs_f64();
        let hit2_logits = logits(&mut be, nv);
        let hit2_gen = generate(&mut be, n_gen);

        let text_of = |ids: &[i32], be: &LlamaCppBackend| {
            let bytes: Vec<u8> = ids.iter().flat_map(|&t| be.token_bytes(t)).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        results.push(json!({
            "prefix_tokens": n, "prompt_tokens": p1.len(),
            "cold_prefill_s": cold_secs, "cold_tok_per_s": p1.len() as f64 / cold_secs,
            "miss_prefill_with_saves_s": miss_secs, "miss_restored": miss.restored, "miss_saved_at": miss.saved,
            "store_entries": entries, "store_bytes": blob_bytes,
            "hit_prefill_s": hit_secs, "hit_restored": hit.restored,
            "speedup_hit_vs_cold": cold_secs / hit_secs,
            "split_cold_prefill_s": split_secs, "split_at": m,
            "hit_logits_bit_identical_to_split_cold": hit_logits == split_logits, "hit_generation_identical_to_split_cold": hit_gen == split_gen,
            "question2_logits_bit_identical_to_split_cold": hit2_logits == split2_logits, "question2_generation_identical_to_split_cold": hit2_gen == split2_gen,
            "split_cold_vs_whole_cold_logits_max_abs_diff": max_diff(&split_logits, &cold_logits), "split_cold_generation_identical_to_whole_cold": split_gen == cold_gen,
            "hit_logits_bit_identical": hit_logits == cold_logits, "hit_logits_max_abs_diff": max_diff(&hit_logits, &cold_logits),
            "miss_logits_bit_identical": miss_logits == cold_logits,
            "hit_generation_identical": hit_gen == cold_gen, "miss_generation_identical": miss_gen == cold_gen,
            "question2_cold_prefill_s": cold2_secs, "question2_hit_prefill_s": hit2_secs, "question2_restored": hit2.restored,
            "question2_logits_bit_identical": hit2_logits == cold2_logits, "question2_logits_max_abs_diff": max_diff(&hit2_logits, &cold2_logits),
            "question2_generation_identical": hit2_gen == cold2_gen,
            "cold_generation_text": text_of(&cold_gen, &be), "question2_generation_text": text_of(&cold2_gen, &be),
        }));
        let _ = std::fs::remove_dir_all(dir);
    }
    let out: Value = json!({"model_file": model, "digest": flag(&args, "--digest"), "context": ctx, "vocab": nv, "load_seconds": load_secs,
        "gpu": spec.accelerated, "threads": spec.threads, "block_tokens": 256, "results": results});
    std::fs::write(out_path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
