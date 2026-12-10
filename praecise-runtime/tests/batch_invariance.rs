//! A sequence's logits do not depend on what decodes beside it, for the batch
//! shapes the batch engine builds: a prompt decoded alone, in chunks that end
//! at fixed positions, and decode steps of one token for each of up to eight
//! sequences, each with a KV stream of its own.
//!
//! Needs `PRAECISE_TEST_KV_MODEL` (a small GGUF); `PRAECISE_TEST_GPU_LAYERS`
//! offloads layers. Ignored by default.
#![cfg(feature = "bundled-llama")]

mod common;

use std::num::NonZeroU32;

use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::token::LlamaToken;

const PROMPT: &str = "The lighthouse keeper climbed the spiral stairs each evening, counting every step \
                      and listening to the sea below as the lamp warmed and the harbour lights came on.";
const OTHERS: [&str; 7] = [
    "In the valley the river slowed, widened, and turned silver under a low winter sun.",
    "A surveyor walked the northern ridge twice a year to check the boundary stones.",
    "The council met on the first Tuesday of every month to hear petitions about roads.",
    "Most of the town's letters still went by the morning coach to the river crossing.",
    "In the market square the bakers opened before dawn and the fishmongers after them.",
    "Rain fell on the harbour through most of the autumn, and the ferries ran late.",
    "The archive kept its ledgers in long rows of oak shelves, labelled by year.",
];
const STEPS: usize = 40;

fn context(model: &LlamaModel) -> LlamaContext<'_> {
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(8 * 1024))
        .with_n_batch(2048)
        .with_n_ubatch(2048)
        .with_n_seq_max(8)
        .with_kv_unified(false);
    model
        .new_context(common::backend(), params)
        .expect("context")
}

/// Decode `items` (sequence, position, token, wants logits) in one batch; the
/// logits of the rows that asked for them, in order.
fn decode(ctx: &mut LlamaContext<'_>, items: &[(i32, usize, LlamaToken, bool)]) -> Vec<Vec<f32>> {
    let mut batch = LlamaBatch::new(items.len(), 8);
    for &(seq, pos, tok, out) in items {
        batch.add(tok, pos as i32, &[seq], out).unwrap();
    }
    ctx.decode(&mut batch).expect("decode");
    items
        .iter()
        .enumerate()
        .filter(|(_, it)| it.3)
        .map(|(i, _)| ctx.get_logits_ith(i as i32).to_vec())
        .collect()
}

fn argmax(v: &[f32]) -> LlamaToken {
    LlamaToken(
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32,
    )
}

/// Prefill each of `prompts` alone, sequence `s` in stream `s`, then decode
/// greedily in lockstep; the logits of sequence 0 at every step.
fn run(model: &LlamaModel, prompts: &[Vec<LlamaToken>]) -> Vec<Vec<f32>> {
    let mut ctx = context(model);
    let mut last = vec![];
    for (s, p) in prompts.iter().enumerate() {
        let items: Vec<_> = p
            .iter()
            .enumerate()
            .map(|(i, &t)| (s as i32, i, t, i + 1 == p.len()))
            .collect();
        last.push(decode(&mut ctx, &items).remove(0));
    }
    let mut pos: Vec<usize> = prompts.iter().map(Vec::len).collect();
    let mut out = vec![last[0].clone()];
    for _ in 0..STEPS {
        let step: Vec<_> = last
            .iter()
            .enumerate()
            .map(|(s, l)| (s as i32, pos[s], argmax(l), true))
            .collect();
        for p in &mut pos {
            *p += 1;
        }
        last = decode(&mut ctx, &step);
        out.push(last[0].clone());
    }
    out
}

#[test]
#[ignore = "needs a small GGUF: PRAECISE_TEST_KV_MODEL"]
fn logits_do_not_depend_on_what_decodes_beside() {
    let path = common::model_path();
    let model = LlamaModel::load_from_file(common::backend(), &path, &common::params())
        .expect("load model");
    let tokens = |text: &str| model.str_to_token(text, AddBos::Always).unwrap();
    let mut prompts = vec![tokens(PROMPT)];
    let alone = run(&model, &prompts);
    let mut failures = vec![];
    for (k, other) in OTHERS.iter().enumerate() {
        prompts.push(tokens(other));
        let beside = run(&model, &prompts);
        if let Some(step) = (0..alone.len()).find(|&i| alone[i] != beside[i]) {
            let diff = alone[step]
                .iter()
                .zip(&beside[step])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            failures.push(format!(
                "with {} others decoding beside: logits differ at step {step} (max {diff:e})",
                k + 1
            ));
        }
    }
    for f in &failures {
        eprintln!("{f}");
    }
    assert!(
        failures.is_empty(),
        "{} of {} groupings differ",
        failures.len(),
        OTHERS.len()
    );
}
