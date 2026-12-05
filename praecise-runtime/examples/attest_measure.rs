//! Records, replay-verifies and tampers with a stage attestation on a real GGUF.
//!
//! ```text
//! cargo run --release -p praecise-runtime --features cuda --example attest_measure -- \
//!     <model.gguf> <text.txt> <out.json> --digest <sha256 hex of model.gguf> --hw "<hardware string>" \
//!     [--prompt-tokens 200] [--gen 24] [--ctx 4096] [--rate-ppm 250000] [--threads N] [--cpu]
//! ```
//!
//! The whole network is one stage (layers 0 to n-1). A "step" is one call of the stage: step 0
//! runs the prompt at position 0, step k runs the one token chosen after step k-1. The stage
//! output is the full logit vector of the last input token. Every step gets a
//! `StageAttestation`; the steps are chained; a second pass replays each step through
//! `verify_stage` against the claimed output; then records are tampered with and the verifier
//! is run again.
#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use praecise_runtime::attestation::{
    chain_digest, hash_tensor, verify_stage, ComparePolicy, DeterminismMode, Digest32, ExecutionEnv,
    SpotCheckSampler, StageAttestation, VerifyOutcome,
};
use praecise_runtime::ds4::{Ds4Error, Result as StageResult, StageInfo, StageRunner};
use praecise_runtime::llama_backend::LlamaCppBackend;
use praecise_runtime::model_backend::{BackendBudget, LayerRange, ModelBackend, ModelSpec, SampleParams};
use serde_json::{json, Value};

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn digest32(hex: &str) -> Digest32 {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex");
    }
    Digest32(out)
}

/// `<arch>.block_count` from the GGUF header.
fn block_count(path: &str) -> u32 {
    use std::io::Read;
    let mut head = vec![0u8; 16 << 20];
    let n = std::fs::File::open(path).unwrap().read(&mut head).unwrap();
    let key = b".block_count";
    let at = head[..n].windows(key.len()).position(|w| w == key).expect("block_count key");
    let v = at + key.len();
    let ty = u32::from_le_bytes(head[v..v + 4].try_into().unwrap());
    assert_eq!(ty, 4, "block_count is not a u32");
    u32::from_le_bytes(head[v + 4..v + 8].try_into().unwrap())
}

struct WholeModel {
    be: LlamaCppBackend,
    info: StageInfo,
    /// Tokens of the recorded generation, so a replay of a single step can rebuild the context.
    transcript: Vec<i32>,
    cancel: AtomicBool,
}

impl WholeModel {
    fn all_logits(&mut self) -> Vec<f32> {
        let ids: Vec<i32> = (0..self.info.vocab as i32).collect();
        self.be.token_logits(0, &ids).expect("logits").expect("some")
    }
}

impl StageRunner for WholeModel {
    fn info(&self) -> StageInfo {
        self.info.clone()
    }
    fn embed(&mut self, _tokens: &[i32]) -> StageResult<Vec<f32>> {
        Err(Ds4Error::Stage("whole-model stage: no separate embedding".into()))
    }
    fn forward(&mut self, pos0: u32, input: &[f32]) -> StageResult<Vec<f32>> {
        let tokens: Vec<i32> = input.iter().map(|&t| t as i32).collect();
        let pos0 = pos0 as usize;
        let ex = |e: String| Ds4Error::Stage(e);
        // Record and replay take the same path: the context before pos0 is rebuilt from the
        // transcript with one prefill, then the step's tokens run on top of it.
        if pos0 == 0 {
            self.be.prefill(0, &tokens, &self.cancel).map_err(|e| ex(e.to_string()))?;
        } else {
            let head = self.transcript.get(..pos0).ok_or_else(|| ex("transcript too short".into()))?.to_vec();
            self.be.prefill(0, &head, &self.cancel).map_err(|e| ex(e.to_string()))?;
            self.be.prefill_suffix(0, &tokens, &self.cancel).map_err(|e| ex(e.to_string()))?;
        }
        Ok(self.all_logits())
    }
    fn logits(&mut self, _row: &[f32]) -> StageResult<Vec<f32>> {
        Err(Ds4Error::Stage("whole-model stage: logits are the stage output".into()))
    }
    fn rewind(&mut self, _pos: u32) -> StageResult<()> {
        Err(Ds4Error::Stage("whole-model stage: rewind is done by forward at an earlier pos0".into()))
    }
    fn reset(&mut self) {}
}

fn kind(o: &VerifyOutcome) -> String {
    match o {
        VerifyOutcome::Match => "Match".into(),
        VerifyOutcome::WithinTolerance(s) => format!("WithinTolerance(differing={}, max_abs={:e}, max_ulp={})", s.differing, s.max_abs_diff, s.max_ulp),
        VerifyOutcome::Mismatch { first_diff_index, max_abs_diff, stats } => {
            format!("Mismatch(first_diff_index={first_diff_index}, differing={}, max_abs={max_abs_diff:e}, max_ulp={})", stats.differing, stats.max_ulp)
        }
        VerifyOutcome::Incomparable { reason } => format!("Incomparable({reason:?})"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: attest_measure <model.gguf> <text.txt> <out.json> --digest HEX --hw STR [--prompt-tokens N] [--gen N] [--ctx N] [--rate-ppm N] [--threads N] [--cpu]");
        std::process::exit(2);
    }
    let (model, text_path, out_path) = (&args[1], &args[2], &args[3]);
    let model_digest = digest32(flag(&args, "--digest").expect("--digest"));
    let hw = flag(&args, "--hw").unwrap_or("unspecified").to_string();
    let p_tokens: usize = flag(&args, "--prompt-tokens").map_or(200, |v| v.parse().unwrap());
    let n_gen: usize = flag(&args, "--gen").map_or(24, |v| v.parse().unwrap());
    let rate: u32 = flag(&args, "--rate-ppm").map_or(250_000, |v| v.parse().unwrap());

    let mut spec = ModelSpec::new(model);
    spec.max_sequences = 1;
    spec.context_size = flag(&args, "--ctx").map_or(4096, |v| v.parse().unwrap());
    spec.accelerated = !args.iter().any(|a| a == "--cpu");
    spec.threads = flag(&args, "--threads").map_or(8, |v| v.parse().unwrap());
    let needs = LlamaCppBackend::needs(&spec).unwrap();
    let budget = BackendBudget {
        resident_bytes: needs.resident_bytes,
        kv_bytes: needs.kv_bytes,
        headroom_bytes: needs.headroom_bytes,
        expert_cache_bytes: 0,
    };
    let t = Instant::now();
    let mut be = LlamaCppBackend::load(&spec, &budget).expect("load");
    let load_secs = t.elapsed().as_secs_f64();
    let text = std::fs::read_to_string(text_path).unwrap();
    let base = be.tokenize_plain(&text).unwrap().unwrap();
    let mut prompt: Vec<i32> = base[..p_tokens].to_vec();
    prompt.extend(be.tokenize_plain("\n\nIn one sentence, what is the text above about?\n").unwrap().unwrap());
    let cancel = AtomicBool::new(false);
    be.prefill(0, &prompt, &cancel).expect("warm-up");
    let nv = {
        let (mut lo, mut hi) = (1usize, 1usize << 20);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if be.token_logits(0, &[i32::try_from(mid).unwrap()]).is_err() { hi = mid } else { lo = mid + 1 }
        }
        lo
    };
    let n_layer = block_count(model);
    let info = StageInfo {
        n_layer, lo: 0, hi: n_layer - 1, hidden: 0, vocab: nv, n_swa: 0, max_tokens: u32::MAX, pos: 0,
        has_embedding: true, has_head: true,
    };
    let env = ExecutionEnv {
        backend_id: "llama.cpp-bundled".into(),
        backend_version: flag(&args, "--backend-version").unwrap_or("unspecified").into(),
        hardware: hw.clone(),
        determinism: DeterminismMode::BitExact,
    };
    let range = LayerRange { lo: 0, hi: n_layer - 1 };
    let mut runner = WholeModel { be, info, transcript: prompt.clone(), cancel: AtomicBool::new(false) };

    // ---- record ----
    struct Step { pos0: u32, input: Vec<f32>, output: Vec<f32>, att: StageAttestation }
    let params = SampleParams { temperature: 0.0, top_p: 1.0, min_p: 0.0 };
    let mut rng = 1u64;
    let mut steps: Vec<Step> = Vec::new();
    let mut generated: Vec<i32> = Vec::new();
    let mut next_input: Vec<i32> = prompt.clone();
    let mut pos0 = 0u32;
    let t = Instant::now();
    for _ in 0..=n_gen {
        let input: Vec<f32> = next_input.iter().map(|&t| t as f32).collect();
        let output = runner.forward(pos0, &input).expect("forward");
        let att = StageAttestation::new(model_digest, range, pos0, &input, &output, &env);
        let tok = runner.be.sample(0, &params, &mut rng);
        runner.transcript.push(tok);
        pos0 += u32::try_from(next_input.len()).unwrap();
        steps.push(Step { pos0: pos0 - u32::try_from(next_input.len()).unwrap(), input, output, att });
        generated.push(tok);
        next_input = vec![tok];
        if runner.be.is_stop(tok) { break; }
    }
    let record_secs = t.elapsed().as_secs_f64();
    let n_steps = steps.len();
    let mut transcript = prompt.clone();
    transcript.extend(&generated[..generated.len() - 1]);
    runner.transcript = transcript.clone();
    let text_out: String = String::from_utf8_lossy(&generated.iter().flat_map(|&t| runner.be.token_bytes(t)).collect::<Vec<u8>>()).into_owned();
    let atts: Vec<StageAttestation> = steps.iter().map(|s| s.att.clone()).collect();
    let chain = chain_digest(&atts);

    // ---- replay every step, exact comparison ----
    let mut tally = std::collections::BTreeMap::<String, usize>::new();
    let t = Instant::now();
    let mut replay_atts = Vec::new();
    for s in &steps {
        let o = verify_stage(&mut runner, model_digest, &env, &s.att, &s.input, &s.output, ComparePolicy::Exact);
        *tally.entry(kind(&o)).or_default() += 1;
        // an honest verifier also recomputes the record from its own run
        let again = runner.forward(s.pos0, &s.input).expect("forward");
        replay_atts.push(StageAttestation::new(model_digest, range, s.pos0, &s.input, &again, &env));
    }
    let replay_secs = t.elapsed().as_secs_f64();
    let replay_chain = chain_digest(&replay_atts);

    // ---- tamper ----
    let k = n_steps / 2;
    let s = &steps[k];
    let mut cases: Vec<Value> = Vec::new();
    let mut run = |name: &str, runner: &mut WholeModel, md: Digest32, att: &StageAttestation, input: &[f32], out: &[f32], pol: ComparePolicy| {
        let o = verify_stage(runner, md, &env, att, input, out, pol);
        cases.push(json!({"case": name, "stage": k, "outcome": kind(&o)}));
    };
    // 1. a prover that changes one logit by one unit in the last place and re-attests its own output
    let mut out1 = s.output.clone();
    let idx = out1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    out1[idx] = f32::from_bits(out1[idx].to_bits() + 1);
    let att1 = StageAttestation::new(model_digest, range, s.pos0, &s.input, &out1, &env);
    run("one logit changed by 1 ulp, record re-attested, Exact", &mut runner, model_digest, &att1, &s.input, &out1, ComparePolicy::Exact);
    run("same, Tolerance(max_abs 1e-3, max_ulp 4)", &mut runner, model_digest, &att1, &s.input, &out1, ComparePolicy::Tolerance { max_abs: 1e-3, max_ulp: 4 });
    // 2. a prover that changes the top logit by +0.5 and re-attests
    let mut out2 = s.output.clone();
    out2[idx] += 0.5;
    let att2 = StageAttestation::new(model_digest, range, s.pos0, &s.input, &out2, &env);
    run("top logit +0.5, re-attested, Exact", &mut runner, model_digest, &att2, &s.input, &out2, ComparePolicy::Exact);
    run("same, Tolerance(max_abs 1e-3, max_ulp 4)", &mut runner, model_digest, &att2, &s.input, &out2, ComparePolicy::Tolerance { max_abs: 1e-3, max_ulp: 4 });
    // 3. the output is changed but the record is the original one
    run("output changed, original record kept", &mut runner, model_digest, &s.att, &s.input, &out2, ComparePolicy::Exact);
    // 4. the record is edited (output hash), output untouched
    let mut att4 = s.att.clone();
    att4.output_hash = hash_tensor(&out2);
    run("record output_hash edited, output original", &mut runner, model_digest, &att4, &s.input, &s.output, ComparePolicy::Exact);
    // 5. another input than the recorded one
    let mut in5 = s.input.clone();
    in5[0] += 1.0;
    run("input differs from the recorded input", &mut runner, model_digest, &s.att, &in5, &s.output, ComparePolicy::Exact);
    // 6. replayer holds other weights
    let mut other = model_digest;
    other.0[0] ^= 1;
    run("replayer model digest differs", &mut runner, other, &s.att, &s.input, &s.output, ComparePolicy::Exact);
    // 7. untampered control
    run("untampered control, Exact", &mut runner, model_digest, &s.att, &s.input, &s.output, ComparePolicy::Exact);

    // chain digest: one record edited
    let mut edited = atts.clone();
    edited[k] = att2.clone();
    let chain_edited = chain_digest(&edited);
    let mut reordered = atts.clone();
    reordered.swap(1, 2);

    // ---- spot-check sampler ----
    let sampler = SpotCheckSampler::new(7, rate);
    let request_id = b"attest-measure-request";
    let picked = sampler.select_stages(request_id, u32::try_from(n_steps).unwrap());
    let t = Instant::now();
    let mut sampled_ok = 0usize;
    for &i in &picked {
        let s = &steps[i as usize];
        if matches!(verify_stage(&mut runner, model_digest, &env, &s.att, &s.input, &s.output, ComparePolicy::Exact), VerifyOutcome::Match) {
            sampled_ok += 1;
        }
    }
    let sample_secs = t.elapsed().as_secs_f64();
    let tampered_selected = picked.contains(&u32::try_from(k).unwrap());
    let all_picked = SpotCheckSampler::new(7, 1_000_000).select_stages(request_id, u32::try_from(n_steps).unwrap()).len();

    let out = json!({
        "model_file": model, "model_digest": flag(&args, "--digest"), "hardware": hw, "gpu": spec.accelerated,
        "backend_version": env.backend_version, "n_layer": n_layer, "vocab": nv, "load_seconds": load_secs,
        "prompt_tokens": prompt.len(), "generated_tokens": generated.len(), "steps": n_steps, "generated_text": text_out,
        "record_seconds": record_secs, "replay_all_seconds": replay_secs,
        "chain_digest": chain.to_hex(), "replay_chain_digest": replay_chain.to_hex(), "chains_equal": chain == replay_chain,
        "replay_outcomes_exact": tally,
        "tamper_cases": cases,
        "chain_after_one_record_edited_differs": chain_edited != chain, "chain_after_reorder_differs": chain_digest(&reordered) != chain,
        "spot_check": {"rate_ppm": rate, "selected": picked, "selected_count": picked.len(), "all_selected_at_1e6": all_picked,
            "verified_match": sampled_ok, "seconds": sample_secs, "tampered_stage_selected": tampered_selected},
    });
    std::fs::write(out_path, serde_json::to_string_pretty(&out).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
