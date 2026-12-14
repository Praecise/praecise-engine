//! Measures the typed-decision path on a real GGUF with a labelled set.
//!
//! ```text
//! cargo run --release -p praecise-runtime --features bundled-llama --example decide_eval -- \
//!     <model.gguf> evals/decide/decide-eval-v1.json <out.json> [--threads N] [--limit N] [--stride K] [--only-baseline] [--gpu]
//! ```
//!
//! For each item (one typed question about one state) it runs `decide::decide` with option
//! orders of size 1 (fixed), 2 and all (cyclic rotations), once with the options listed in key
//! order and once in reversed order, and reports accuracy, order-flip rate, calibration and
//! timing. A generate-and-parse baseline asks the same prompt and reads the first letter of a
//! greedy reply. The items that share one state (`group` starting `msg`) are also run as one
//! request, to measure the shared prefill. `--stride K` keeps every K-th group of the set.
#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use praecise_runtime::decide::{decide, option_orders, user_prompt, DecideConfig, DecideRequest, OrderPolicy, SYSTEM_PROMPT};
use praecise_runtime::llama_backend::LlamaCppBackend;
use praecise_runtime::model_backend::{BackendBudget, ModelBackend, ModelSpec, SampleParams};
use praecise_runtime::decide_calibration as cal;
use praecise_runtime::ModelFingerprint;
use serde_json::{json, Value};

const BINS: usize = 10;

struct Item {
    id: String,
    group: String,
    kind: String,
    state: String,
    instructions: String,
    options: Vec<(String, String)>,
    answer: Value,
    tags: Vec<String>,
}

impl Item {
    fn n(&self) -> usize {
        match self.kind.as_str() {
            "noul" => 2,
            _ => self.options.len(),
        }
    }
    fn truth(&self) -> usize {
        match self.kind.as_str() {
            "noul" => usize::from(self.answer.as_bool().unwrap()),
            "score" => usize::try_from(self.answer.as_u64().unwrap()).unwrap(),
            _ => self.options.iter().position(|(k, _)| Some(k.as_str()) == self.answer.as_str()).unwrap(),
        }
    }
    fn question_json(&self) -> Value {
        match self.kind.as_str() {
            "choice" => {
                let criteria: BTreeMap<_, _> = self.options.iter().cloned().collect();
                json!({"type":"choice","instructions":self.instructions,"criteria":criteria})
            }
            "score" => {
                let levels: Vec<_> = self.options.iter().map(|(_, d)| d.clone()).collect();
                json!({"type":"score","instructions":self.instructions,"criteria":levels})
            }
            _ => json!({"type":"noul","instructions":self.instructions}),
        }
    }
    fn request(&self) -> DecideRequest {
        let v = json!({"model":"eval","state":self.state,"questions":{self.id.clone():self.question_json()}});
        DecideRequest::parse(&v.to_string()).expect("request")
    }
}

fn load_items(path: &str) -> Vec<Item> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("eval file")).expect("json");
    v["items"]
        .as_array()
        .expect("items")
        .iter()
        .map(|x| Item {
            id: x["id"].as_str().unwrap().into(),
            group: x["group"].as_str().unwrap().into(),
            kind: x["kind"].as_str().unwrap().into(),
            state: x["state"].as_str().unwrap().into(),
            instructions: x["instructions"].as_str().unwrap().into(),
            options: x["options"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| (o["key"].as_str().unwrap().into(), o["description"].as_str().unwrap().into()))
                .collect(),
            answer: x["answer"].clone(),
            tags: x["tags"].as_array().unwrap().iter().map(|t| t.as_str().unwrap().into()).collect(),
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Method {
    Fixed,
    Rot2,
    RotAll,
}

impl Method {
    const ALL: [(Self, &'static str); 3] = [(Self::Fixed, "fixed_1"), (Self::Rot2, "rot_2"), (Self::RotAll, "rot_all")];
    fn policy(self) -> OrderPolicy {
        match self {
            Self::Fixed => OrderPolicy::Fixed,
            Self::Rot2 => OrderPolicy::Cyclic(2),
            Self::RotAll => OrderPolicy::Cyclic(26),
        }
    }
}

/// The policy for the option list written in reverse order: the same rotations, composed with
/// the reversal.
fn reversed_policy(n: usize, m: Method) -> OrderPolicy {
    let base = option_orders(n, &m.policy(), 0).expect("orders");
    OrderPolicy::Explicit(base.into_iter().map(|o| o.into_iter().map(|i| n - 1 - i).collect()).collect())
}

/// `hits` of `n`, or null when the slice is empty: a rate over no items is
/// not 0%.
fn rate(hits: usize, n: usize) -> Value {
    if n == 0 { Value::Null } else { json!(hits as f64 / n as f64) }
}

fn argmax(p: &[f64]) -> usize {
    let mut b = 0;
    for (i, v) in p.iter().enumerate() {
        if *v > p[b] {
            b = i;
        }
    }
    b
}

/// The option distribution in the item's own option order.
fn probs_of(item: &Item, out: &praecise_runtime::decide::AnswerOut) -> Vec<f64> {
    match item.kind.as_str() {
        "noul" => {
            let p = out.noul.unwrap();
            vec![1.0 - p, p]
        }
        "score" => (0..item.n()).map(|i| out.probabilities[&i.to_string()]).collect(),
        _ => item.options.iter().map(|(k, _)| out.probabilities[k]).collect(),
    }
}

struct Run {
    probs: Vec<f64>,
    input_tokens: u64,
    reused_tokens: u64,
}

fn run_one(be: &mut LlamaCppBackend, item: &Item, policy: OrderPolicy) -> Run {
    let cfg = DecideConfig { order: policy, ..DecideConfig::default() };
    let r = decide(be, &item.request(), &cfg, None).expect("decide");
    Run { probs: probs_of(item, &r.answers[&item.id]), input_tokens: r.usage.input_tokens, reused_tokens: r.usage.reused_tokens }
}

#[derive(Default)]
struct Calib {
    bins: [(u32, f64, u32); BINS], // count, sum confidence, correct
}

impl Calib {
    fn add(&mut self, conf: f64, correct: bool) {
        let b = ((conf * BINS as f64) as usize).min(BINS - 1);
        self.bins[b].0 += 1;
        self.bins[b].1 += conf;
        self.bins[b].2 += u32::from(correct);
    }
    fn ece(&self) -> f64 {
        let n: u32 = self.bins.iter().map(|b| b.0).sum();
        self.bins
            .iter()
            .filter(|b| b.0 > 0)
            .map(|b| f64::from(b.0) / f64::from(n) * (f64::from(b.2) / f64::from(b.0) - b.1 / f64::from(b.0)).abs())
            .sum()
    }
    fn json(&self) -> Value {
        Value::Array(
            self.bins
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    json!({"lo": i as f64 / BINS as f64, "hi": (i + 1) as f64 / BINS as f64, "n": b.0,
                           "mean_confidence": if b.0 > 0 { b.1 / f64::from(b.0) } else { 0.0 },
                           "accuracy": if b.0 > 0 { f64::from(b.2) / f64::from(b.0) } else { 0.0 }})
                })
                .collect(),
        )
    }
}

fn generate_letter(be: &mut LlamaCppBackend, tokens: &[i32]) -> (String, usize) {
    let cancel = AtomicBool::new(false);
    be.prefill(0, tokens, &cancel).expect("prefill");
    let params = SampleParams { temperature: 0.0, top_p: 1.0, min_p: 0.0 };
    let mut rng = 1u64;
    let mut bytes = Vec::new();
    let mut n = 0;
    for _ in 0..16 {
        let t = be.sample(0, &params, &mut rng);
        if be.is_stop(t) {
            break;
        }
        bytes.extend(be.token_bytes(t));
        n += 1;
        be.decode(&[(0, t)]).expect("decode");
    }
    (String::from_utf8_lossy(&bytes).into_owned(), n)
}

/// The option index a reply names, or `None`. The reply must start (after spaces, quotes,
/// asterisks or an opening bracket) with a letter that is followed by a non-letter or the end.
fn parse_letter(reply: &str, n: usize, order: &[usize]) -> Option<usize> {
    // a reasoning model may open with an empty thinking block
    let reply = reply.rsplit("</think>").next().unwrap_or(reply);
    // Gemma 4 opens with an empty thought channel
    let reply = reply.rsplit("<channel|>").next().unwrap_or(reply);
    let t = reply.trim_start_matches(|c: char| c.is_whitespace() || "\"'*([".contains(c));
    let mut it = t.chars();
    let c = it.next()?;
    if !c.is_ascii_uppercase() || it.next().is_some_and(|x| x.is_ascii_alphabetic()) {
        return None;
    }
    let pos = (c as u8 - b'A') as usize;
    (pos < n).then(|| order[pos])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: decide_eval <model.gguf> <eval.json> <out.json> [--threads N] [--limit N] [--stride K] [--only-baseline] [--gpu]");
        std::process::exit(2);
    }
    let (model, eval, out_path) = (&args[1], &args[2], &args[3]);
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<usize>().ok());
    let mut items = load_items(eval);
    if let Some(l) = flag("--limit") {
        items.truncate(l);
    }
    // every k-th group, so that the questions about one state stay together
    if let Some(k) = flag("--stride") {
        let mut seen: Vec<String> = Vec::new();
        for it in &items {
            if !seen.contains(&it.group) {
                seen.push(it.group.clone());
            }
        }
        items.retain(|it| seen.iter().position(|g| *g == it.group).is_some_and(|i| i % k == 0));
    }

    let mut spec = ModelSpec::new(model);
    spec.max_sequences = 2;
    spec.context_size = 2048;
    spec.accelerated = args.iter().any(|a| a == "--gpu");
    spec.threads = u32::try_from(flag("--threads").unwrap_or(8)).unwrap();
    let needs = LlamaCppBackend::needs(&spec).expect("needs");
    let budget = BackendBudget {
        resident_bytes: needs.resident_bytes,
        kv_bytes: needs.kv_bytes,
        headroom_bytes: needs.headroom_bytes,
        expert_cache_bytes: 0,
    };
    let t_load = Instant::now();
    let mut be = LlamaCppBackend::load(&spec, &budget).expect("load").with_prefix_support(ModelFingerprint::of_file(model).expect("fingerprint"), 1);
    let load_secs = t_load.elapsed().as_secs_f64();

    // warm-up
    let _ = run_one(&mut be, &items[0], OrderPolicy::Fixed);

    let mut result = json!({"model_file": model, "n_items": items.len(), "threads": spec.threads, "load_seconds": load_secs});
    let mut methods = serde_json::Map::new();
    let mut detail: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let only_baseline = args.iter().any(|a| a == "--only-baseline");
    let listed: &[(Method, &str)] = if only_baseline { &[] } else { &Method::ALL };
    for &(m, name) in listed {
        let mut correct = 0usize;
        let mut by_kind: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut flips = 0usize;
        let mut flips_ps = (0usize, 0usize);
        let mut calib = Calib::default();
        let mut cal_samples: Vec<(Vec<f64>, usize)> = Vec::new();
        let mut brier = 0.0;
        let mut score_within1 = 0usize;
        let mut score_n = 0usize;
        let mut secs = 0.0;
        let mut tokens = 0u64;
        let mut ps_first = (0usize, 0usize);
        let mut ps_last = (0usize, 0usize);
        let mut gold_prob_sum = 0.0;
        for item in &items {
            let t = Instant::now();
            let base = run_one(&mut be, item, m.policy());
            secs += t.elapsed().as_secs_f64();
            tokens += base.input_tokens;
            let rev = run_one(&mut be, item, reversed_policy(item.n(), m));
            let truth = item.truth();
            let pred = argmax(&base.probs);
            let ok = pred == truth;
            correct += usize::from(ok);
            let e = by_kind.entry(item.kind.clone()).or_default();
            e.0 += 1;
            e.1 += usize::from(ok);
            let flipped = argmax(&rev.probs) != pred;
            flips += usize::from(flipped);
            let ps = item.tags.iter().any(|t| t == "position_sensitive");
            if ps {
                flips_ps.0 += 1;
                flips_ps.1 += usize::from(flipped);
                let slot = if item.tags.iter().any(|t| t == "gold_first") { &mut ps_first } else { &mut ps_last };
                slot.0 += 1;
                slot.1 += usize::from(ok);
            }
            calib.add(base.probs[pred], ok);
            cal_samples.push((base.probs.iter().map(|p| p.max(1e-12).ln()).collect(), truth));
            brier += base.probs.iter().enumerate().map(|(i, p)| (p - f64::from(u8::from(i == truth))).powi(2)).sum::<f64>();
            gold_prob_sum += base.probs[truth];
            if item.kind == "score" {
                score_n += 1;
                score_within1 += usize::from(pred.abs_diff(truth) <= 1);
            }
            detail.entry(item.id.clone()).or_default().push(json!({"method": name, "pred": pred, "truth": truth, "probs": base.probs, "rev_pred": argmax(&rev.probs)}));
        }
        let n = items.len() as f64;
        // Temperature scaling, two-fold: fit on one half (even items) and score
        // on the other (odd items), then the reverse; ECE pooled over both
        // scored halves, before (T = 1) and after.
        let (ha, hb) = cal::split_even_odd(&cal_samples);
        let (mut before, mut after, mut temps) = (Vec::new(), Vec::new(), Vec::new());
        for (fit, test) in [(&ha, &hb), (&hb, &ha)] {
            let t = cal::fit_temperature(fit);
            temps.push(t);
            for (l, truth) in test {
                for (t_use, out) in [(1.0, &mut before), (t, &mut after)] {
                    let p = cal::softmax(l, t_use).expect("finite");
                    let best = argmax(&p);
                    out.push((cal::top_probability(&p), best == *truth));
                }
            }
        }
        let calibration = json!({
            "folds": "fit on even items, score on odd, and the reverse",
            "temperatures": temps,
            "ece_10_bins_before": cal::ece(&before, 10),
            "ece_10_bins_after": cal::ece(&after, 10),
            "accuracy_before_equals_after": before.iter().map(|x| x.1).collect::<Vec<_>>() == after.iter().map(|x| x.1).collect::<Vec<_>>(),
        });
        methods.insert(
            name.into(),
            json!({
                "accuracy": correct as f64 / n,
                "accuracy_by_kind": by_kind.iter().map(|(k, v)| (k.clone(), json!({"n": v.0, "accuracy": v.1 as f64 / v.0 as f64}))).collect::<serde_json::Map<_, _>>(),
                "order_flip_rate": flips as f64 / n,
                "order_flip_rate_position_sensitive": rate(flips_ps.1, flips_ps.0),
                "order_flip_rate_position_sensitive_n": flips_ps.0,
                "position_sensitive_accuracy_gold_first": rate(ps_first.1, ps_first.0),
                "position_sensitive_accuracy_gold_first_n": ps_first.0,
                "position_sensitive_accuracy_gold_last": rate(ps_last.1, ps_last.0),
                "position_sensitive_accuracy_gold_last_n": ps_last.0,
                "score_within_one": rate(score_within1, score_n),
                "score_within_one_n": score_n,
                "ece_10_bins": calib.ece(),
                "calibration_holdout": calibration,
                "brier": brier / n,
                "mean_probability_of_truth": gold_prob_sum / n,
                "mean_confidence": calib.bins.iter().map(|b| b.1).sum::<f64>() / n,
                "reliability_bins": calib.json(),
                "single_seconds_total": secs,
                "single_seconds_per_decision": secs / n,
                "single_decisions_per_second": n / secs,
                "single_input_tokens_total": tokens,
            }),
        );
    }
    result["methods"] = Value::Object(methods);

    // shared state: the `msg*` groups, five questions about one text
    let mut groups: BTreeMap<String, Vec<&Item>> = BTreeMap::new();
    for it in items.iter().filter(|i| i.group.starts_with("msg")) {
        groups.entry(it.group.clone()).or_default().push(it);
    }
    let mut shared = serde_json::Map::new();
    for (m, name) in [(Method::Fixed, "fixed_1"), (Method::RotAll, "rot_all")].into_iter().filter(|_| !only_baseline) {
        let (mut t_sep, mut t_one, mut tok_sep, mut tok_one, mut reused, mut nq) = (0.0, 0.0, 0u64, 0u64, 0u64, 0usize);
        let (mut t_kept, mut tok_kept, mut kept) = (0.0, 0u64, 0u64);
        let mut same = true;
        // the state kept in the sequence against the state saved and restored:
        // the same digests means the same probabilities to the rounding of the digest
        let (mut digests, mut digests_same) = (0usize, 0usize);
        for qs in groups.values() {
            // separate requests, each a cold prefill of the state
            let mut sep = Vec::new();
            let t = Instant::now();
            for it in qs {
                let r = run_one(&mut be, it, m.policy());
                tok_sep += r.input_tokens;
                sep.push(r.probs);
            }
            t_sep += t.elapsed().as_secs_f64();
            // one request with all the questions about the state
            let mut qj = serde_json::Map::new();
            for it in qs {
                qj.insert(it.id.clone(), it.question_json());
            }
            let req = DecideRequest::parse(&json!({"model":"eval","state":qs[0].state,"questions":qj}).to_string()).unwrap();
            let cfg = DecideConfig { order: m.policy(), deterministic: true, ..DecideConfig::default() };
            let t = Instant::now();
            let r = decide(&mut be, &req, &cfg, None).expect("decide");
            t_one += t.elapsed().as_secs_f64();
            tok_one += r.usage.input_tokens;
            reused += r.usage.reused_tokens;
            nq += qs.len();
            // the same request with the shared state kept in place
            let in_place = DecideConfig { prefix_in_place: true, ..cfg.clone() };
            let t = Instant::now();
            let k = decide(&mut be, &req, &in_place, None).expect("decide in place");
            t_kept += t.elapsed().as_secs_f64();
            tok_kept += k.usage.input_tokens;
            kept += k.usage.in_place_tokens;
            for it in qs {
                digests += 1;
                digests_same += usize::from(k.answers[&it.id].decision_digest == r.answers[&it.id].decision_digest);
            }
            for (it, s) in qs.iter().zip(&sep) {
                let b = probs_of(it, &r.answers[&it.id]);
                same &= argmax(&b) == argmax(s);
            }
        }
        shared.insert(
            name.into(),
            json!({
                "questions": nq,
                "separate_requests": {"seconds": t_sep, "decisions_per_second": nq as f64 / t_sep, "input_tokens": tok_sep},
                "one_request_per_state": {"seconds": t_one, "decisions_per_second": nq as f64 / t_one, "input_tokens": tok_one, "reused_tokens": reused},
                "one_request_state_in_place": {"seconds": t_kept, "decisions_per_second": nq as f64 / t_kept, "input_tokens": tok_kept, "in_place_tokens": kept,
                    "decision_digests_equal_to_restore_path": digests_same, "decision_digests_compared": digests},
                "same_argmax_everywhere": same,
            }),
        );
    }
    result["shared_state"] = Value::Object(shared);

    // generate-and-parse baseline, same prompt, fixed order, greedy
    let bl = {
        let (mut ok, mut unparsed, mut flips, mut secs, mut gen_tokens) = (0usize, 0usize, 0usize, 0.0, 0usize);
        let mut by_kind: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut samples = Vec::new();
        for item in &items {
            let req = item.request();
            let (state, qs) = req.prepared().unwrap();
            let q = &qs[0];
            let n = q.options.len();
            let fwd: Vec<usize> = (0..n).collect();
            let rev: Vec<usize> = (0..n).rev().collect();
            let tokens = be.encode_chat(Some(SYSTEM_PROMPT), &user_prompt(&state, q, &fwd)).unwrap();
            let t = Instant::now();
            let (reply, g) = generate_letter(&mut be, &tokens);
            secs += t.elapsed().as_secs_f64();
            gen_tokens += g;
            let a = parse_letter(&reply, n, &fwd);
            let tokens_r = be.encode_chat(Some(SYSTEM_PROMPT), &user_prompt(&state, q, &rev)).unwrap();
            let (reply_r, _) = generate_letter(&mut be, &tokens_r);
            let b = parse_letter(&reply_r, n, &rev);
            if a.is_none() {
                unparsed += 1;
                if samples.len() < 5 {
                    samples.push(reply.clone());
                }
            }
            let hit = a == Some(item.truth());
            ok += usize::from(hit);
            flips += usize::from(a != b);
            let e = by_kind.entry(item.kind.clone()).or_default();
            e.0 += 1;
            e.1 += usize::from(hit);
        }
        let n = items.len() as f64;
        json!({
            "accuracy": ok as f64 / n,
            "accuracy_by_kind": by_kind.iter().map(|(k, v)| (k.clone(), json!({"n": v.0, "accuracy": v.1 as f64 / v.0 as f64}))).collect::<serde_json::Map<_, _>>(),
            "unparsed_replies": unparsed,
            "order_flip_rate": flips as f64 / n,
            "seconds_per_decision": secs / n,
            "decisions_per_second": n / secs,
            "generated_tokens_per_decision": gen_tokens as f64 / n,
            "unparsed_samples": samples,
        })
    };
    result["generate_and_parse_baseline"] = bl;
    result["detail"] = json!(detail);
    std::fs::write(out_path, serde_json::to_string_pretty(&result).unwrap()).expect("write");
    // short summary
    for (name, m) in result["methods"].as_object().unwrap() {
        println!(
            "{name}: acc {:.3} flip {:.3} ece {:.3} {:.2} dec/s",
            m["accuracy"].as_f64().unwrap(),
            m["order_flip_rate"].as_f64().unwrap(),
            m["ece_10_bins"].as_f64().unwrap(),
            m["single_decisions_per_second"].as_f64().unwrap()
        );
    }
    let b = &result["generate_and_parse_baseline"];
    println!("baseline: acc {:.3} unparsed {} flip {:.3} {:.2} dec/s", b["accuracy"].as_f64().unwrap(), b["unparsed_replies"], b["order_flip_rate"].as_f64().unwrap(), b["decisions_per_second"].as_f64().unwrap());
}
