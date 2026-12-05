//! Probes this machine and prints `fit()` for catalog-like model summaries given as JSON.
//!
//! ```text
//! cargo run --release -p praecise-host --example fit_measure -- --dir DIR models.json
//! ```
//!
//! `models.json` is a list of `{id, min_ram_gb, active_params_b, total_params_b, is_moe, ds4,
//! quants: [{quant, bytes}]}`. Output is JSON: the probe, then per model the outcome of every quant.
use praecise_host::fit::{fit, FitParams, ModelSummary, Outcome, QuantFiles};
use praecise_hardware::probe::{probe, ProbeOptions, TcpEcho};
use serde_json::{json, Value};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.iter().position(|a| a == "--dir").and_then(|i| args.get(i + 1)).cloned();
    let file = args.iter().rev().find(|a| a.ends_with(".json")).expect("models.json");
    let models: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let opts = ProbeOptions { storage_dir: dir.map(Into::into), ..ProbeOptions::default() };
    let cap = probe(&opts, &TcpEcho::default());
    let mut out = Vec::new();
    for m in models.as_array().unwrap() {
        let summary = ModelSummary {
            id: m["id"].as_str().unwrap().into(),
            quants: m["quants"].as_array().unwrap().iter()
                .map(|q| QuantFiles { quant: q["quant"].as_str().unwrap().into(), bytes: q["bytes"].as_u64().unwrap() }).collect(),
            min_ram_gb: u32::try_from(m["min_ram_gb"].as_u64().unwrap()).unwrap(),
            active_params_b: m["active_params_b"].as_f64().unwrap(),
            total_params_b: m["total_params_b"].as_f64().unwrap(),
            is_moe: m["is_moe"].as_bool().unwrap(),
            ds4: m["ds4"].as_bool().unwrap(),
        };
        let fits = fit(&cap, &summary, &FitParams::default());
        let rows: Vec<Value> = fits.iter().map(|f| json!({
            "quant": f.quant, "backend": f.backend,
            "outcome": match f.outcome { Outcome::Fits => "Fits".to_string(), Outcome::StreamsFromSsd { expert_cache_bytes } => format!("StreamsFromSsd({expert_cache_bytes})"), Outcome::DoesNotFit => "DoesNotFit".to_string() },
            "reason": f.reason })).collect();
        out.push(json!({"model": summary.id, "fits": rows}));
    }
    println!("{}", json!({"probe_json": serde_json::from_str::<Value>(&cap.to_json()).unwrap(), "weight_pool_bytes": cap.weight_pool_bytes(), "fit": out}));
}
