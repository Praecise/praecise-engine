//! Which quants of a model a node can run, from its measured capability.
//!
//! [`fit`] is a pure function of a [`Capability`] (see
//! `praecise_hardware::probe`) and a [`ModelSummary`] (what a catalog entry
//! says about a model). It answers only "fits", "streams from SSD" or "does
//! not fit", with the reason. It never claims a speed: tokens per second are
//! measured on the target device, not predicted here. The memory split is
//! [`BudgetManager::split`], the same function a real grant uses.

use praecise_hardware::probe::{Capability, MemoryKind};
use praecise_hardware::route::ggml_backends;
use praecise_runtime::model_backend::MemoryNeeds;

use crate::BudgetManager;

const GIB: u64 = 1 << 30;

/// One quant of a model: its name and the bytes of its files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantFiles {
    /// Quant name, such as `Q4_K_M`.
    pub quant: String,
    /// Total size of the quant's files, bytes.
    pub bytes: u64,
}

/// The part of a catalog entry placement needs.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSummary {
    /// Catalog model id.
    pub id: String,
    /// Files per quant.
    pub quants: Vec<QuantFiles>,
    /// The catalog's least RAM to run the model at all, GiB.
    pub min_ram_gb: u32,
    /// Parameters used per token, billions.
    pub active_params_b: f64,
    /// All parameters, billions.
    pub total_params_b: f64,
    /// Mixture of experts: only these can stream from SSD.
    pub is_moe: bool,
    /// Served by the ds4 backend rather than llama.cpp.
    pub ds4: bool,
}

/// Planning assumptions [`fit`] makes where a summary is silent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitParams {
    /// KV cache to hold, bytes.
    pub kv_bytes: u64,
    /// Scratch and activations held back, bytes.
    pub headroom_bytes: u64,
    /// The least expert cache worth streaming with, bytes.
    pub min_expert_cache_bytes: u64,
    /// The slowest measured sequential read (GB/s) a node may stream experts
    /// from. A gate on the probe, not a speed claim.
    pub min_stream_seq_gbs: f64,
}

impl Default for FitParams {
    fn default() -> Self {
        Self { kv_bytes: GIB, headroom_bytes: GIB, min_expert_cache_bytes: 2 * GIB, min_stream_seq_gbs: 1.0 }
    }
}

/// What a quant needs of the node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Weights, KV and headroom fit in memory.
    Fits,
    /// Experts stream from SSD through an expert cache of this size.
    StreamsFromSsd {
        /// Expert cache the budget manager grants, bytes.
        expert_cache_bytes: u64,
    },
    /// Neither.
    DoesNotFit,
}

/// The verdict for one quant.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    /// Quant name.
    pub quant: String,
    /// The backend that would serve it: `ds4`, or the first ggml backend of
    /// the node's accelerator (`cpu` without one).
    pub backend: String,
    /// The verdict.
    pub outcome: Outcome,
    /// Why, with the numbers compared.
    pub reason: String,
}

fn gib(b: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let g = b as f64 / GIB as f64;
    format!("{g:.1} GiB")
}

/// Judge every quant of `model` against `cap`, in the order the summary
/// lists them.
#[must_use]
pub fn fit(cap: &Capability, model: &ModelSummary, params: &FitParams) -> Vec<Fit> {
    let backend = if model.ds4 {
        "ds4".to_string()
    } else {
        cap.machine
            .accelerators()
            .iter()
            .find_map(|a| ggml_backends(*a).first().map(|b| b.feature().to_string()))
            .unwrap_or_else(|| "cpu".to_string())
    };
    let pool = cap.weight_pool_bytes();
    let pool_name = match cap.memory_kind {
        MemoryKind::Discrete if cap.accelerator_bytes.is_some() => "accelerator memory",
        _ => "usable host memory",
    };
    let min_ram = u64::from(model.min_ram_gb) * GIB;
    model
        .quants
        .iter()
        .map(|q| {
            let (outcome, reason) = judge(cap, model, q, params, pool, pool_name, min_ram);
            Fit { quant: q.quant.clone(), backend: backend.clone(), outcome, reason }
        })
        .collect()
}

fn judge(
    cap: &Capability,
    model: &ModelSummary,
    q: &QuantFiles,
    p: &FitParams,
    pool: u64,
    pool_name: &str,
    min_ram: u64,
) -> (Outcome, String) {
    let resident = MemoryNeeds {
        resident_bytes: q.bytes,
        kv_bytes: p.kv_bytes,
        headroom_bytes: p.headroom_bytes,
        min_expert_cache_bytes: 0,
    };
    let host = cap.usable_host_bytes;
    if host < min_ram {
        return (
            Outcome::DoesNotFit,
            format!("catalog minimum RAM {} exceeds usable host memory {}", gib(min_ram), gib(host)),
        );
    }
    if BudgetManager::split(&model.id, pool, &resident).is_ok() {
        return (
            Outcome::Fits,
            format!("{} weights plus KV and headroom fit in {} ({})", gib(q.bytes), pool_name, gib(pool)),
        );
    }
    let need = resident.fixed_bytes();
    if !model.is_moe {
        return (
            Outcome::DoesNotFit,
            format!("dense model needs {} resident, {} has {}", gib(need), pool_name, gib(pool)),
        );
    }
    let Some(st) = &cap.storage else {
        return (
            Outcome::DoesNotFit,
            format!("needs {} resident, {} has {}; no SSD probe to stream from", gib(need), pool_name, gib(pool)),
        );
    };
    if st.seq_read_gbs < p.min_stream_seq_gbs {
        return (
            Outcome::DoesNotFit,
            format!(
                "needs {} resident, {} has {}; SSD reads {:.2} GB/s, below the {:.2} GB/s streaming floor",
                gib(need),
                pool_name,
                gib(pool),
                st.seq_read_gbs,
                p.min_stream_seq_gbs
            ),
        );
    }
    // Resident part of a streamed MoE: the active share of the file (shared
    // layers and the experts a token touches). An estimate from the
    // parameter counts, not from the tensor layout.
    let share = if model.total_params_b > 0.0 { (model.active_params_b / model.total_params_b).clamp(0.0, 1.0) } else { 1.0 };
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let active_bytes = (q.bytes as f64 * share) as u64;
    let streamed = MemoryNeeds {
        resident_bytes: active_bytes,
        kv_bytes: p.kv_bytes,
        headroom_bytes: p.headroom_bytes,
        min_expert_cache_bytes: p.min_expert_cache_bytes,
    };
    // On a discrete card the active weights live in its memory and the cache
    // in host memory; on shared memory both draw on one pool.
    let split = if cap.memory_kind == MemoryKind::Discrete && cap.accelerator_bytes.is_some() {
        let weights = MemoryNeeds { min_expert_cache_bytes: 0, ..streamed };
        let cache = MemoryNeeds {
            resident_bytes: 0,
            kv_bytes: 0,
            headroom_bytes: 0,
            min_expert_cache_bytes: p.min_expert_cache_bytes,
        };
        BudgetManager::split(&model.id, pool, &weights)
            .and_then(|_| BudgetManager::split(&model.id, host, &cache))
            .map(|c| c.expert_cache_bytes)
    } else {
        BudgetManager::split(&model.id, pool, &streamed).map(|b| b.expert_cache_bytes)
    };
    match split {
        Ok(cache) => (
            Outcome::StreamsFromSsd { expert_cache_bytes: cache },
            format!(
                "{} does not fit resident in {}; active share {} stays resident, experts stream from SSD ({:.2} GB/s read) through a {} cache",
                gib(q.bytes),
                gib(pool),
                gib(active_bytes),
                st.seq_read_gbs,
                gib(cache)
            ),
        ),
        Err(_) => (
            Outcome::DoesNotFit,
            format!(
                "even streaming needs {} resident plus a {} cache minimum; {} has {}",
                gib(active_bytes + p.kv_bytes + p.headroom_bytes),
                gib(p.min_expert_cache_bytes),
                pool_name,
                gib(pool)
            ),
        ),
    }
}

#[cfg(test)]
mod tests {
    use praecise_hardware::detect::{Accelerator, Kind, Machine};
    use praecise_hardware::probe::{Capability, HostMemory, MemoryKind, StorageProbe};
    use praecise_hardware::vendor::Vendor;

    use super::*;

    fn cap(machine: Machine, kind: MemoryKind, accel_gib: Option<u64>, host_total: u64, avail: u64, ssd: Option<f64>) -> Capability {
        Capability {
            machine,
            memory_kind: kind,
            accelerator_bytes: accel_gib.map(|g| g * GIB),
            host: HostMemory { total_bytes: host_total * GIB, available_bytes: avail * GIB },
            usable_host_bytes: (avail - 2) * GIB,
            reserve_bytes: 2 * GIB,
            storage: ssd.map(|g| StorageProbe {
                dir: "/data".into(),
                direct: true,
                test_bytes: GIB,
                seq_read_gbs: g,
                random_iops: vec![],
            }),
            link: None,
            probed_at_unix: 0,
        }
    }

    fn gpu16() -> Capability {
        let m = Machine::with([Accelerator { vendor: Vendor::Nvidia, kind: Kind::Gpu }]);
        cap(m, MemoryKind::Discrete, Some(16), 64, 50, Some(3.0))
    }
    fn spark() -> Capability {
        let m = Machine::with([Accelerator { vendor: Vendor::Nvidia, kind: Kind::Gpu }]);
        cap(m, MemoryKind::Unified, None, 121, 110, Some(3.5))
    }
    fn pi() -> Capability {
        cap(Machine::cpu_only(), MemoryKind::HostOnly, None, 8, 7, Some(0.09))
    }

    fn q(name: &str, gb: u64) -> QuantFiles {
        QuantFiles { quant: name.into(), bytes: gb * GIB }
    }
    fn model(id: &str, quants: Vec<QuantFiles>, min: u32, active: f64, total: f64, moe: bool, ds4: bool) -> ModelSummary {
        ModelSummary { id: id.into(), quants, min_ram_gb: min, active_params_b: active, total_params_b: total, is_moe: moe, ds4 }
    }
    fn ergo() -> ModelSummary {
        model("ergo", vec![q("ds4", 368)], 96, 37.0, 671.0, true, true)
    }
    fn qwen4() -> ModelSummary {
        model("qwen4-35b-a3b", vec![q("Q4_K_M", 36)], 24, 3.0, 35.0, true, false)
    }
    fn inkling() -> ModelSummary {
        model("inkling-2-mini", vec![q("Q8_0", 28), q("Q4_K_M", 18)], 16, 12.0, 12.0, false, false)
    }
    fn small() -> ModelSummary {
        model("tiny-4b", vec![q("Q4_K_M", 4)], 5, 4.0, 4.0, false, false)
    }

    fn outcomes(c: &Capability, m: &ModelSummary) -> Vec<(String, bool, bool, bool)> {
        fit(c, m, &FitParams::default())
            .into_iter()
            .map(|f| {
                (
                    f.quant,
                    f.outcome == Outcome::Fits,
                    matches!(f.outcome, Outcome::StreamsFromSsd { .. }),
                    f.outcome == Outcome::DoesNotFit,
                )
            })
            .collect()
    }

    #[test]
    fn spark_streams_ergo_and_fits_the_rest() {
        let c = spark();
        let e = fit(&c, &ergo(), &FitParams::default());
        assert_eq!(e[0].backend, "ds4");
        let Outcome::StreamsFromSsd { expert_cache_bytes } = e[0].outcome else { panic!("{:?}", e[0]) };
        assert!((2 * GIB..110 * GIB).contains(&expert_cache_bytes));
        assert_eq!(outcomes(&c, &qwen4())[0], ("Q4_K_M".into(), true, false, false));
        assert!(outcomes(&c, &inkling()).iter().all(|o| o.1));
        assert_eq!(fit(&c, &small(), &FitParams::default())[0].backend, "cuda");
    }

    #[test]
    fn sixteen_gb_gpu() {
        let c = gpu16();
        // 368 GB: active share 20 GiB does not fit 16 GiB of card memory
        assert!(outcomes(&c, &ergo())[0].3);
        // Qwen4 36 GB MoE: 3 GiB active stays on the card, experts stream
        let q4 = fit(&c, &qwen4(), &FitParams::default());
        assert!(matches!(q4[0].outcome, Outcome::StreamsFromSsd { .. }), "{:?}", q4[0]);
        // Inkling: Q8 28 GB does not fit and is dense; Q4 18 GB does not fit 16 GiB either
        assert_eq!(outcomes(&c, &inkling()), vec![("Q8_0".into(), false, false, true), ("Q4_K_M".into(), false, false, true)]);
        assert_eq!(outcomes(&c, &small())[0], ("Q4_K_M".into(), true, false, false));
    }

    #[test]
    fn pi_class_box() {
        let c = pi();
        for m in [ergo(), qwen4(), inkling()] {
            assert!(outcomes(&c, &m).iter().all(|o| o.3), "{}", m.id);
        }
        // 5 GiB usable: the 4 GiB file plus the default 1 GiB KV and 1 GiB
        // headroom does not fit; a small-context plan does
        assert_eq!(outcomes(&c, &small())[0], ("Q4_K_M".into(), false, false, true));
        let lean = FitParams { kv_bytes: GIB / 4, headroom_bytes: GIB / 2, ..FitParams::default() };
        let f = fit(&c, &small(), &lean);
        assert_eq!(f[0].outcome, Outcome::Fits);
        assert_eq!(f[0].backend, "cpu");
    }

    #[test]
    fn streaming_needs_a_fast_enough_ssd() {
        let mut c = spark();
        c.storage.as_mut().unwrap().seq_read_gbs = 0.2;
        let e = fit(&c, &ergo(), &FitParams::default());
        assert_eq!(e[0].outcome, Outcome::DoesNotFit);
        assert!(e[0].reason.contains("streaming floor"));
        c.storage = None;
        assert!(fit(&c, &ergo(), &FitParams::default())[0].reason.contains("no SSD probe"));
    }

    #[test]
    fn dense_models_never_stream() {
        let c = gpu16();
        let f = fit(&c, &inkling(), &FitParams::default());
        assert!(f[0].reason.contains("dense"));
    }

    #[test]
    fn reasons_never_claim_a_speed() {
        for c in [spark(), gpu16(), pi()] {
            for m in [ergo(), qwen4(), inkling(), small()] {
                for f in fit(&c, &m, &FitParams::default()) {
                    assert!(!f.reason.contains("tokens"), "{}", f.reason);
                }
            }
        }
    }
}
