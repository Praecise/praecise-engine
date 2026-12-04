//! From the host's memory budget to ds4's two memory settings.
//!
//! ds4 keeps a resident set in GPU-visible memory (`--gpu-vram`) and streams
//! the routed experts from the SSD through a cache (`--ssd-streaming-cache-
//! experts <n>GB`). Measured on one 121 GB DGX Spark with Ergo
//! (IQ2_XXS/Q2_K, 368 GB): about 39.5 GiB resident before the cache, a
//! 36.7 GiB expert cache, 1.39 tokens/s generating and 4.5 tokens/s
//! prefilling.
//!
//! The resident budget is the part of the host's budget ds4 cannot run
//! without; the cache gets what remains once a headroom for the KV cache,
//! scratch buffers and the operating system is held back. A budget that
//! cannot hold the resident set, the headroom and a minimum cache is
//! refused, not squeezed: a cache too small to hold the experts a token
//! needs thrashes the SSD.

use super::{Ds4Error, Result};

/// 1 GiB.
pub const GIB: u64 = 1 << 30;
/// Resident bytes ds4 needs before its expert cache (measured, Ergo
/// IQ2_XXS/Q2_K on a DGX Spark: about 39.5 GiB).
pub const RESIDENT_BYTES: u64 = 39 * GIB + GIB / 2;
/// Held back for the KV cache, scratch buffers and the system.
pub const HEADROOM_BYTES: u64 = 4 * GIB;
/// The smallest expert cache worth running with.
pub const MIN_CACHE_BYTES: u64 = 4 * GIB;
/// Default context size.
pub const DEFAULT_CONTEXT: u32 = 8192;

/// The two settings ds4 is opened with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Resident budget: ds4's `--gpu-vram`, in bytes.
    pub gpu_vram_bytes: u64,
    /// Expert cache on top of it: `--ssd-streaming-cache-experts <n>GB`, in
    /// bytes.
    pub cache_bytes: u64,
}

impl MemoryPlan {
    /// What a claim on the host's budget reserves for this plan: the
    /// resident set and the cache (the headroom is left to the host).
    #[must_use]
    pub const fn claim_bytes(&self) -> u64 {
        self.gpu_vram_bytes
    }
}

/// Split `budget_bytes`, the memory the host grants this engine, between the
/// resident set and the expert cache. `resident_bytes` overrides the measured
/// [`RESIDENT_BYTES`] (another quantisation of the model needs another
/// amount).
///
/// # Errors
/// [`Ds4Error::BudgetTooSmall`] when the budget is below the resident set,
/// the headroom and [`MIN_CACHE_BYTES`].
pub fn plan_memory(budget_bytes: u64, resident_bytes: Option<u64>) -> Result<MemoryPlan> {
    let resident = resident_bytes.unwrap_or(RESIDENT_BYTES);
    let needed = resident
        .saturating_add(HEADROOM_BYTES)
        .saturating_add(MIN_CACHE_BYTES);
    let Some(spare) = budget_bytes.checked_sub(resident.saturating_add(HEADROOM_BYTES)) else {
        return Err(Ds4Error::BudgetTooSmall {
            budget: budget_bytes,
            needed,
        });
    };
    if spare < MIN_CACHE_BYTES || needed == u64::MAX {
        return Err(Ds4Error::BudgetTooSmall {
            budget: budget_bytes,
            needed,
        });
    }
    // whole MiB: ds4 takes the cache as a size and rounds it itself
    let cache = spare & !((1 << 20) - 1);
    Ok(MemoryPlan {
        // ds4 reads --gpu-vram as the WHOLE GPU budget (resident weights, KV and scratch, expert cache),
        // measured: --gpu-vram 80 with a 38 GB cache gave 39.5 + 3.3 + 36.7 GiB
        gpu_vram_bytes: resident.saturating_add(HEADROOM_BYTES).saturating_add(cache),
        cache_bytes: cache,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_measured_spark_split_comes_out_of_an_80_gib_budget() {
        let p = plan_memory(80 * GIB, None).unwrap();
        // the whole budget goes to ds4 as --gpu-vram; 80 - 39.5 - 4 = 36.5 GiB of it is the cache (36.7 GiB measured)
        assert_eq!(p.gpu_vram_bytes, 80 * GIB);
        assert_eq!(p.cache_bytes, 36 * GIB + GIB / 2);
        assert_eq!(p.claim_bytes(), 80 * GIB);
    }

    #[test]
    fn everything_above_the_resident_set_and_headroom_goes_to_the_cache() {
        let a = plan_memory(90 * GIB, None).unwrap();
        let b = plan_memory(100 * GIB, None).unwrap();
        assert_eq!(b.cache_bytes - a.cache_bytes, 10 * GIB);
        assert_eq!(b.gpu_vram_bytes - a.gpu_vram_bytes, 10 * GIB);
    }

    #[test]
    fn a_budget_that_cannot_hold_a_cache_is_refused() {
        let least = RESIDENT_BYTES + HEADROOM_BYTES + MIN_CACHE_BYTES;
        assert!(plan_memory(least, None).is_ok());
        let e = plan_memory(least - 1, None).unwrap_err();
        assert!(
            matches!(e, Ds4Error::BudgetTooSmall { budget, needed } if budget == least - 1 && needed == least),
            "{e}"
        );
        assert!(plan_memory(0, None).is_err());
    }

    #[test]
    fn another_quantisation_brings_its_own_resident_set() {
        let p = plan_memory(60 * GIB, Some(20 * GIB)).unwrap();
        assert_eq!(p.gpu_vram_bytes, 60 * GIB);
        assert_eq!(p.cache_bytes, 36 * GIB);
        assert!(plan_memory(u64::MAX, Some(u64::MAX)).is_err());
    }

    #[test]
    fn the_cache_is_whole_mebibytes() {
        let p = plan_memory(80 * GIB + 12345, None).unwrap();
        assert_eq!(p.cache_bytes % (1 << 20), 0);
    }
}
