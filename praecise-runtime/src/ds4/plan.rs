//! ds4's memory needs, and the two settings it is opened with.
//!
//! ds4 keeps a resident set in GPU-visible memory (`--gpu-vram`) and streams
//! the routed experts from the SSD through a cache (`--ssd-streaming-cache-
//! experts <n>GB`). Measured on one 121 GB DGX Spark with Ergo
//! (IQ2_XXS/Q2_K, 368 GB): about 39.5 GiB resident before the cache, a
//! 36.7 GiB expert cache, 1.39 tokens/s generating and 4.5 tokens/s
//! prefilling.
//!
//! This module only states what ds4 needs ([`ds4_needs`]) and turns the
//! budget it was granted into its two settings ([`MemoryPlan`]). Splitting a
//! node's memory is not done here: `praecise-host`'s `BudgetManager` reads the
//! needs, holds back the headroom, gives the cache what remains and refuses a
//! budget too small for the resident set, the headroom and a minimum cache.

use crate::model_backend::{BackendBudget, MemoryNeeds};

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

/// What ds4 needs to serve a model: `resident_bytes` of weights (the measured
/// [`RESIDENT_BYTES`] when `None`; another quantisation needs another amount),
/// the headroom and a minimum expert cache. ds4 counts its KV cache and
/// scratch inside the headroom, so no separate KV is declared.
#[must_use]
pub const fn ds4_needs(resident_bytes: Option<u64>) -> MemoryNeeds {
    MemoryNeeds {
        resident_bytes: match resident_bytes {
            Some(b) => b,
            None => RESIDENT_BYTES,
        },
        kv_bytes: 0,
        headroom_bytes: HEADROOM_BYTES,
        min_expert_cache_bytes: MIN_CACHE_BYTES,
    }
}

impl From<&BackendBudget> for MemoryPlan {
    /// ds4 reads `--gpu-vram` as the WHOLE GPU budget (resident weights, KV
    /// and scratch, expert cache), measured: `--gpu-vram 80` with a 38 GB
    /// cache gave 39.5 + 3.3 + 36.7 GiB.
    fn from(b: &BackendBudget) -> Self {
        Self { gpu_vram_bytes: b.total_bytes(), cache_bytes: b.expert_cache_bytes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_needs_are_the_measured_ergo_numbers() {
        let n = ds4_needs(None);
        assert_eq!(n.resident_bytes, 39 * GIB + GIB / 2);
        assert_eq!(n.headroom_bytes, 4 * GIB);
        assert_eq!(n.min_expert_cache_bytes, 4 * GIB);
        assert_eq!(n.kv_bytes, 0);
        assert_eq!(ds4_needs(Some(20 * GIB)).resident_bytes, 20 * GIB);
    }

    #[test]
    fn the_whole_granted_budget_is_gpu_vram() {
        let b = BackendBudget {
            resident_bytes: RESIDENT_BYTES,
            kv_bytes: 0,
            headroom_bytes: HEADROOM_BYTES,
            expert_cache_bytes: 36 * GIB + GIB / 2,
        };
        let p = MemoryPlan::from(&b);
        assert_eq!(p.gpu_vram_bytes, 80 * GIB);
        assert_eq!(p.cache_bytes, 36 * GIB + GIB / 2);
        assert_eq!(p.claim_bytes(), 80 * GIB);
    }
}
