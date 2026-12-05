//! The node's memory budget, and the one place it is split.
//!
//! A node has one memory budget for models. [`BudgetManager`] owns it: it is
//! the ledger [`Engines`](crate::Engines) admit models against ([`Budget`]),
//! and it is the only code that decides how a backend's share is divided into
//! resident weights, KV cache, expert cache and headroom. A backend declares
//! what it needs ([`MemoryNeeds`]); [`BudgetManager::grant`] hands it a
//! [`BackendBudget`] and reserves the whole of it on the node. Nothing else
//! computes a backend's memory settings: ds4's `--gpu-vram` is
//! `BackendBudget::total_bytes`, derived from the grant.
//!
//! The split is the one ds4 has always used: the resident weights, the KV
//! cache and the headroom are held first; a backend that has an expert cache
//! (its needs name a minimum above zero) gets everything that remains, in
//! whole MiB; a backend without one gets exactly what it needs. A share that
//! cannot hold the needs and the minimum cache is refused, not squeezed: a
//! cache too small to hold the experts a token needs thrashes the SSD.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use praecise_runtime::model_backend::{BackendBudget, MemoryNeeds};
use praecise_runtime::prefix_store::PrefixBudget;

use crate::engines::Budget;
use crate::{Error, Result};

/// Expert caches are whole MiB: ds4 takes the cache as a size and rounds it
/// itself.
const CACHE_GRANULE: u64 = 1 << 20;

/// The ledger id under which the prefix store's staging memory is reserved.
pub const PREFIX_CACHE_ID: &str = "prefix-cache";

/// The memory ledger of one node: reserved per model, split per backend.
#[derive(Debug)]
pub struct BudgetManager {
    total: u64,
    reserved: Mutex<HashMap<String, u64>>,
}

impl BudgetManager {
    /// A budget of `total` bytes, none reserved.
    #[must_use]
    pub fn new(total: u64) -> Arc<Self> {
        Arc::new(Self { total, reserved: Mutex::new(HashMap::new()) })
    }

    /// The node's whole budget.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Bytes not yet reserved.
    #[must_use]
    pub fn free(&self) -> u64 {
        self.total.saturating_sub(self.reserved.lock().values().sum())
    }

    /// Split `offered` bytes for the backend of `model_id` by `needs`.
    ///
    /// # Errors
    /// [`Error::OverBudget`] when `offered` is below the needs plus the
    /// minimum expert cache.
    pub fn split(model_id: &str, offered: u64, needs: &MemoryNeeds) -> Result<BackendBudget> {
        let floor = needs.floor_bytes();
        let over = || Error::OverBudget { model_id: model_id.to_string(), needed: floor, free: offered };
        if floor == u64::MAX || offered < floor {
            return Err(over());
        }
        let expert_cache_bytes = if needs.min_expert_cache_bytes == 0 {
            0
        } else {
            let spare = offered - needs.fixed_bytes();
            spare - spare % CACHE_GRANULE
        };
        Ok(BackendBudget {
            resident_bytes: needs.resident_bytes,
            kv_bytes: needs.kv_bytes,
            headroom_bytes: needs.headroom_bytes,
            expert_cache_bytes,
        })
    }

    /// Give `model_id` its share: `cap` bytes at most (`None` offers
    /// everything not reserved by another model), split by `needs`, and
    /// reserve the whole of it. A model that asks again replaces its own
    /// earlier share.
    ///
    /// # Errors
    /// [`Error::OverBudget`] when what is on offer cannot hold the needs.
    pub fn grant(&self, model_id: &str, needs: &MemoryNeeds, cap: Option<u64>) -> Result<BackendBudget> {
        let mut r = self.reserved.lock();
        let others: u64 = r.iter().filter(|(k, _)| k.as_str() != model_id).map(|(_, v)| *v).sum();
        let free = self.total.saturating_sub(others);
        let offered = cap.map_or(free, |c| c.min(free));
        let budget = Self::split(model_id, offered, needs)?;
        r.insert(model_id.to_string(), budget.total_bytes());
        Ok(budget)
    }

    /// The budget of the prefix store (`praecise_runtime::prefix_store`): the
    /// disk it may fill, `disk_bytes`, and the memory one restore needs,
    /// `staging_bytes`. The staging memory is reserved on the node under
    /// [`PREFIX_CACHE_ID`] like a model's share; entries larger than it are not
    /// stored, since they could not be read back. Asking again replaces the
    /// earlier reservation; [`Budget::give_back`] with the same id releases it.
    ///
    /// # Errors
    /// [`Error::OverBudget`] when `staging_bytes` is more than the node has free.
    pub fn prefix_budget(&self, disk_bytes: u64, staging_bytes: u64) -> Result<PrefixBudget> {
        let mut r = self.reserved.lock();
        let others: u64 = r.iter().filter(|(k, _)| k.as_str() != PREFIX_CACHE_ID).map(|(_, v)| *v).sum();
        let free = self.total.saturating_sub(others);
        if staging_bytes > free {
            return Err(Error::OverBudget { model_id: PREFIX_CACHE_ID.to_string(), needed: staging_bytes, free });
        }
        r.insert(PREFIX_CACHE_ID.to_string(), staging_bytes);
        Ok(PrefixBudget { disk_bytes, max_entry_bytes: staging_bytes.min(disk_bytes) })
    }

    /// Bytes reserved by `model_id`.
    #[must_use]
    pub fn reserved_by(&self, model_id: &str) -> u64 {
        self.reserved.lock().get(model_id).copied().unwrap_or(0)
    }
}

impl Budget for BudgetManager {
    fn reserve(&self, model_id: &str, bytes: u64) -> Result<()> {
        let mut r = self.reserved.lock();
        let free = self.total.saturating_sub(r.values().sum());
        if bytes > free {
            return Err(Error::OverBudget { model_id: model_id.to_string(), needed: bytes, free });
        }
        r.insert(model_id.to_string(), bytes);
        Ok(())
    }

    fn give_back(&self, model_id: &str) {
        self.reserved.lock().remove(model_id);
    }
}

#[cfg(test)]
mod tests {
    use praecise_runtime::ds4::{MemoryPlan, ds4_needs};
    use praecise_runtime::model_backend::ModelSpec;
    use praecise_runtime::model_backend::fake::FakeBackend;
    use praecise_runtime::model_backend::ModelBackend;

    use super::*;

    const GIB: u64 = 1 << 30;

    /// The plan ds4 was given before the split moved here: `plan_memory` as it
    /// stood, kept verbatim as the reference the manager must reproduce.
    fn legacy_plan_memory(budget_bytes: u64, resident_bytes: Option<u64>) -> Option<(u64, u64)> {
        const RESIDENT_BYTES: u64 = 39 * GIB + GIB / 2;
        const HEADROOM_BYTES: u64 = 4 * GIB;
        const MIN_CACHE_BYTES: u64 = 4 * GIB;
        let resident = resident_bytes.unwrap_or(RESIDENT_BYTES);
        let needed = resident.saturating_add(HEADROOM_BYTES).saturating_add(MIN_CACHE_BYTES);
        let spare = budget_bytes.checked_sub(resident.saturating_add(HEADROOM_BYTES))?;
        if spare < MIN_CACHE_BYTES || needed == u64::MAX {
            return None;
        }
        let cache = spare & !((1 << 20) - 1);
        Some((resident.saturating_add(HEADROOM_BYTES).saturating_add(cache), cache))
    }

    fn ds4_plan(budget: u64, resident: Option<u64>) -> Option<(u64, u64)> {
        let m = BudgetManager::new(budget);
        let b = m.grant("ergo", &ds4_needs(resident), None).ok()?;
        let p = MemoryPlan::from(&b);
        Some((p.gpu_vram_bytes, p.cache_bytes))
    }

    #[test]
    fn the_ergo_case_is_the_number_ds4_was_measured_with() {
        // 80 GiB node: 39.5 resident + 4 headroom + 36.5 cache, all of it --gpu-vram
        let m = BudgetManager::new(80 * GIB);
        let b = m.grant("ergo", &ds4_needs(None), None).unwrap();
        assert_eq!(b.resident_bytes, 39 * GIB + GIB / 2);
        assert_eq!(b.headroom_bytes, 4 * GIB);
        assert_eq!(b.expert_cache_bytes, 36 * GIB + GIB / 2);
        assert_eq!(b.kv_bytes, 0);
        let p = MemoryPlan::from(&b);
        assert_eq!(p.gpu_vram_bytes, 80 * GIB);
        assert_eq!(p.cache_bytes, 36 * GIB + GIB / 2);
        assert_eq!(p.claim_bytes(), 80 * GIB);
        assert_eq!(m.free(), 0);
        assert_eq!(m.reserved_by("ergo"), 80 * GIB);
    }

    #[test]
    fn the_manager_reproduces_plan_memory_for_every_budget() {
        let mut budgets = vec![0, 1, 43 * GIB, 47 * GIB + GIB / 2 - 1, 47 * GIB + GIB / 2, 47 * GIB + GIB / 2 + 1];
        budgets.extend([60 * GIB, 80 * GIB, 80 * GIB + 12345, 90 * GIB, 100 * GIB, 121 * GIB, u64::MAX]);
        for resident in [None, Some(0), Some(20 * GIB), Some(60 * GIB), Some(u64::MAX - 1), Some(u64::MAX)] {
            for &budget in &budgets {
                assert_eq!(
                    ds4_plan(budget, resident),
                    legacy_plan_memory(budget, resident),
                    "budget {budget}, resident {resident:?}"
                );
            }
        }
    }

    #[test]
    fn a_budget_that_cannot_hold_a_cache_is_refused_with_the_floor() {
        let floor = ds4_needs(None).floor_bytes();
        assert_eq!(floor, 47 * GIB + GIB / 2);
        let m = BudgetManager::new(floor - 1);
        let e = m.grant("ergo", &ds4_needs(None), None).unwrap_err();
        assert!(matches!(e, Error::OverBudget { needed, free, .. } if needed == floor && free == floor - 1), "{e}");
        assert_eq!(m.free(), floor - 1, "a refused grant reserves nothing");
        assert!(BudgetManager::new(floor).grant("ergo", &ds4_needs(None), None).is_ok());
    }

    #[test]
    fn the_cache_is_whole_mebibytes_and_takes_all_that_remains() {
        let b = BudgetManager::split("ergo", 80 * GIB + 12345, &ds4_needs(None)).unwrap();
        assert_eq!(b.expert_cache_bytes % (1 << 20), 0);
        let a = BudgetManager::split("ergo", 90 * GIB, &ds4_needs(None)).unwrap();
        let c = BudgetManager::split("ergo", 100 * GIB, &ds4_needs(None)).unwrap();
        assert_eq!(c.expert_cache_bytes - a.expert_cache_bytes, 10 * GIB);
    }

    #[test]
    fn a_backend_without_an_expert_cache_gets_exactly_what_it_needs() {
        let needs = FakeBackend::needs(&ModelSpec::new("none.gguf")).unwrap();
        assert_eq!(needs.min_expert_cache_bytes, 0);
        let m = BudgetManager::new(100 * GIB);
        let b = m.grant("small", &needs, None).unwrap();
        assert_eq!(b.expert_cache_bytes, 0);
        assert_eq!(b.total_bytes(), needs.fixed_bytes());
        assert_eq!(m.free(), 100 * GIB - needs.fixed_bytes());
    }

    #[test]
    fn a_cap_limits_the_share_and_models_share_the_node() {
        let m = BudgetManager::new(100 * GIB);
        let small = MemoryNeeds { resident_bytes: 10 * GIB, kv_bytes: GIB, headroom_bytes: GIB, min_expert_cache_bytes: 0 };
        m.grant("a", &small, None).unwrap();
        assert_eq!(m.free(), 88 * GIB);
        // ds4 capped at 60 GiB of what is left
        let b = m.grant("ergo", &ds4_needs(None), Some(60 * GIB)).unwrap();
        assert_eq!(b.total_bytes(), 60 * GIB);
        assert_eq!(m.free(), 28 * GIB);
        // not enough left for a second ergo
        assert!(matches!(m.grant("ergo2", &ds4_needs(None), None), Err(Error::OverBudget { .. })));
        // a re-grant replaces the model's own share
        let again = m.grant("ergo", &ds4_needs(None), None).unwrap();
        assert_eq!(again.total_bytes(), 88 * GIB);
        m.give_back("ergo");
        m.give_back("a");
        assert_eq!(m.free(), 100 * GIB);
    }

    #[test]
    fn the_ledger_still_admits_by_bytes() {
        let m = BudgetManager::new(10 * GIB);
        m.reserve("x", 6 * GIB).unwrap();
        assert!(matches!(m.reserve("y", 5 * GIB), Err(Error::OverBudget { needed, free, .. }) if needed == 5 * GIB && free == 4 * GIB));
        m.give_back("x");
        assert_eq!(m.free(), 10 * GIB);
        assert_eq!(m.total(), 10 * GIB);
    }

    #[test]
    fn a_granted_budget_loads_a_backend_and_a_short_one_does_not() {
        let spec = ModelSpec::new("none.gguf");
        let needs = FakeBackend::needs(&spec).unwrap();
        let m = BudgetManager::new(needs.floor_bytes());
        let b = m.grant("fake", &needs, None).unwrap();
        let backend = FakeBackend::load(&spec, &b).unwrap();
        assert_eq!(backend.budget(), b);
        let short = BackendBudget { resident_bytes: b.resident_bytes - 1, ..b };
        assert!(FakeBackend::load(&spec, &short).is_err());
    }

    #[test]
    fn the_prefix_store_reserves_its_staging_memory_on_the_node() {
        let m = BudgetManager::new(10 * GIB);
        let b = m.prefix_budget(50 * GIB, 2 * GIB).unwrap();
        assert_eq!((b.disk_bytes, b.max_entry_bytes), (50 * GIB, 2 * GIB));
        assert_eq!(m.reserved_by(PREFIX_CACHE_ID), 2 * GIB);
        assert_eq!(m.free(), 8 * GIB);
        // a model sees only what is left; asking again replaces the reservation
        assert_eq!(m.prefix_budget(GIB, GIB).unwrap().max_entry_bytes, GIB);
        assert_eq!(m.free(), 9 * GIB);
        assert!(m.prefix_budget(GIB, 11 * GIB).is_err());
        assert_eq!(m.reserved_by(PREFIX_CACHE_ID), GIB, "a refused ask changes nothing");
        // staging is clamped by the disk cap
        assert_eq!(m.prefix_budget(GIB / 2, GIB).unwrap().max_entry_bytes, GIB / 2);
        m.give_back(PREFIX_CACHE_ID);
        assert_eq!(m.free(), 10 * GIB);
    }
}
