//! A persistent prefix store: prompt prefixes whose backend state is kept on
//! disk, found again by the longest matching prefix, bounded by a budget.
//!
//! [`crate::prefix_cache`] decides what a *resident* slot can rewind to. This
//! module is the other half: state that outlives the slot, the process and, on
//! the same disk, a restart. Prefill is the slow step of a large model (Ergo
//! prefills at 4.29 tokens per second on a Spark, so a 2000-token prompt that
//! is already stored saves about 466 s, arithmetic, not measured), and an agent
//! or a chat front end repeats the same system prompt on every request.
//!
//! ## What is stored
//!
//! One file per prefix, `<key>.kv`, holding a [`KvBlob`]: the backend's own
//! state for the prefix (written by [`ModelBackend::save_prefix`], read back by
//! [`ModelBackend::restore_prefix`]), the token ids it covers, the model
//! fingerprint and a SHA-256 over the whole file. The store never interprets
//! the payload and does not define a snapshot format: llama.cpp's sequence
//! state travels in the blob format of [`crate::kv_migration`], which is what a
//! KV transfer between nodes already uses.
//!
//! ## The key
//!
//! `SHA-256(model digest, backend, scope, hash of the token prefix)`. The
//! prefix hash is a chain over fixed blocks of tokens (default
//! [`DEFAULT_BLOCK_TOKENS`]), so a prompt's every block boundary has one key
//! and a lookup walks them from the longest down. A model with another digest,
//! another backend or another scope is another key: a changed model is a miss,
//! never a wrong hit.
//!
//! ## Correctness
//!
//! A hit is used only after the blob passes four checks: the file digest holds,
//! the blob's model fingerprint equals the loaded model's, the blob starts at
//! position 0, and its tokens are exactly the prompt's first `n` tokens (so a
//! hash collision cannot hand back another prompt's state). A failed check
//! deletes the file and the lookup goes on to a shorter prefix, and at last to
//! a cold prefill. The same prompt therefore gives the same continuation with
//! or without the store, which the tests assert on a deterministic backend.
//!
//! ## Privacy
//!
//! Entries are scoped by the caller's [`Namespace`] (the same opaque isolation
//! key [`crate::prefix_cache`] uses for resident slots; one per account or
//! tenant). The scope is part of the key, so a request under one scope can
//! neither hit nor, through time to first token, observe a prefix stored under
//! another. `None` is one shared scope for callers that have no tenants. The
//! blobs are not encrypted at rest: a deployment that needs that puts the
//! directory on an encrypted volume.
//!
//! ## Budget
//!
//! [`PrefixBudget`] gives the disk the store may fill and the largest entry it
//! will hold (a blob is read whole into memory to restore, so this is also the
//! memory a restore needs). `praecise_host::BudgetManager::prefix_budget`
//! produces it and reserves that memory on the node. When a new entry would
//! take the store over the disk cap, the least recently used entries go first;
//! an entry bigger than the whole cap or the entry limit is not stored.
//!
//! The store is a plain value: callers that share it between threads wrap it in
//! a mutex.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use sha2::{Digest, Sha256};

use crate::kv_migration::{KvBlob, ModelFingerprint};
use crate::model_backend::{ModelBackend, Prefill, PrefixError, SeqId};
use crate::prefix_cache::Namespace;

/// Tokens per block of the prefix hash chain.
pub const DEFAULT_BLOCK_TOKENS: usize = 256;

const EXT: &str = "kv";

/// What the store may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixBudget {
    /// Disk the store may fill, in bytes.
    pub disk_bytes: u64,
    /// The largest entry, in bytes; also the memory one restore needs.
    pub max_entry_bytes: u64,
}

/// Whether to restore a stored prefix or prefill it again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreDecision {
    /// Read the stored state back.
    Restore,
    /// Prefill the tokens again; the read would cost more.
    Recompute,
}

/// Measured rates the cost model needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestoreRates {
    /// Bytes per second a restore moves end to end (read, decode, import into
    /// the context). Measure it with a real restore. The raw storage read
    /// rate of the hardware probe is an upper bound and overstates it: on the
    /// Spark the probe read 7.55 GB/s while a 2.94 GB restore took about 6.1 s.
    pub restore_bytes_per_s: f64,
    /// Prompt tokens per second this model prefills at (measured or configured).
    pub prefill_tokens_per_s: f64,
    /// Restore only when its time is below recompute time times this. Below 1.0
    /// demands a clear win.
    pub safety_margin: f64,
}

/// What [`PrefixStore::lookup`] does with a stored prefix.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RestorePolicy {
    /// Always restore a hit.
    Always,
    /// Never restore; the store only records.
    Never,
    /// Restore when [`restore_decision`] says so. Without rates (see
    /// [`PrefixStore::with_rates`]) a hit is restored, since nothing says
    /// otherwise.
    #[default]
    CostModel,
}

/// Pure cost model: restore only if the load time is below the recompute time
/// times `rates.safety_margin`. Unusable rates (zero, negative or not finite)
/// give [`RestoreDecision::Restore`], the behaviour without a model.
#[must_use]
pub fn restore_decision(state_bytes: u64, prefix_tokens: usize, rates: &RestoreRates) -> RestoreDecision {
    let ok = |x: f64| x.is_finite() && x > 0.0;
    if !ok(rates.restore_bytes_per_s) || !ok(rates.prefill_tokens_per_s) || !ok(rates.safety_margin) {
        return RestoreDecision::Restore;
    }
    let load = state_bytes as f64 / rates.restore_bytes_per_s;
    let recompute = prefix_tokens as f64 / rates.prefill_tokens_per_s;
    if load < recompute * rates.safety_margin {
        RestoreDecision::Restore
    } else {
        RestoreDecision::Recompute
    }
}

/// Whether to write a prefix that was just computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveDecision {
    /// Export the state and write it.
    Save,
    /// Leave it: later hits would not repay the write.
    Skip,
}

/// Measured rates and the expectation the save side of the cost model needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaveRates {
    /// Bytes per second a save moves end to end (export from the context and
    /// write). Measure it with a real save.
    pub save_bytes_per_s: f64,
    /// Bytes of saved state one prompt token takes for this model and
    /// context, measured from a real entry.
    pub state_bytes_per_token: f64,
    /// Later requests expected to hit the entry before it is evicted.
    pub expected_hits: f64,
}

/// Pure cost model for the write: save only if the time the expected hits
/// save is more than the time the save takes plus `displaced_s`, the time
/// later requests lose because entries were evicted to make room.
///
/// One hit saves the recompute time times `restore.safety_margin`, less the
/// load time. Where that is not positive no number of hits repays a save, so
/// the answer is [`SaveDecision::Skip`] whatever `expected_hits` is. Unusable
/// rates (zero, negative or not finite) give [`SaveDecision::Save`], the
/// behaviour without a model.
#[must_use]
pub fn save_decision(prefix_tokens: usize, restore: &RestoreRates, save: &SaveRates, displaced_s: f64) -> SaveDecision {
    let ok = |x: f64| x.is_finite() && x > 0.0;
    if !ok(restore.restore_bytes_per_s)
        || !ok(restore.prefill_tokens_per_s)
        || !ok(restore.safety_margin)
        || !ok(save.save_bytes_per_s)
        || !ok(save.state_bytes_per_token)
        || !(save.expected_hits.is_finite() && save.expected_hits >= 0.0)
    {
        return SaveDecision::Save;
    }
    let bytes = prefix_tokens as f64 * save.state_bytes_per_token;
    let load = bytes / restore.restore_bytes_per_s;
    let recompute = prefix_tokens as f64 / restore.prefill_tokens_per_s;
    let per_hit = recompute * restore.safety_margin - load;
    if per_hit <= 0.0 {
        return SaveDecision::Skip;
    }
    let write = bytes / save.save_bytes_per_s;
    let lost = if displaced_s.is_finite() { displaced_s.max(0.0) } else { 0.0 };
    if save.expected_hits * per_hit > write + lost { SaveDecision::Save } else { SaveDecision::Skip }
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    bytes: u64,
    tick: u64,
}

/// The on-disk store. See the module docs.
#[derive(Debug)]
pub struct PrefixStore {
    dir: PathBuf,
    budget: PrefixBudget,
    block: usize,
    index: HashMap<[u8; 32], Entry>,
    used: u64,
    clock: u64,
    policy: RestorePolicy,
    rates: Option<RestoreRates>,
    skipped: u64,
    save: Option<SaveRates>,
    unsaved: u64,
}

impl PrefixStore {
    /// Open `dir` (created if missing) and index the entries in it, oldest
    /// file first so the eviction order survives a restart.
    ///
    /// # Errors
    /// When the directory cannot be created or read.
    pub fn open(dir: impl Into<PathBuf>, budget: PrefixBudget) -> io::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        let mut found = Vec::new();
        for item in std::fs::read_dir(&dir)? {
            let item = item?;
            let path = item.path();
            if path.extension().and_then(|e| e.to_str()) != Some(EXT) {
                continue;
            }
            let Some(key) = path.file_stem().and_then(|s| s.to_str()).and_then(parse_key) else { continue };
            let meta = item.metadata()?;
            found.push((meta.modified().ok(), key, meta.len()));
        }
        found.sort_by_key(|f| f.0);
        let mut store = Self { dir, budget, block: DEFAULT_BLOCK_TOKENS, index: HashMap::new(), used: 0, clock: 0, policy: RestorePolicy::default(), rates: None, skipped: 0, save: None, unsaved: 0 };
        for (_, key, bytes) in found {
            store.clock += 1;
            store.index.insert(key, Entry { bytes, tick: store.clock });
            store.used += bytes;
        }
        store.evict_to(store.budget.disk_bytes);
        Ok(store)
    }

    /// Set the restore policy (default [`RestorePolicy::CostModel`]).
    #[must_use]
    pub const fn with_policy(mut self, policy: RestorePolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Set the measured rates the cost model uses.
    #[must_use]
    pub const fn with_rates(mut self, rates: RestoreRates) -> Self {
        self.rates = Some(rates);
        self
    }

    /// Hits that [`lookup`](Self::lookup) left unrestored because the policy
    /// chose to recompute.
    #[must_use]
    pub const fn skipped_by_policy(&self) -> u64 {
        self.skipped
    }

    /// Set the measured rates the save side of the cost model uses. Without
    /// them, or without [`with_rates`](Self::with_rates), every checkpoint is
    /// written, as before.
    #[must_use]
    pub const fn with_save_rates(mut self, save: SaveRates) -> Self {
        self.save = Some(save);
        self
    }

    /// Checkpoints [`prefill_cached`] left unwritten because the cost model
    /// said later hits would not repay the write.
    #[must_use]
    pub const fn unsaved_by_policy(&self) -> u64 {
        self.unsaved
    }

    /// Whether a prefix of `tokens` tokens is worth writing. Entries the write
    /// would evict are not priced here: the store does not know what a later
    /// request would have saved by them.
    fn wants_save(&mut self, tokens: usize) -> bool {
        let (Some(restore), Some(save)) = (self.rates, self.save) else { return true };
        if self.policy == RestorePolicy::Always {
            return true;
        }
        let keep = self.policy != RestorePolicy::Never && save_decision(tokens, &restore, &save, 0.0) == SaveDecision::Save;
        if !keep {
            self.unsaved += 1;
        }
        keep
    }

    fn wants_restore(&self, bytes: u64, tokens: usize) -> bool {
        match self.policy {
            RestorePolicy::Always => true,
            RestorePolicy::Never => false,
            RestorePolicy::CostModel => {
                self.rates.is_none_or(|r| restore_decision(bytes, tokens, &r) == RestoreDecision::Restore)
            }
        }
    }

    /// Hash prefixes in blocks of `tokens` (at least 1). Entries written with
    /// another block size are never found, which is a miss, not an error.
    #[must_use]
    pub fn with_block_tokens(mut self, tokens: usize) -> Self {
        self.block = tokens.max(1);
        self
    }

    /// Tokens per hash block.
    #[must_use]
    pub const fn block_tokens(&self) -> usize {
        self.block
    }

    /// Entries held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the store holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Bytes held on disk.
    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.used
    }

    fn path_of(&self, key: &[u8; 32]) -> PathBuf {
        self.dir.join(format!("{}.{EXT}", hex::encode(key)))
    }

    fn remove(&mut self, key: &[u8; 32]) {
        if let Some(e) = self.index.remove(key) {
            self.used = self.used.saturating_sub(e.bytes);
        }
        let _ = std::fs::remove_file(self.path_of(key));
    }

    fn evict_to(&mut self, limit: u64) {
        while self.used > limit {
            let Some((&oldest, _)) = self.index.iter().min_by_key(|(_, e)| e.tick) else { break };
            self.remove(&oldest);
        }
    }

    /// Store `blob` under `key`. Returns whether it was kept: an entry above
    /// the entry limit or the whole disk cap is refused. Older entries are
    /// evicted, least recently used first, to make room.
    ///
    /// # Errors
    /// When the file cannot be written.
    pub fn put(&mut self, key: [u8; 32], blob: &[u8]) -> io::Result<bool> {
        let bytes = blob.len() as u64;
        if bytes > self.budget.max_entry_bytes || bytes > self.budget.disk_bytes {
            return Ok(false);
        }
        self.remove(&key);
        self.evict_to(self.budget.disk_bytes - bytes);
        let path = self.path_of(&key);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, blob)?;
        std::fs::rename(&tmp, &path)?;
        self.clock += 1;
        self.index.insert(key, Entry { bytes, tick: self.clock });
        self.used += bytes;
        Ok(true)
    }

    /// Whether `key` is held.
    #[must_use]
    pub fn contains(&self, key: &[u8; 32]) -> bool {
        self.index.contains_key(key)
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Vec<u8>> {
        self.index.get(key)?;
        match std::fs::read(self.path_of(key)) {
            Ok(b) => {
                self.clock += 1;
                if let Some(e) = self.index.get_mut(key) {
                    e.tick = self.clock;
                }
                Some(b)
            }
            Err(_) => {
                self.remove(key);
                None
            }
        }
    }

    /// The keys of every full-block prefix of `tokens` shorter than `tokens`
    /// itself, as `(length, key)`, shortest first. A prompt always keeps at
    /// least one token to prefill, so the logits of its last token exist.
    #[must_use]
    pub fn prefix_keys(&self, model: &[u8; 32], backend: &str, scope: &Namespace, tokens: &[i32]) -> Vec<(usize, [u8; 32])> {
        let mut chain = chain_start();
        let mut out = Vec::new();
        for (i, block) in tokens.chunks_exact(self.block).enumerate() {
            let end = (i + 1) * self.block;
            chain = chain_next(&chain, block);
            if end < tokens.len() {
                out.push((end, key_of(model, backend, scope, &chain, end)));
            }
        }
        out
    }

    /// The longest stored prefix of `tokens` that passes every check in the
    /// module docs and that the [`RestorePolicy`] wants restored: its length
    /// and its blob. A prefix the policy skips is kept in the store.
    pub fn lookup(&mut self, model: &[u8; 32], backend: &str, scope: &Namespace, tokens: &[i32]) -> Option<(usize, Vec<u8>)> {
        for (n, key) in self.prefix_keys(model, backend, scope, tokens).into_iter().rev() {
            let Some(entry) = self.index.get(&key) else { continue };
            if !self.wants_restore(entry.bytes, n) {
                self.skipped += 1;
                continue;
            }
            let Some(bytes) = self.get(&key) else { continue };
            let sound = KvBlob::decode(&bytes).is_ok_and(|b| {
                b.model == ModelFingerprint(*model) && b.base_pos == 0 && b.tokens.len() == n && b.tokens == tokens[..n]
            });
            if sound {
                return Some((n, bytes));
            }
            self.remove(&key);
        }
        None
    }
}

fn parse_key(stem: &str) -> Option<[u8; 32]> {
    hex::decode(stem).ok()?.try_into().ok()
}

fn chain_start() -> [u8; 32] {
    Sha256::digest(b"prefix-store/chain").into()
}

fn chain_next(prev: &[u8; 32], block: &[i32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(prev);
    for t in block {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn key_of(model: &[u8; 32], backend: &str, scope: &Namespace, chain: &[u8; 32], len: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"prefix-store/key");
    h.update(model);
    h.update((backend.len() as u64).to_le_bytes());
    h.update(backend.as_bytes());
    h.update(scope.as_bytes());
    h.update(chain);
    h.update((len as u64).to_le_bytes());
    h.finalize().into()
}

/// What [`prefill_cached`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedPrefill {
    /// How the prefill ended.
    pub outcome: Prefill,
    /// Prompt tokens restored from the store instead of prefilled.
    pub restored: usize,
    /// Prefix lengths written to the store by this call.
    pub saved: Vec<usize>,
}

/// Bring sequence `seq` of `backend` to exactly `tokens`, using the store.
///
/// With a hit, the longest stored prefix is restored and only the rest is
/// prefilled. On a miss the prompt is prefilled in pieces and the state at the
/// checkpoints is stored: the block boundary at or below `stable_hint` (the
/// length of the part of the prompt that repeats across requests, for example
/// the system prompt) and the longest block boundary. A backend that cannot
/// save or restore ([`PrefixError::Unsupported`]), or a restore that fails, is
/// not an error: the prompt is prefilled whole, as without the store. A
/// backend with no [`ModelBackend::model_digest`] bypasses the store.
///
/// # Errors
/// [`PrefixError::Backend`] when the backend's own prefill fails and
/// [`PrefixError::Store`] when a file cannot be written.
pub fn prefill_cached<B: ModelBackend>(
    store: &mut PrefixStore,
    backend: &mut B,
    seq: SeqId,
    scope: &Namespace,
    tokens: &[i32],
    stable_hint: Option<usize>,
    cancel: &AtomicBool,
) -> Result<CachedPrefill, PrefixError<B::Error>> {
    let whole = |backend: &mut B| -> Result<CachedPrefill, PrefixError<B::Error>> {
        let outcome = backend.prefill(seq, tokens, cancel).map_err(PrefixError::Backend)?;
        Ok(CachedPrefill { outcome, restored: 0, saved: Vec::new() })
    };
    let Some(model) = backend.model_digest() else { return whole(backend) };
    let name = B::kind().as_str();

    if let Some((n, blob)) = store.lookup(&model, name, scope, tokens) {
        match backend.restore_prefix(seq, &blob) {
            Ok(held) if held.len() == n => {
                let outcome = backend.prefill_suffix(seq, &tokens[n..], cancel)?;
                return Ok(CachedPrefill { outcome, restored: n, saved: Vec::new() });
            }
            // A failed or odd restore leaves the sequence in an unknown
            // state; the cold path below starts it again.
            Ok(_) | Err(_) => {}
        }
    }

    let keys = store.prefix_keys(&model, name, scope, tokens);
    let mut points: Vec<usize> = Vec::new();
    if let Some(hint) = stable_hint {
        let at = hint.min(tokens.len().saturating_sub(1)) / store.block * store.block;
        if at > 0 {
            points.push(at);
        }
    }
    if let Some(&(longest, _)) = keys.last() {
        points.push(longest);
    }
    points.sort_unstable();
    points.dedup();
    points.retain(|p| keys.iter().any(|(n, k)| n == p && !store.contains(k)));
    points.retain(|p| store.wants_save(*p));
    if points.is_empty() {
        return whole(backend);
    }

    let mut at = 0;
    let mut saved = Vec::new();
    for &p in &points {
        let seg = &tokens[at..p];
        let outcome = if at == 0 {
            backend.prefill(seq, seg, cancel).map_err(PrefixError::Backend)?
        } else {
            match backend.prefill_suffix(seq, seg, cancel) {
                Ok(o) => o,
                Err(PrefixError::Unsupported) => return whole(backend),
                Err(e) => return Err(e),
            }
        };
        if outcome == Prefill::Cancelled {
            return Ok(CachedPrefill { outcome, restored: 0, saved });
        }
        at = p;
        match backend.save_prefix(seq, &tokens[..p]) {
            Ok(blob) => {
                let key = keys.iter().find(|(n, _)| *n == p).map(|(_, k)| *k).unwrap_or_default();
                if store.put(key, &blob)? {
                    saved.push(p);
                }
            }
            Err(PrefixError::Unsupported) => {}
            Err(PrefixError::Store(e)) => return Err(PrefixError::Store(e)),
            // A save that failed costs the entry, not the request.
            Err(_) => {}
        }
    }
    let outcome = match backend.prefill_suffix(seq, &tokens[at..], cancel) {
        Ok(o) => o,
        Err(PrefixError::Unsupported) => return whole(backend),
        Err(e) => return Err(e),
    };
    Ok(CachedPrefill { outcome, restored: 0, saved })
}

/// The directory a store lives in, for logs.
impl PrefixStore {
    /// The directory holding the entries.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::model_backend::fake::FakeBackend;
    use crate::model_backend::{BackendBudget, ModelBackend, ModelSpec, SampleParams};

    static NEVER: AtomicBool = AtomicBool::new(false);
    const PARAMS: SampleParams = SampleParams { temperature: 0.0, top_p: 1.0, min_p: 0.0 };

    fn budget() -> PrefixBudget {
        PrefixBudget { disk_bytes: 1 << 20, max_entry_bytes: 1 << 20 }
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("prefix-store-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn backend(digest: u8) -> FakeBackend {
        let spec = ModelSpec { max_sequences: 2, context_size: 64, ..ModelSpec::new("no-such-file.gguf") };
        let n = FakeBackend::needs(&spec).unwrap();
        let b = BackendBudget {
            resident_bytes: n.resident_bytes,
            kv_bytes: n.kv_bytes,
            headroom_bytes: n.headroom_bytes,
            expert_cache_bytes: 0,
        };
        FakeBackend::load(&spec, &b).unwrap().with_model_digest([digest; 32])
    }

    fn prompt(n: usize, tail: i32) -> Vec<i32> {
        let mut t: Vec<i32> = (0..n as i32).map(|i| i % 200 + 1).collect();
        t.push(tail);
        t
    }

    /// Decode `n` steps greedily; returns the tokens and the final state.
    fn continuation(be: &mut FakeBackend, n: usize) -> (Vec<i32>, u64) {
        let mut rng = 1;
        let mut out = Vec::new();
        for _ in 0..n {
            let t = be.sample(0, &PARAMS, &mut rng);
            out.push(t);
            be.decode(&[(0, t)]).unwrap();
        }
        (out, be.state_digest(0))
    }

    fn store(name: &str) -> PrefixStore {
        PrefixStore::open(dir(name), budget()).unwrap().with_block_tokens(8)
    }

    #[test]
    fn a_restored_prefix_continues_byte_identically_to_a_cold_run() {
        let scope = Namespace::of(Some("tenant-a"));
        let toks = prompt(40, 7);

        let mut cold = backend(1);
        cold.prefill(0, &toks, &NEVER).unwrap();
        let want = continuation(&mut cold, 12);

        let mut st = store("identical");
        let mut first = backend(1);
        let r1 = prefill_cached(&mut st, &mut first, 0, &scope, &toks, None, &NEVER).unwrap();
        assert_eq!((r1.restored, r1.saved.clone()), (0, vec![40]));
        assert_eq!(continuation(&mut first, 12), want);

        let mut second = backend(1);
        let r2 = prefill_cached(&mut st, &mut second, 0, &scope, &toks, None, &NEVER).unwrap();
        assert_eq!(r2.restored, 40);
        assert_eq!(second.stats().prefill_tokens, 1, "only the tail was prefilled");
        assert_eq!(continuation(&mut second, 12), want);
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn the_longest_shared_prefix_is_used_and_another_question_still_hits() {
        let scope = Namespace::of(Some("t"));
        let mut st = store("longest");
        let a = prompt(40, 1);
        let mut b = a.clone();
        b.truncate(30);
        b.extend([9, 9, 9, 9, 9, 9, 9, 9, 9, 9]);

        let mut be = backend(1);
        // the first 24 tokens are the stable part of both prompts
        prefill_cached(&mut st, &mut be, 0, &scope, &a, Some(30), &NEVER).unwrap();
        let mut cold = backend(1);
        cold.prefill(0, &b, &NEVER).unwrap();
        let want = continuation(&mut cold, 6);

        let mut again = backend(1);
        let r = prefill_cached(&mut st, &mut again, 0, &scope, &b, None, &NEVER).unwrap();
        assert_eq!(r.restored, 24, "the 24-token block boundary below the divergence");
        assert_eq!(continuation(&mut again, 6), want);
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn a_corrupted_blob_is_a_miss_and_is_deleted() {
        let scope = Namespace::of(None);
        let toks = prompt(24, 3);
        let mut st = store("corrupt");
        let mut be = backend(1);
        prefill_cached(&mut st, &mut be, 0, &scope, &toks, None, &NEVER).unwrap();
        assert_eq!(st.len(), 1);
        let key = st.prefix_keys(&[1; 32], "llama.cpp", &scope, &toks).last().unwrap().1;
        let path = st.path_of(&key);
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xff;
        std::fs::write(&path, bytes).unwrap();

        let mut cold = backend(1);
        cold.prefill(0, &toks, &NEVER).unwrap();
        let want = continuation(&mut cold, 5);
        let mut again = backend(1);
        let r = prefill_cached(&mut st, &mut again, 0, &scope, &toks, None, &NEVER).unwrap();
        assert_eq!(r.restored, 0, "a corrupted blob is never restored");
        assert_eq!(continuation(&mut again, 5), want);
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn a_blob_with_the_right_digest_but_other_tokens_is_not_a_hit() {
        let scope = Namespace::of(None);
        let toks = prompt(24, 3);
        let mut st = store("tokens");
        let mut be = backend(1);
        prefill_cached(&mut st, &mut be, 0, &scope, &toks, None, &NEVER).unwrap();
        let key = st.prefix_keys(&[1; 32], "llama.cpp", &scope, &toks).last().unwrap().1;
        // a well-formed blob of another prompt written under this prompt's key
        let mut other = toks.clone();
        other[3] = 99;
        let mut o = backend(1);
        o.prefill(0, &other[..24], &NEVER).unwrap();
        let forged = o.save_prefix(0, &other[..24]).unwrap();
        st.put(key, &forged).unwrap();
        assert!(st.lookup(&[1; 32], "llama.cpp", &scope, &toks).is_none());
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn a_changed_model_digest_is_a_miss() {
        let scope = Namespace::of(None);
        let toks = prompt(24, 3);
        let mut st = store("model");
        let mut be = backend(1);
        prefill_cached(&mut st, &mut be, 0, &scope, &toks, None, &NEVER).unwrap();
        let mut other = backend(2);
        let r = prefill_cached(&mut st, &mut other, 0, &scope, &toks, None, &NEVER).unwrap();
        assert_eq!(r.restored, 0);
        assert_eq!(st.len(), 2, "the other model stores its own entry");
        // and the blob itself is refused by a backend with a different digest
        let mut held = backend(1);
        held.prefill(0, &toks[..24], &NEVER).unwrap();
        let blob = held.save_prefix(0, &toks[..24]).unwrap();
        assert!(other.restore_prefix(0, &blob).is_err());
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn scopes_never_share_entries() {
        let a = Namespace::of(Some("account-a"));
        let b = Namespace::of(Some("account-b"));
        let toks = prompt(24, 3);
        let mut st = store("scope");
        let mut be = backend(1);
        prefill_cached(&mut st, &mut be, 0, &a, &toks, None, &NEVER).unwrap();
        let mut other = backend(1);
        assert_eq!(prefill_cached(&mut st, &mut other, 0, &b, &toks, None, &NEVER).unwrap().restored, 0);
        let mut same = backend(1);
        assert_eq!(prefill_cached(&mut st, &mut same, 0, &a, &toks, None, &NEVER).unwrap().restored, 24);
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn the_disk_cap_evicts_the_least_recently_used() {
        let scope = Namespace::of(None);
        let mut be = backend(1);
        let one = {
            let t = prompt(8, 1);
            be.prefill(0, &t[..8], &NEVER).unwrap();
            be.save_prefix(0, &t[..8]).unwrap().len() as u64
        };
        let mut st = PrefixStore::open(dir("lru"), PrefixBudget { disk_bytes: one * 2 + one / 2, max_entry_bytes: one * 2 })
            .unwrap()
            .with_block_tokens(8);
        let (a, b, c) = (vec![1; 9], vec![2; 9], vec![3; 9]);
        for (i, t) in [&a, &b].into_iter().enumerate() {
            let mut x = backend(1);
            x.prefill(0, &t[..8], &NEVER).unwrap();
            let blob = x.save_prefix(0, &t[..8]).unwrap();
            let key = st.prefix_keys(&[1; 32], "llama.cpp", &scope, t)[0].1;
            assert!(st.put(key, &blob).unwrap(), "entry {i}");
        }
        // touch a, so b is the least recently used
        assert!(st.lookup(&[1; 32], "llama.cpp", &scope, &a).is_some());
        let mut x = backend(1);
        x.prefill(0, &c[..8], &NEVER).unwrap();
        let blob = x.save_prefix(0, &c[..8]).unwrap();
        let kc = st.prefix_keys(&[1; 32], "llama.cpp", &scope, &c)[0].1;
        assert!(st.put(kc, &blob).unwrap());
        assert!(st.used_bytes() <= one * 2 + one / 2);
        assert!(st.lookup(&[1; 32], "llama.cpp", &scope, &a).is_some());
        assert!(st.lookup(&[1; 32], "llama.cpp", &scope, &b).is_none(), "b was evicted");
        assert!(st.lookup(&[1; 32], "llama.cpp", &scope, &c).is_some());
        // an entry over the entry limit is refused
        assert!(!st.put([7; 32], &vec![0; (one * 3) as usize]).unwrap());
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn entries_survive_a_reopen() {
        let scope = Namespace::of(None);
        let toks = prompt(24, 3);
        let d = dir("reopen");
        let mut st = PrefixStore::open(&d, budget()).unwrap().with_block_tokens(8);
        let mut be = backend(1);
        prefill_cached(&mut st, &mut be, 0, &scope, &toks, None, &NEVER).unwrap();
        drop(st);
        let mut st = PrefixStore::open(&d, budget()).unwrap().with_block_tokens(8);
        let mut again = backend(1);
        assert_eq!(prefill_cached(&mut st, &mut again, 0, &scope, &toks, None, &NEVER).unwrap().restored, 24);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_backend_that_cannot_save_prefills_whole() {
        // the fake with its digest removed bypasses the store
        let scope = Namespace::of(None);
        let toks = prompt(24, 3);
        let mut st = store("bypass");
        let mut be = backend(1).without_prefix_support();
        let r = prefill_cached(&mut st, &mut be, 0, &scope, &toks, None, &NEVER).unwrap();
        assert_eq!((r.restored, r.saved.len()), (0, 0));
        assert_eq!(be.position(0), 25);
        assert!(st.is_empty());
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn a_short_prompt_keeps_a_token_to_prefill() {
        let scope = Namespace::of(None);
        let st = store("short");
        // 16 tokens with 8-token blocks: only the first block boundary is below the end
        let keys = st.prefix_keys(&[1; 32], "llama.cpp", &scope, &prompt(15, 1));
        assert_eq!(keys.iter().map(|k| k.0).collect::<Vec<_>>(), vec![8]);
        assert!(st.prefix_keys(&[1; 32], "llama.cpp", &scope, &[1, 2, 3]).is_empty());
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn cost_model_matches_the_measured_cases_of_5_dec_2026() {
        // Measured on 5 Dec 2026, GB10 Spark, Qwen3 4B Q4_K_M: 20000 tokens
        // cold 4.77 s (4194 tok/s); a hit took 6.11 s for a 2.94 GB state, so
        // the end-to-end restore moved about 0.48 GB/s.
        let spark4b = RestoreRates { restore_bytes_per_s: 0.48e9, prefill_tokens_per_s: 4194.0, safety_margin: 1.0 };
        assert_eq!(restore_decision(2_940_000_000, 19_968, &spark4b), RestoreDecision::Recompute);
        // The raw probe rate (7.55 GB/s) would have said Restore for the same
        // state: it overstates the restore, which is why it is not the input.
        let raw = RestoreRates { restore_bytes_per_s: 7.55e9, ..spark4b };
        assert_eq!(restore_decision(2_940_000_000, 19_968, &raw), RestoreDecision::Restore);
        // Ergo-like prefill of 4 tok/s with a state of about 1 GB (the size is
        // an assumption, not a measurement): 20000 tokens take 5000 s.
        let ergo = RestoreRates { restore_bytes_per_s: 0.48e9, prefill_tokens_per_s: 4.0, safety_margin: 1.0 };
        assert_eq!(restore_decision(1_000_000_000, 20_000, &ergo), RestoreDecision::Restore);
    }

    #[test]
    fn save_model_matches_the_measured_cases_of_5_dec_2026() {
        // Same run as above, Qwen3 4B on the Spark. 2,000 tokens: cold 0.24 s,
        // a hit 0.57 s, a miss with its save 0.79 s, a 264 MB state. 20,000
        // tokens: cold 4.77 s, hit 6.11 s, miss with save 11.86 s, 2.94 GB.
        // A hit was slower than the cold run at both lengths, so no number of
        // hits repays the save.
        let restore = RestoreRates { restore_bytes_per_s: 0.48e9, prefill_tokens_per_s: 4194.0, safety_margin: 1.0 };
        let save = SaveRates { save_bytes_per_s: 0.41e9, state_bytes_per_token: 147_000.0, expected_hits: 1e6 };
        assert_eq!(save_decision(2_000, &restore, &save, 0.0), SaveDecision::Skip);
        assert_eq!(save_decision(20_000, &restore, &save, 0.0), SaveDecision::Skip);
        // A model that prefills at 4 tokens a second: 20,000 tokens take
        // 5,000 s to recompute and about 6 s to load, so one hit repays it.
        let slow = RestoreRates { prefill_tokens_per_s: 4.0, ..restore };
        assert_eq!(save_decision(20_000, &slow, &SaveRates { expected_hits: 1.0, ..save }, 0.0), SaveDecision::Save);
        // No hit expected: the write is all cost.
        assert_eq!(save_decision(20_000, &slow, &SaveRates { expected_hits: 0.0, ..save }, 0.0), SaveDecision::Skip);
    }

    #[test]
    fn save_model_edges() {
        // 1,000 tokens of 1 MB each: 1 GB. Load 1 s, recompute 2 s, so a hit
        // saves 1 s; the write takes 2 s.
        let restore = RestoreRates { restore_bytes_per_s: 1e9, prefill_tokens_per_s: 500.0, safety_margin: 1.0 };
        let save = SaveRates { save_bytes_per_s: 0.5e9, state_bytes_per_token: 1e6, expected_hits: 2.0 };
        // two hits save 2 s, which is not more than the 2 s write
        assert_eq!(save_decision(1_000, &restore, &save, 0.0), SaveDecision::Skip);
        assert_eq!(save_decision(1_000, &restore, &SaveRates { expected_hits: 2.5, ..save }, 0.0), SaveDecision::Save);
        // what the evicted entries would have saved counts against it
        assert_eq!(save_decision(1_000, &restore, &SaveRates { expected_hits: 2.5, ..save }, 1.0), SaveDecision::Skip);
        // unusable rates fall back to saving
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(save_decision(1_000, &restore, &SaveRates { save_bytes_per_s: bad, ..save }, 0.0), SaveDecision::Save);
        }
    }

    #[test]
    fn a_save_that_would_not_repay_is_not_written() {
        let rates = RestoreRates { restore_bytes_per_s: 0.48e9, prefill_tokens_per_s: 4194.0, safety_margin: 1.0 };
        let save = SaveRates { save_bytes_per_s: 0.41e9, state_bytes_per_token: 147_000.0, expected_hits: 100.0 };
        let scope = Namespace::of(Some("tenant-a"));
        let mut st = store("unsaved").with_rates(rates).with_save_rates(save);
        let mut be = backend(1);
        let p = prompt(40, 1);
        let r = prefill_cached(&mut st, &mut be, 0, &scope, &p, None, &NEVER).unwrap();
        assert!(r.saved.is_empty());
        assert!(st.is_empty());
        assert!(st.unsaved_by_policy() > 0);
        let _ = std::fs::remove_dir_all(st.dir());

        // without the save rates the same call writes, as before
        let mut st = store("saved").with_rates(rates);
        let mut be = backend(1);
        let r = prefill_cached(&mut st, &mut be, 0, &scope, &p, None, &NEVER).unwrap();
        assert!(!r.saved.is_empty());
        let _ = std::fs::remove_dir_all(st.dir());
    }

    #[test]
    fn cost_model_edges() {
        let r = RestoreRates { restore_bytes_per_s: 1e9, prefill_tokens_per_s: 1000.0, safety_margin: 0.5 };
        // load 1 s, recompute 2 s: 1 < 2 * 0.5 is false at the margin.
        assert_eq!(restore_decision(1_000_000_000, 2000, &r), RestoreDecision::Recompute);
        assert_eq!(restore_decision(900_000_000, 2000, &r), RestoreDecision::Restore);
        // Unusable rates fall back to restoring.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let b = RestoreRates { prefill_tokens_per_s: bad, ..r };
            assert_eq!(restore_decision(u64::MAX, 1, &b), RestoreDecision::Restore);
        }
    }

    fn saved_prefix(name: &str) -> (PrefixStore, Vec<i32>, [u8; 32], Namespace) {
        let mut s = store(name);
        let mut be = backend(1);
        let toks = prompt(40, 7);
        let ns = Namespace::default();
        let cancel = AtomicBool::new(false);
        prefill_cached(&mut s, &mut be, 0, &ns, &toks, None, &cancel).unwrap();
        (s, toks, [1; 32], ns)
    }

    #[test]
    fn the_policy_gates_the_lookup() {
        let (s, toks, m, ns) = saved_prefix("policy");
        let name = FakeBackend::kind().as_str();
        let mut s = s;
        assert!(s.lookup(&m, name, &ns, &toks).is_some(), "default policy without rates restores");
        s.policy = RestorePolicy::Never;
        assert!(s.lookup(&m, name, &ns, &toks).is_none());
        assert!(s.skipped_by_policy() >= 1);
        s.policy = RestorePolicy::Always;
        assert!(s.lookup(&m, name, &ns, &toks).is_some());
        // Cost model: tiny restore rate makes the stored state not worth it,
        // and the entry stays for a later, different decision.
        s.policy = RestorePolicy::CostModel;
        s.rates = Some(RestoreRates { restore_bytes_per_s: 1.0, prefill_tokens_per_s: 1e9, safety_margin: 1.0 });
        let held = s.len();
        assert!(s.lookup(&m, name, &ns, &toks).is_none());
        assert_eq!(s.len(), held);
        s.rates = Some(RestoreRates { restore_bytes_per_s: 1e12, prefill_tokens_per_s: 1.0, safety_margin: 1.0 });
        assert!(s.lookup(&m, name, &ns, &toks).is_some());
    }
}
