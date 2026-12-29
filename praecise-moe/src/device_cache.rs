//! Byte-bounded device projection cache, shared by CUDA and wgpu.
//! Each backend owns its buffers. Never use host addresses as identities.
use crate::compute::Weight;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

struct Entry<T> {
    buffer: Arc<T>,
    bytes: u64,
    tick: u64,
}

pub(crate) struct DeviceCache<T> {
    limit: u64,
    used: u64,
    tick: u64,
    entries: HashMap<u64, Entry<T>>,
}

impl<T> DeviceCache<T> {
    pub(crate) fn from_env() -> Self {
        let bytes = std::env::var("PRAECISE_MOE_DEVICE_CACHE_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        Self::new(bytes)
    }

    fn new(limit: u64) -> Self {
        Self {
            limit,
            used: 0,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    pub(crate) fn get(
        &mut self,
        key: Option<u64>,
        weight: &Weight<'_>,
        upload: impl FnOnce(&[f32]) -> T,
    ) -> Arc<T> {
        let (m, k) = weight.dim();
        let bytes = (m as u64).saturating_mul(k as u64).saturating_mul(4);
        self.get_or_upload(key, bytes, || {
            let dense = match weight {
                Weight::Dense(w) => match w.as_slice() {
                    Some(slice) => Cow::Borrowed(slice),
                    None => Cow::Owned(w.iter().copied().collect()),
                },
                Weight::Quant(q) => Cow::Owned(q.dequantize()),
            };
            upload(&dense)
        })
    }

    pub(crate) fn get_or_upload(
        &mut self,
        key: Option<u64>,
        bytes: u64,
        upload: impl FnOnce() -> T,
    ) -> Arc<T> {
        let key = key.filter(|_| bytes != 0 && bytes <= self.limit);
        self.tick = self.tick.wrapping_add(1);
        if let Some(id) = key {
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.tick = self.tick;
                return entry.buffer.clone();
            }
            // Evict before upload so a new resident need not fit twice.
            while self.used > self.limit - bytes {
                let oldest = *self.entries.iter().min_by_key(|(_, e)| e.tick).unwrap().0;
                self.used -= self.entries.remove(&oldest).unwrap().bytes;
            }
        }
        let buffer = Arc::new(upload());

        if let Some(id) = key {
            self.entries.insert(
                id,
                Entry {
                    buffer: buffer.clone(),
                    bytes,
                    tick: self.tick,
                },
            );
            self.used += bytes;
        }
        buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuses_hot_projections_and_never_caches_anonymous_inputs() {
        let w = ndarray::array![[1f32, 2.], [3., 4.]];
        let w = Weight::Dense(w.t());
        let mut c = DeviceCache::new(32);
        let a = c.get(Some(1), &w, |v| v.to_vec());
        assert_eq!(*a, [1., 3., 2., 4.]);
        c.get(Some(2), &w, |v| v.to_vec());
        let hit = c.get(Some(1), &w, |_| panic!("uploaded twice"));
        assert!(Arc::ptr_eq(&a, &hit));
        c.get(Some(3), &w, |v| v.to_vec());
        assert!(!c.entries.contains_key(&2));
        assert_eq!(c.used, 32);
        for _ in 0..2 {
            assert_eq!(*c.get(None, &w, |_| vec![9.]), [9.]);
        }
        let mut tiny = DeviceCache::new(15);
        tiny.get(Some(1), &w, |_| ());
        assert_eq!(tiny.used, 0);
    }
}
