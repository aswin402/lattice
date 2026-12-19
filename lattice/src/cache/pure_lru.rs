//! v0.0.11 Layer 5a / Multi-Tenant Pool (MiniMax `PureLRU` exact-LRU architecture):
//!
//! Strictly deterministic, O(1) recency-promotion & eviction exact-LRU pool backed by a
//! `BTreeMap<K, usize>` key index and slab-allocated doubly-linked list (`head` = MRU,
//! `tail` = LRU). Contains ZERO `unsafe` code and ZERO panicking unwraps.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Snapshot of `PureLruPool` hit/miss/eviction telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PureLruStats {
    pub active_entries: usize,
    pub capacity_limit: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct LruSlot<K, V> {
    key: K,
    value: V,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Deterministic O(1) exact-LRU capacity-bounded pool inspired by MiniMax `PureLRU`.
/// Bounds active multi-tenant namespaces in `LatticeProxy` and `McpServer` without OOM under
/// 1,000+ concurrent sessions while returning evicted `(K, V)` pairs cleanly for disk flushing.
pub struct PureLruPool<K: Ord + Clone, V> {
    capacity: usize,
    index: BTreeMap<K, usize>,
    slots: Vec<Option<LruSlot<K, V>>>,
    free_list: Vec<usize>,
    head: Option<usize>, // Most Recently Used (MRU)
    tail: Option<usize>, // Least Recently Used (LRU)
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<K: Ord + Clone, V> PureLruPool<K, V> {
    /// Creates a new `PureLruPool` with at least capacity `1`.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            index: BTreeMap::new(),
            slots: Vec::new(),
            free_list: Vec::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn stats(&self) -> PureLruStats {
        PureLruStats {
            active_entries: self.len(),
            capacity_limit: self.capacity,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    /// Looks up `key` mutably and promotes it to MRU (`head`) in O(1) list operations.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let Some(&idx) = self.index.get(key) else {
            self.misses += 1;
            return None;
        };
        self.hits += 1;
        self.move_to_front(idx);
        self.slots
            .get_mut(idx)
            .and_then(|s| s.as_mut())
            .map(|s| &mut s.value)
    }

    /// Peeks `key` immutably without modifying recency order or hit counters.
    pub fn peek(&self, key: &K) -> Option<&V> {
        let &idx = self.index.get(key)?;
        self.slots
            .get(idx)
            .and_then(|s| s.as_ref())
            .map(|s| &s.value)
    }

    /// Inserts `(key, value)` at MRU (`head`).
    /// - If `key` already exists, updates value in-place, promotes to MRU, and returns `None`.
    /// - If the pool is at capacity, evicts the exact LRU (`tail`) entry and returns `Some((evicted_k, evicted_v))`
    ///   so the caller can flush persistent state cleanly to disk!
    pub fn insert(&mut self, key: K, value: V) -> Option<(K, V)> {
        if let Some(&idx) = self.index.get(&key) {
            if let Some(slot) = self.slots.get_mut(idx).and_then(|s| s.as_mut()) {
                slot.value = value;
            }
            self.move_to_front(idx);
            return None;
        }

        let evicted = if self.index.len() >= self.capacity {
            self.pop_lru()
        } else {
            None
        };

        let idx = if let Some(free_idx) = self.free_list.pop() {
            free_idx
        } else {
            let next_idx = self.slots.len();
            self.slots.push(None);
            next_idx
        };

        let old_head = self.head;
        self.slots[idx] = Some(LruSlot {
            key: key.clone(),
            value,
            prev: None,
            next: old_head,
        });
        if let Some(h) = old_head {
            if let Some(h_slot) = self.slots.get_mut(h).and_then(|s| s.as_mut()) {
                h_slot.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
        self.index.insert(key, idx);
        evicted
    }

    /// Removes a specific key if present and returns its value.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let idx = self.index.remove(key)?;
        let slot = self.slots.get_mut(idx)?.take()?;
        self.unlink(idx, slot.prev, slot.next);
        self.free_list.push(idx);
        Some(slot.value)
    }

    /// Evicts and returns the exact Least Recently Used `(K, V)` entry at `tail`.
    pub fn pop_lru(&mut self) -> Option<(K, V)> {
        let tail_idx = self.tail?;
        let slot = self.slots.get_mut(tail_idx)?.take()?;
        self.index.remove(&slot.key);
        self.unlink(tail_idx, slot.prev, slot.next);
        self.free_list.push(tail_idx);
        self.evictions += 1;
        Some((slot.key, slot.value))
    }

    /// Iterates over all active values in deterministic key order.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.index
            .values()
            .filter_map(|&idx| self.slots.get(idx).and_then(|s| s.as_ref()).map(|s| &s.value))
    }

    /// Returns keys ordered strictly from MRU (`head`) to LRU (`tail`).
    pub fn keys_mru_to_lru(&self) -> Vec<K> {
        let mut out = Vec::with_capacity(self.index.len());
        let mut cur = self.head;
        let mut guard = self.index.len() + 1;
        while let Some(idx) = cur {
            if guard == 0 {
                break;
            }
            guard -= 1;
            if let Some(slot) = self.slots.get(idx).and_then(|s| s.as_ref()) {
                out.push(slot.key.clone());
                cur = slot.next;
            } else {
                break;
            }
        }
        out
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        let (prev, next) = match self.slots.get(idx).and_then(|s| s.as_ref()) {
            Some(s) => (s.prev, s.next),
            None => return,
        };
        self.unlink(idx, prev, next);

        let old_head = self.head;
        if let Some(slot) = self.slots.get_mut(idx).and_then(|s| s.as_mut()) {
            slot.prev = None;
            slot.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(h_slot) = self.slots.get_mut(h).and_then(|s| s.as_mut()) {
                h_slot.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    fn unlink(&mut self, idx: usize, prev: Option<usize>, next: Option<usize>) {
        if let Some(p) = prev {
            if let Some(p_slot) = self.slots.get_mut(p).and_then(|s| s.as_mut()) {
                p_slot.next = next;
            }
        } else if self.head == Some(idx) {
            self.head = next;
        }

        if let Some(n) = next {
            if let Some(n_slot) = self.slots.get_mut(n).and_then(|s| s.as_mut()) {
                n_slot.prev = prev;
            }
        } else if self.tail == Some(idx) {
            self.tail = prev;
        }
    }
}
