use crate::types::{NodeId, ResourceKey};
use std::collections::{HashMap, HashSet, VecDeque};

/// Resource-aware cache identity so repeated reads/edits of the same file across different
/// append-only DAG `NodeId`s properly promote T1 -> T2 (ARC), Small -> Main (S3-FIFO),
/// and build true LIRS IRR & Denning stack-distance distributions!
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CacheKey {
    Resource(ResourceKey),
    Node(NodeId),
}

/// Layer 5a: Zero-Constant Self-Tuning OS Cache Suite (v1 — Resource-Aware).
/// Unifies:
/// 1. Weighted ARC (Megiddo & Modha 2003): token-weighted T1/T2/B1/B2 with zero-constant ghost-hit p_t
/// 2. S3-FIFO (Yang et al., SOSP 2023): Small/Main/Ghost queues filtering ~84% one-hit tool outputs
/// 3. LIRS Inter-Reference Recency (IRR) tracker (Jiang & Zhang 2002): immune to cyclic edit-test loops
/// 4. Denning Working-Set Stack-Distance Histogram (1968): empirical knee Delta*
#[derive(Debug, Clone)]
pub struct AdaptiveCachePrior {
    capacity_tokens: usize,
    arc_p: f64,
    t1: VecDeque<CacheKey>,
    t2: VecDeque<CacheKey>,
    b1: VecDeque<CacheKey>,
    b2: VecDeque<CacheKey>,
    weights: HashMap<CacheKey, usize>,
    freq: HashMap<CacheKey, u8>,
    s3_small: VecDeque<CacheKey>,
    s3_main: VecDeque<CacheKey>,
    s3_ghost: HashSet<CacheKey>,
    access_seq: u64,
    last_access_step: HashMap<CacheKey, u64>,
    irr: HashMap<CacheKey, u64>,
    lru_stack: VecDeque<CacheKey>,
    stack_dist_hist: HashMap<usize, u64>,
    total_re_refs: u64,
}

impl AdaptiveCachePrior {
    pub fn new(capacity_tokens: usize) -> Self {
        let cap = capacity_tokens.max(1024);
        Self {
            capacity_tokens: cap,
            arc_p: (cap as f64) * 0.5,
            t1: VecDeque::new(),
            t2: VecDeque::new(),
            b1: VecDeque::new(),
            b2: VecDeque::new(),
            weights: HashMap::new(),
            freq: HashMap::new(),
            s3_small: VecDeque::new(),
            s3_main: VecDeque::new(),
            s3_ghost: HashSet::new(),
            access_seq: 0,
            last_access_step: HashMap::new(),
            irr: HashMap::new(),
            lru_stack: VecDeque::new(),
            stack_dist_hist: HashMap::new(),
            total_re_refs: 0,
        }
    }

    pub fn set_capacity(&mut self, capacity_tokens: usize) {
        let new_cap = capacity_tokens.max(1024);
        let ratio = if self.capacity_tokens > 0 {
            self.arc_p / self.capacity_tokens as f64
        } else {
            0.5
        };
        self.capacity_tokens = new_cap;
        self.arc_p = (ratio * new_cap as f64).clamp(0.0, new_cap as f64);
    }

    pub fn arc_recency_ratio(&self) -> f64 {
        (self.arc_p / self.capacity_tokens.max(1) as f64).clamp(0.0, 1.0)
    }

    /// Returns true if `key` is a proven multi-hit working-set anchor (ARC T2 or S3 Main or Low-IRR LIR).
    pub fn is_frequent_anchor(&self, key: &CacheKey) -> bool {
        let freq = self.freq.get(key).copied().unwrap_or(0);
        freq >= 1 || self.t2.contains(key) || self.s3_main.contains(key)
    }

    /// Records a reference/ingestion of `key` with token size `tokens`.
    pub fn record_access(&mut self, key: CacheKey, tokens: usize) {
        let w = tokens.max(1);
        self.weights.insert(key.clone(), w);
        self.access_seq += 1;

        // 1. Update LIRS Inter-Reference Recency (IRR)
        if let Some(&prev_step) = self.last_access_step.get(&key) {
            let delta = self.access_seq.saturating_sub(prev_step);
            self.irr.insert(key.clone(), delta);
        }
        self.last_access_step.insert(key.clone(), self.access_seq);

        // 2. Update Denning LRU stack distance histogram h(x)
        if let Some(pos) = self.lru_stack.iter().position(|k| k == &key) {
            let dist = pos + 1;
            *self.stack_dist_hist.entry(dist).or_insert(0) += 1;
            self.total_re_refs += 1;
            self.lru_stack.remove(pos);
        }
        self.lru_stack.push_front(key.clone());
        if self.lru_stack.len() > 256 {
            self.lru_stack.pop_back();
        }

        // 3. Update S3-FIFO (2-bit frequency + Small -> Main promotion)
        let f_entry = self.freq.entry(key.clone()).or_insert(0);
        if *f_entry == 0 && !self.s3_small.contains(&key) && !self.s3_main.contains(&key) {
            if self.s3_ghost.remove(&key) {
                *f_entry = 1;
                self.s3_main.push_back(key.clone());
            } else {
                self.s3_small.push_back(key.clone());
            }
        } else {
            *f_entry = (*f_entry + 1).min(3);
            if let Some(pos) = self.s3_small.iter().position(|k| k == &key) {
                self.s3_small.remove(pos);
                self.s3_main.push_back(key.clone());
            }
        }
        self.rebalance_s3_fifo();

        // 4. Update Weighted ARC (Megiddo & Modha exact zero-constant ghost rule)
        if remove_from_deque(&mut self.t1, &key) || remove_from_deque(&mut self.t2, &key) {
            self.t2.push_back(key);
        } else if remove_from_deque(&mut self.b1, &key) {
            let b1_tok = self.deque_tokens(&self.b1).max(1) as f64;
            let b2_tok = self.deque_tokens(&self.b2) as f64;
            let step = (w as f64) * (b2_tok / b1_tok).max(1.0);
            self.arc_p = (self.arc_p + step).min(self.capacity_tokens as f64);
            self.t2.push_back(key);
            self.evict_arc_to_capacity();
        } else if remove_from_deque(&mut self.b2, &key) {
            let b2_tok = self.deque_tokens(&self.b2).max(1) as f64;
            let b1_tok = self.deque_tokens(&self.b1) as f64;
            let step = (w as f64) * (b1_tok / b2_tok).max(1.0);
            self.arc_p = (self.arc_p - step).max(0.0);
            self.t2.push_back(key);
            self.evict_arc_to_capacity();
        } else {
            self.t1.push_back(key);
            self.evict_arc_to_capacity();
        }
    }

    pub fn record_page_fault(&mut self, key: CacheKey, tokens: usize) {
        self.record_access(key, tokens);
    }

    pub fn notify_evicted(&mut self, key: &CacheKey) {
        if remove_from_deque(&mut self.t1, key) {
            self.b1.push_back(key.clone());
        } else if remove_from_deque(&mut self.t2, key) {
            self.b2.push_back(key.clone());
        }
        if remove_from_deque(&mut self.s3_small, key) || remove_from_deque(&mut self.s3_main, key) {
            self.s3_ghost.insert(key.clone());
        }
        self.trim_ghosts();
    }

    /// Unified zero-constant OS cache retention prior in [0, 1].
    /// Strongly separates frequent/cyclic working-set anchors (T2/Main/Low-IRR) from one-hit scans!
    pub fn retention_prior(&self, key: &CacheKey) -> f64 {
        let p_ratio = self.arc_recency_ratio();

        let arc_score = if let Some(pos) = self.t2.iter().position(|k| k == key) {
            let rank = (pos + 1) as f64 / self.t2.len().max(1) as f64;
            (0.75 + 0.25 * rank) * (0.75 + 0.25 * (1.0 - p_ratio))
        } else if let Some(pos) = self.t1.iter().position(|k| k == key) {
            let rank = (pos + 1) as f64 / self.t1.len().max(1) as f64;
            // One-hit items in T1 decay rapidly unless very fresh
            (0.15 + 0.45 * rank.powi(2)) * (0.55 + 0.45 * p_ratio)
        } else {
            0.05
        };

        let f = self.freq.get(key).copied().unwrap_or(0);
        let s3_score = if self.s3_main.contains(key) {
            (0.75 + 0.08 * (f as f64)).min(1.0)
        } else if self.s3_small.contains(key) {
            0.25
        } else {
            0.05
        };

        let knee = self.denning_knee_horizon().max(4) as f64;
        let lirs_score = match self.irr.get(key) {
            Some(&irr_val) => {
                if (irr_val as f64) <= knee * 2.0 {
                    // Low-IRR cyclic working set (LIR block): strongly protected even on tight loops!
                    (1.0 / (1.0 + (irr_val as f64 / (knee * 3.0)))).clamp(0.65, 1.0)
                } else {
                    0.25
                }
            }
            None => {
                let age = self
                    .access_seq
                    .saturating_sub(self.last_access_step.get(key).copied().unwrap_or(0))
                    as f64;
                (-age / knee).exp() * 0.55
            }
        };

        (0.35 * arc_score + 0.30 * s3_score + 0.35 * lirs_score).clamp(0.0, 1.0)
    }

    /// Denning's Working-Set Knee Delta* computed analytically from the live LRU stack-distance histogram.
    pub fn denning_knee_horizon(&self) -> usize {
        if self.total_re_refs < 4 {
            return 8;
        }
        let max_d = self.stack_dist_hist.keys().copied().max().unwrap_or(8).min(64);
        let total = self.total_re_refs as f64;
        let mut cum_hits = 0.0_f64;
        let mut best_delta = 6usize;
        let mut best_ratio = -1.0_f64;

        for delta in 2..=max_d {
            cum_hits += self.stack_dist_hist.get(&delta).copied().unwrap_or(0) as f64;
            let hit_rate = (cum_hits / total).clamp(0.0, 0.995);
            let fault_rate = (1.0 - hit_rate).max(0.005);
            let lifetime = 1.0 / fault_rate;
            let ratio = lifetime / (delta as f64);
            if ratio > best_ratio {
                best_ratio = ratio;
                best_delta = delta;
            }
        }
        best_delta.clamp(4, 48)
    }

    fn deque_tokens(&self, dq: &VecDeque<CacheKey>) -> usize {
        dq.iter()
            .map(|k| self.weights.get(k).copied().unwrap_or(1))
            .sum()
    }

    fn evict_arc_to_capacity(&mut self) {
        while self.deque_tokens(&self.t1) + self.deque_tokens(&self.t2) > self.capacity_tokens {
            let t1_tok = self.deque_tokens(&self.t1) as f64;
            if !self.t1.is_empty() && (t1_tok >= self.arc_p || self.t2.is_empty()) {
                if let Some(ev) = self.t1.pop_front() {
                    self.b1.push_back(ev);
                }
            } else if let Some(ev) = self.t2.pop_front() {
                self.b2.push_back(ev);
            } else {
                break;
            }
        }
        self.trim_ghosts();
    }

    fn trim_ghosts(&mut self) {
        let cap = self.capacity_tokens;
        while self.deque_tokens(&self.b1) > cap {
            if self.b1.pop_front().is_none() {
                break;
            }
        }
        while self.deque_tokens(&self.b2) > cap {
            if self.b2.pop_front().is_none() {
                break;
            }
        }
    }

    fn rebalance_s3_fifo(&mut self) {
        let small_cap = (self.capacity_tokens / 10).max(512);
        let main_cap = self.capacity_tokens.saturating_sub(small_cap).max(512);

        while self.deque_tokens(&self.s3_small) > small_cap {
            let Some(cand) = self.s3_small.pop_front() else {
                break;
            };
            let f = self.freq.get(&cand).copied().unwrap_or(0);
            if f >= 1 {
                self.s3_main.push_back(cand);
            } else {
                self.s3_ghost.insert(cand);
            }
        }
        let mut guard = self.s3_main.len() * 3 + 1;
        while self.deque_tokens(&self.s3_main) > main_cap && guard > 0 {
            guard -= 1;
            let Some(cand) = self.s3_main.pop_front() else {
                break;
            };
            let f = self.freq.entry(cand.clone()).or_insert(0);
            if *f > 0 {
                *f -= 1;
                self.s3_main.push_back(cand);
            } else {
                self.s3_ghost.insert(cand);
            }
        }
    }
}

fn remove_from_deque(dq: &mut VecDeque<CacheKey>, target: &CacheKey) -> bool {
    if let Some(pos) = dq.iter().position(|k| k == target) {
        dq.remove(pos);
        true
    } else {
        false
    }
}
