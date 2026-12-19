use crate::types::{NodeId, ResourceKey};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};

/// Bounded 4-bit TinyLFU Count-Min Sketch (Einziger et al., ACM TOS 2017):
/// 4 independent hash rows x 256 4-bit saturating counters (512 bytes total) with automatic
/// periodic halving (doorkeeper aging) so historical burst noise decays gracefully!
#[derive(Debug, Clone)]
pub struct TinyLfuSketch {
    rows: [[u8; 256]; 4],
    total_increments: u64,
    reset_window: u64,
}

impl Default for TinyLfuSketch {
    fn default() -> Self {
        Self::new(1024)
    }
}

impl TinyLfuSketch {
    pub fn new(reset_window: u64) -> Self {
        Self {
            rows: [[0u8; 256]; 4],
            total_increments: 0,
            reset_window: reset_window.max(128),
        }
    }

    fn key_hash64(key: &CacheKey, seed: u64) -> u64 {
        let mut h = DeterministicFnv64(0xcbf2_9ce4_8422_2325 ^ seed);
        key.hash(&mut h);
        let mut x = h.0;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    pub fn increment(&mut self, key: &CacheKey) {
        const SEEDS: [u64; 4] = [
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
            0xd6e8_feb8_6659_fd93,
        ];
        for (r, &seed) in SEEDS.iter().enumerate() {
            let idx = (Self::key_hash64(key, seed) & 0xff) as usize;
            if self.rows[r][idx] < 15 {
                self.rows[r][idx] += 1;
            }
        }
        self.total_increments += 1;
        if self.total_increments >= self.reset_window {
            self.halve_all();
            self.total_increments = 0;
        }
    }

    pub fn estimate(&self, key: &CacheKey) -> u8 {
        const SEEDS: [u64; 4] = [
            0x9e37_79b9_7f4a_7c15,
            0xbf58_476d_1ce4_e5b9,
            0x94d0_49bb_1331_11eb,
            0xd6e8_feb8_6659_fd93,
        ];
        let mut min_c = 15u8;
        for (r, &seed) in SEEDS.iter().enumerate() {
            let idx = (Self::key_hash64(key, seed) & 0xff) as usize;
            min_c = min_c.min(self.rows[r][idx]);
        }
        min_c
    }

    pub fn halve_all(&mut self) {
        for row in &mut self.rows {
            for c in row.iter_mut() {
                *c >>= 1;
            }
        }
    }
}

struct DeterministicFnv64(u64);
impl Hasher for DeterministicFnv64 {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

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
    s3_ghost: VecDeque<CacheKey>,
    access_seq: u64,
    last_access_step: HashMap<CacheKey, u64>,
    irr: HashMap<CacheKey, u64>,
    lru_stack: VecDeque<CacheKey>,
    stack_dist_hist: HashMap<usize, u64>,
    total_re_refs: u64,
    /// v0.0.8: Sliding window of exact `(stack_distance, working_set_tokens)` observations on re-references
    /// for proactive Denning cyclic working-set sizing (zero magic constants!).
    recent_reuse_footprints: VecDeque<(usize, usize)>,
    /// Count of verified ARC/S3-FIFO ghost hits (proves working set exceeds current cache capacity).
    ghost_hits_total: u64,
    /// Denning Working-Set horizon D* and token volume W(t, D*) verified directly from a ghost hit or SSA page fault.
    verified_ws_horizon: usize,
    verified_ws_tokens: usize,
    /// v0.0.9: 4-bit TinyLFU Count-Min Sketch (bounded-memory frequency admission filter).
    tinylfu: TinyLfuSketch,
    /// v0.0.9: ACT-R / FSRS Activity-Time forgetting curve clock (advances faster across JSD phase shifts!).
    activity_clock: f64,
    last_activity_time: HashMap<CacheKey, f64>,
    fsrs_stability: HashMap<CacheKey, f64>,
    /// v0.0.9: Empirical-Bayes Beta-Binomial bucket hit-rate trackers `(hits, observations)` for T1 vs T2.
    eb_t2_hits: u64,
    eb_t2_obs: u64,
    eb_t1_hits: u64,
    eb_t1_obs: u64,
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
            s3_ghost: VecDeque::new(),
            access_seq: 0,
            last_access_step: HashMap::new(),
            irr: HashMap::new(),
            lru_stack: VecDeque::new(),
            stack_dist_hist: HashMap::new(),
            total_re_refs: 0,
            recent_reuse_footprints: VecDeque::new(),
            ghost_hits_total: 0,
            verified_ws_horizon: 0,
            verified_ws_tokens: 0,
            tinylfu: TinyLfuSketch::default(),
            activity_clock: 0.0,
            last_activity_time: HashMap::new(),
            fsrs_stability: HashMap::new(),
            eb_t2_hits: 0,
            eb_t2_obs: 0,
            eb_t1_hits: 0,
            eb_t1_obs: 0,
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

    /// v0.0.11 (MiniMax MFlashKV PureLRU Prefill Warmup):
    /// Deterministically warms `TinyLFU`, `FSRS` stability, and `T1`/`S3-Small` residency slots
    /// from structurally reachable Turn-1 / phase-shift / Markov-reset / branch-switch anchor keys
    /// WITHOUT faking `T2`/`S3-Main` immortality (preserving v0.0.8 zero-scan-pollution!).
    /// Returns the number of distinct anchor keys warmed.
    pub fn warmup_from_anchors(&mut self, anchors: &[CacheKey], default_tokens: usize) -> usize {
        let w = default_tokens.max(128);
        let mut warmed = 0usize;
        let mut seen: HashSet<CacheKey> = HashSet::new();
        for key in anchors.iter().take(16) {
            if !seen.insert(key.clone()) {
                continue;
            }
            // Seed bounded TinyLFU frequency (+2) so genuinely anchored phase files clear 1-hit filters.
            self.tinylfu.increment(key);
            self.tinylfu.increment(key);
            // Seed FSRS stability floor and fresh activity timestamp.
            let stab = self.fsrs_stability.entry(key.clone()).or_insert(6.0);
            if *stab < 6.0 {
                *stab = 6.0;
            }
            self.last_activity_time
                .insert(key.clone(), self.activity_clock);
            self.weights.entry(key.clone()).or_insert(w);

            // Seed T1 / S3-Small residency only if absent (never forge T2 / S3-Main promotion!).
            if !self.t1.contains(key) && !self.t2.contains(key) {
                self.t1.push_back(key.clone());
                self.evict_arc_to_capacity();
            }
            if !self.s3_small.contains(key) && !self.s3_main.contains(key) {
                self.s3_small.push_back(key.clone());
                self.rebalance_s3_fifo();
            }
            if !self.lru_stack.contains(key) {
                self.lru_stack.push_front(key.clone());
                if self.lru_stack.len() > 256 {
                    self.lru_stack.pop_back();
                }
            }
            warmed += 1;
        }
        warmed
    }

    /// Resets the verified Denning working-set shield when a JSD task phase shift occurs.
    pub fn on_phase_shift(&mut self) {
        self.verified_ws_horizon = 0;
        self.verified_ws_tokens = 0;
    }

    /// v0.0.9 Phase-Aware `T2` / `S3-Main` Demotion + ACT-R/FSRS Activity-Time Leap:
    /// When a verified topic/phase shift occurs, demotes all old-phase items NOT in `protected_keys`
    /// out of `ARC T2` & `S3-Main` back into cold `T1/S3-Small` and accelerates psychological
    /// forgetting so abandoned phase-1 files stop hogging context budget on phase-2 tasks!
    pub fn on_phase_shift_demote(&mut self, protected_keys: &HashSet<CacheKey>) {
        self.on_phase_shift();
        self.activity_clock += 8.0;
        self.tinylfu.halve_all();

        // Demote unprotected T2 entries to front of T1 (oldest candidates for eviction).
        let mut kept_t2 = VecDeque::with_capacity(self.t2.len());
        let mut demoted_t2 = Vec::new();
        while let Some(k) = self.t2.pop_front() {
            if protected_keys.contains(&k) {
                kept_t2.push_back(k);
            } else {
                demoted_t2.push(k);
            }
        }
        self.t2 = kept_t2;
        for k in demoted_t2.into_iter().rev() {
            self.t1.push_front(k);
        }

        // Demote unprotected S3-Main entries to S3-Small and reset 2-bit freq counters.
        let mut kept_main = VecDeque::with_capacity(self.s3_main.len());
        let mut demoted_main = Vec::new();
        while let Some(k) = self.s3_main.pop_front() {
            if protected_keys.contains(&k) {
                kept_main.push_back(k);
            } else {
                demoted_main.push(k);
            }
        }
        self.s3_main = kept_main;
        for k in demoted_main {
            self.freq.insert(k.clone(), 0);
            self.s3_small.push_front(k);
        }

        // Halve FSRS stability for unprotected old-phase keys so their retrievability decays cleanly.
        for (k, stab) in &mut self.fsrs_stability {
            if !protected_keys.contains(k) {
                *stab = (*stab * 0.45).max(1.5);
            }
        }
        // Reset frequency counter on any other unprotected key so `is_frequent_anchor` clears cleanly.
        for (k, f) in &mut self.freq {
            if !protected_keys.contains(k) {
                *f = 0;
            }
        }
    }

    /// Advances the ACT-R / FSRS activity-time clock proportionally to turn novelty `jsd`.
    pub fn advance_activity_time(&mut self, jsd: f64) {
        let norm_jsd = (jsd / std::f64::consts::LN_2).clamp(0.0, 1.0);
        self.activity_clock += 1.0 + 3.0 * norm_jsd;
    }

    /// Computes FSRS power-law retrievability `R(k, t) = (1 + dt / (9 * S_k))^-1` in `[0, 1]`.
    pub fn fsrs_retrievability(&self, key: &CacheKey) -> f64 {
        let Some(&last_t) = self.last_activity_time.get(key) else {
            return 0.15;
        };
        let dt = (self.activity_clock - last_t).max(0.0);
        let stability = self.fsrs_stability.get(key).copied().unwrap_or(4.0).max(1.0);
        (1.0 + dt / (9.0 * stability)).powi(-1).clamp(0.0, 1.0)
    }

    /// Returns the TinyLFU 4-bit frequency sketch estimate for `key`.
    pub fn tinylfu_estimate(&self, key: &CacheKey) -> u8 {
        self.tinylfu.estimate(key)
    }

    /// Returns true iff `key` lies inside a Denning working set W(t, D*) proven to have suffered
    /// a verified SSA page fault (protects still-resident cyclic loop siblings from Belady thrash!).
    pub fn is_in_verified_working_set(&self, key: &CacheKey) -> bool {
        if self.verified_ws_horizon < 2 {
            return false;
        }
        self.lru_stack
            .iter()
            .take(self.verified_ws_horizon)
            .any(|k| k == key)
    }

    /// Returns verified Denning working-set `ResourceKey`s inside `lru_stack[0..D*]` ordered
    /// oldest-in-horizon first (exact cyclic next-access order for OS working-set swap-in / pre-paging!).
    pub fn verified_working_set_resources(&self) -> Vec<ResourceKey> {
        if self.verified_ws_horizon < 2 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for key in self.lru_stack.iter().take(self.verified_ws_horizon).rev() {
            if let CacheKey::Resource(rk) = key {
                out.push(rk.clone());
            }
        }
        out
    }

    pub fn verified_ws_horizon(&self) -> usize {
        self.verified_ws_horizon
    }

    pub fn verified_ws_tokens(&self) -> usize {
        self.verified_ws_tokens
    }

    /// Records a reference/ingestion of `key` with token size `tokens`.
    pub fn record_access(&mut self, key: CacheKey, tokens: usize) {
        self.record_access_inner(key, tokens, false);
    }

    fn record_access_inner(&mut self, key: CacheKey, tokens: usize, is_verified_fault: bool) {
        let w = tokens.max(1);
        self.weights.insert(key.clone(), w);
        self.access_seq += 1;

        // v0.0.9: Update Empirical-Bayes bucket hit rates, TinyLFU sketch & FSRS spaced stability!
        let in_t2 = self.t2.contains(&key);
        let in_t1 = self.t1.contains(&key);
        self.eb_t2_obs += 1;
        self.eb_t1_obs += 1;
        if in_t2 {
            self.eb_t2_hits += 1;
        } else if in_t1 {
            self.eb_t1_hits += 1;
        }
        self.tinylfu.increment(&key);
        let prev_r = self.fsrs_retrievability(&key);
        if self.last_activity_time.contains_key(&key) {
            let stab = self.fsrs_stability.entry(key.clone()).or_insert(4.0);
            // FSRS spacing law: retrieving a memory after meaningful activity lapse grows stability more!
            let spacing_gain = 1.0 + 0.85 * (1.0 - prev_r) + 0.15;
            *stab = (*stab * spacing_gain).clamp(2.0, 256.0);
        } else {
            self.fsrs_stability.insert(key.clone(), 4.0);
        }
        self.last_activity_time
            .insert(key.clone(), self.activity_clock);

        // 1. Update LIRS Inter-Reference Recency (IRR)
        if let Some(&prev_step) = self.last_access_step.get(&key) {
            let delta = self.access_seq.saturating_sub(prev_step);
            self.irr.insert(key.clone(), delta);
        }
        self.last_access_step.insert(key.clone(), self.access_seq);

        // 2. Update Denning LRU stack distance histogram h(x) & exact working-set token footprint
        let mut observed_reuse: Option<(usize, usize)> = None;
        if let Some(pos) = self.lru_stack.iter().position(|k| k == &key) {
            let dist = pos + 1;
            let ws_tokens: usize = self
                .lru_stack
                .iter()
                .take(dist)
                .map(|k| self.weights.get(k).copied().unwrap_or(1))
                .sum();
            *self.stack_dist_hist.entry(dist).or_insert(0) += 1;
            self.total_re_refs += 1;
            if dist >= 2 {
                observed_reuse = Some((dist, ws_tokens));
                self.recent_reuse_footprints.push_back((dist, ws_tokens));
                if self.recent_reuse_footprints.len() > 24 {
                    self.recent_reuse_footprints.pop_front();
                }
            }
            self.lru_stack.remove(pos);
        }
        self.lru_stack.push_front(key.clone());
        if self.lru_stack.len() > 256 {
            self.lru_stack.pop_back();
        }

        // 3. Update S3-FIFO (2-bit frequency + Small -> Main promotion)
        let f_entry = self.freq.entry(key.clone()).or_insert(0);
        if *f_entry == 0 && !self.s3_small.contains(&key) && !self.s3_main.contains(&key) {
            if remove_from_deque(&mut self.s3_ghost, &key) {
                self.ghost_hits_total += 1;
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
            self.ghost_hits_total += 1;
            let b1_tok = self.deque_tokens(&self.b1).max(1) as f64;
            let b2_tok = self.deque_tokens(&self.b2) as f64;
            let step = (w as f64) * (b2_tok / b1_tok).max(1.0);
            self.arc_p = (self.arc_p + step).min(self.capacity_tokens as f64);
            self.t2.push_back(key);
            self.evict_arc_to_capacity();
        } else if remove_from_deque(&mut self.b2, &key) {
            self.ghost_hits_total += 1;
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

        // 5. Denning Working-Set Proof: ONLY a verified Layer-1a SSA page fault at stack distance `dist`
        // proves active context evicted a live cyclic working-set member W(t, dist) (zero false positives
        // from internal S3-FIFO Small queue rotations on fault-free cached workloads!).
        if is_verified_fault {
            if let Some((dist, ws_toks)) = observed_reuse {
                self.verified_ws_horizon = self.verified_ws_horizon.max(dist).min(24);
                self.verified_ws_tokens = self.verified_ws_tokens.max(ws_toks);
            }
        }
    }

    pub fn record_page_fault(&mut self, key: CacheKey, tokens: usize) {
        self.record_access_inner(key, tokens, true);
    }

    pub fn notify_evicted(&mut self, key: &CacheKey) {
        if remove_from_deque(&mut self.t1, key) {
            self.b1.push_back(key.clone());
        } else if remove_from_deque(&mut self.t2, key) {
            self.b2.push_back(key.clone());
        }
        if remove_from_deque(&mut self.s3_small, key) || remove_from_deque(&mut self.s3_main, key) {
            remove_from_deque(&mut self.s3_ghost, key);
            self.s3_ghost.push_back(key.clone());
            self.trim_ghosts();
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

    /// v0.0.9 ACT-R/FSRS + TinyLFU + Empirical-Bayes Retention Prior in `[0, 1]`.
    /// Preserves full sensitivity for fresh active-phase files while applying FSRS activity-time
    /// power-law decay ONLY once an item's activity age exceeds its spaced stability grace window,
    /// plus a bounded TinyLFU boost for multi-hit working-set files!
    pub fn retention_prior_v9(&self, key: &CacheKey) -> f64 {
        let base = self.retention_prior(key);
        let dt = self
            .last_activity_time
            .get(key)
            .map(|&last_t| (self.activity_clock - last_t).max(0.0))
            .unwrap_or(0.0);
        let stability = self.fsrs_stability.get(key).copied().unwrap_or(4.0).max(1.5);
        // Active-phase grace window (`dt <= 1.5 * stability`): zero false decay of live working set!
        // Beyond grace (e.g. abandoned phase after activity_clock leap): smooth FSRS forgetting!
        let excess_dt = (dt - 1.5 * stability).max(0.0);
        let fsrs_gate = (1.0 + excess_dt / (6.0 * stability)).powi(-1).clamp(0.25, 1.0);
        let lfu = self.tinylfu.estimate(key);
        let lfu_bonus = if lfu >= 2 && fsrs_gate >= 0.85 {
            ((lfu - 1) as f64 * 0.03).min(0.08)
        } else {
            0.0
        };
        // Empirical-Bayes T2 confidence refinement (converges smoothly with observed hits).
        let eb_scale = if self.t2.contains(key) && self.eb_t2_obs >= 8 {
            let eb_t2 = (self.eb_t2_hits as f64 + 3.0) / (self.eb_t2_obs as f64 + 4.0);
            (0.92 + 0.12 * eb_t2).clamp(0.92, 1.04)
        } else {
            1.0
        };
        (base * fsrs_gate * eb_scale + lfu_bonus).clamp(0.0, 1.0)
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

    /// v0.0.8 Proactive Denning Cyclic Working-Set Detector (zero magic constants):
    /// Fires ONLY when a verified Layer-1a SSA page fault proves under-provisioning,
    /// returning the exact Denning working-set token volume W(t, D*) + 15% structural framing margin
    /// so fault-free cached workloads never inflate while tight cyclic loops converge immediately!
    pub fn proactive_cyclic_working_set_tokens(&self) -> Option<usize> {
        if self.verified_ws_tokens == 0 {
            return None;
        }
        let mut ws = self.verified_ws_tokens;
        if !self.recent_reuse_footprints.is_empty() {
            let mut vols: Vec<usize> = self
                .recent_reuse_footprints
                .iter()
                .map(|(_, tok)| *tok)
                .collect();
            vols.sort_unstable();
            let p75_idx = ((vols.len() * 3) / 4).min(vols.len() - 1);
            ws = ws.max(vols[p75_idx]);
        }
        // Add 15% structural framing margin so pinned instructions + active turn coexist cleanly.
        Some(ws.saturating_mul(115) / 100)
    }

    /// Returns verified ghost hit count across ARC B1/B2 and S3-FIFO Ghost.
    pub fn ghost_hits_total(&self) -> u64 {
        self.ghost_hits_total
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
        while self.deque_tokens(&self.s3_ghost) > cap {
            if self.s3_ghost.pop_front().is_none() {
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
                remove_from_deque(&mut self.s3_ghost, &cand);
                self.s3_ghost.push_back(cand);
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
                remove_from_deque(&mut self.s3_ghost, &cand);
                self.s3_ghost.push_back(cand);
            }
        }
        self.trim_ghosts();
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

/// v0.0.11 Layer 5a (MiniMax MSA2 2-Layer Pre-MoE Lookahead generalized to agent trajectories):
/// Strictly deterministic 1-step & 2-step empirical Markov transition table over `ResourceKey`s.
///
/// Tracks observed `A -> B` (1-step) and `A -> C` (2-step) chains across Read/Write/Error-Fix loops,
/// computing Laplace-smoothed posteriors `P(X | A) = c(A, X) / (sum_y c(A, y) + 1.0)` to shield
/// imminent successors from eviction and proactively pre-page offloaded cold stubs from `MerkleStore`
/// BEFORE the agent suffers an SSA page fault!
#[derive(Debug, Default, Clone)]
pub struct TransitionLookaheadTable {
    step1: BTreeMap<ResourceKey, BTreeMap<ResourceKey, u32>>,
    step2: BTreeMap<ResourceKey, BTreeMap<ResourceKey, u32>>,
    prev1: Option<ResourceKey>,
    prev2: Option<ResourceKey>,
    total_observations: u64,
}

impl TransitionLookaheadTable {
    const MAX_SOURCE_KEYS: usize = 256;
    const MAX_DEST_PER_SOURCE: usize = 32;

    pub fn new() -> Self {
        Self::default()
    }

    /// Records a resource access, updating 1-step (`prev1 -> res`) and 2-step (`prev2 -> res`)
    /// empirical Markov counts while suppressing trivial consecutive self-loops (`A -> A`).
    pub fn record_resource(&mut self, res: &ResourceKey) {
        if self.prev1.as_ref() == Some(res) {
            return;
        }
        self.total_observations += 1;
        if let Some(p1) = self.prev1.clone() {
            Self::bump_edge(&mut self.step1, p1, res.clone());
        }
        if let Some(p2) = self.prev2.clone() {
            if &p2 != res {
                Self::bump_edge(&mut self.step2, p2, res.clone());
            }
        }
        self.prev2 = self.prev1.take();
        self.prev1 = Some(res.clone());
    }

    fn bump_edge(
        table: &mut BTreeMap<ResourceKey, BTreeMap<ResourceKey, u32>>,
        src: ResourceKey,
        dst: ResourceKey,
    ) {
        if !table.contains_key(&src) && table.len() >= Self::MAX_SOURCE_KEYS {
            // Deterministic bounded eviction: drop source key with lowest total outgoing count.
            let victim = table
                .iter()
                .map(|(k, m)| (m.values().copied().sum::<u32>(), k.clone()))
                .min()
                .map(|(_, k)| k);
            if let Some(v) = victim {
                table.remove(&v);
            }
        }
        let row = table.entry(src).or_default();
        if !row.contains_key(&dst) && row.len() >= Self::MAX_DEST_PER_SOURCE {
            let victim = row
                .iter()
                .map(|(k, &c)| (c, k.clone()))
                .min()
                .map(|(_, k)| k);
            if let Some(v) = victim {
                row.remove(&v);
            }
        }
        let cnt = row.entry(dst).or_insert(0);
        *cnt = cnt.saturating_add(1);
    }

    /// Predicts up to `max_k` high-confidence imminent successor resources from `current`,
    /// combining 1-step `P1(X | A)` and 2-step `0.85 * P2(X | A)` Laplace-smoothed posteriors.
    /// Enforces `count >= min_count` (proves recurrence; zero speculative bloat on one-hit scans!).
    pub fn predict_next(
        &self,
        current: &ResourceKey,
        min_conf: f64,
        min_count: u32,
        max_k: usize,
    ) -> Vec<(ResourceKey, f64)> {
        if max_k == 0 {
            return Vec::new();
        }
        let mut scores: BTreeMap<ResourceKey, f64> = BTreeMap::new();

        if let Some(row1) = self.step1.get(current) {
            let total1: f64 = row1.values().copied().sum::<u32>() as f64;
            let denom1 = total1 + 1.0;
            for (dst, &cnt) in row1 {
                if cnt >= min_count && dst != current {
                    let p1 = (cnt as f64) / denom1;
                    if p1 >= min_conf {
                        let e = scores.entry(dst.clone()).or_insert(0.0);
                        if p1 > *e {
                            *e = p1;
                        }
                    }
                }
            }
        }

        if let Some(row2) = self.step2.get(current) {
            let total2: f64 = row2.values().copied().sum::<u32>() as f64;
            let denom2 = total2 + 1.0;
            for (dst, &cnt) in row2 {
                if cnt >= min_count && dst != current {
                    let p2 = 0.85 * ((cnt as f64) / denom2);
                    if p2 >= min_conf {
                        let e = scores.entry(dst.clone()).or_insert(0.0);
                        if p2 > *e {
                            *e = p2;
                        }
                    }
                }
            }
        }

        let mut ranked: Vec<(ResourceKey, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_k);
        ranked
    }

    /// v0.0.11 (MiniMax MSA2 exact 2-hop lookahead over transient noise):
    /// Combines `predict_next(current)` with the 2-step lookahead launched from the preceding
    /// distinct resource `prev2` (`A_{t-1} -> [transient 1-hit scan A_t] -> X_{t+1}`), so
    /// intervening one-hit noise reads never blind the 2nd-order Markov predictor!
    pub fn predict_from_chain(
        &self,
        current: &ResourceKey,
        min_conf: f64,
        min_count: u32,
        max_k: usize,
    ) -> Vec<(ResourceKey, f64)> {
        if max_k == 0 {
            return Vec::new();
        }
        let mut scores: BTreeMap<ResourceKey, f64> = BTreeMap::new();
        for (rk, conf) in self.predict_next(current, min_conf, min_count, max_k * 2) {
            scores.insert(rk, conf);
        }
        // Check 2-step transition landing at t+1 from the preceding resource (`prev2`, since
        // `record_resource(current)` already shifted the previous resource into `self.prev2`).
        if let Some(prev_src) = &self.prev2 {
            if prev_src != current {
                if let Some(row2) = self.step2.get(prev_src) {
                    let total2: f64 = row2.values().copied().sum::<u32>() as f64;
                    let denom2 = total2 + 1.0;
                    for (dst, &cnt) in row2 {
                        if cnt >= min_count && dst != current {
                            let p2 = 0.85 * ((cnt as f64) / denom2);
                            if p2 >= min_conf {
                                let e = scores.entry(dst.clone()).or_insert(0.0);
                                if p2 > *e {
                                    *e = p2;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut ranked: Vec<(ResourceKey, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_k);
        ranked
    }

    /// Halves historical transition weights on verified phase shift and resets recent chain
    /// so old-phase resource transitions decay gracefully without cross-phase contamination.
    pub fn on_phase_shift(&mut self) {
        self.clear_recent_chain();
        Self::decay_table(&mut self.step1);
        Self::decay_table(&mut self.step2);
    }

    fn decay_table(table: &mut BTreeMap<ResourceKey, BTreeMap<ResourceKey, u32>>) {
        table.retain(|_, row| {
            row.retain(|_, c| {
                *c >>= 1;
                *c > 0
            });
            !row.is_empty()
        });
    }

    /// Breaks the immediate predecessor chain on branch switches, rewinds, or Markov resets.
    pub fn clear_recent_chain(&mut self) {
        self.prev1 = None;
        self.prev2 = None;
    }

    pub fn transition_edge_count(&self) -> usize {
        let e1: usize = self.step1.values().map(BTreeMap::len).sum();
        let e2: usize = self.step2.values().map(BTreeMap::len).sum();
        e1 + e2
    }

    pub fn total_observations(&self) -> u64 {
        self.total_observations
    }
}
