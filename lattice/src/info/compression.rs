//! Layer 4a: Real Zstandard (RFC 8878) LLM-Free Information-Theoretic Primitives.
//! Provides parameter-free intrinsic density rho(u), O(|u|) prefix-dictionary
//! marginal novelty Delta-C(u | S), and Normalized Compression Distance NCD(x, y).

use std::collections::HashMap;

const ZSTD_LEVEL: i32 = 3;

/// Computes Zstandard compressed byte length C(x) for arbitrary payload bytes.
pub fn compressed_len(data: &[u8]) -> usize {
    if data.is_empty() {
        return 0;
    }
    match zstd::bulk::compress(data, ZSTD_LEVEL) {
        Ok(buf) => {
            // Strip the constant ~13-byte zstd frame header overhead for tiny strings
            // so short dense strings aren't artificially penalized > 1.0.
            buf.len().saturating_sub(9).max(1)
        }
        Err(_) => data.len(),
    }
}

/// Intrinsic Information Density rho(u) = C(u) / |u|_bytes in (0, 1].
/// Automatically assigns near-zero density to repetitive logs/boilerplate and ~1.0 to terse diffs/code.
pub fn intrinsic_density(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    // For very short payloads (<32 bytes), zstd frame headers dominate; compute byte-entropy ratio.
    if data.len() < 32 {
        return shannon_entropy_ratio(data);
    }
    let c_len = compressed_len(data) as f64;
    (c_len / data.len() as f64).clamp(0.01, 1.0)
}

/// Normalized Shannon entropy H(X) / log2(256) fallback for tiny payloads (<32 bytes).
pub fn shannon_entropy_ratio(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u32; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    // Typical ASCII code has ~4.5-5.5 bits/byte entropy; normalize against 6.0 bits.
    (h / 6.0).clamp(0.05, 1.0)
}

/// Parameter-free Normalized Compression Distance (Cilibrasi & Vitanyi 2005):
/// NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y)) in [0, 1].
pub fn ncd(x: &[u8], y: &[u8]) -> f64 {
    if x.is_empty() && y.is_empty() {
        return 0.0;
    }
    if x.is_empty() || y.is_empty() {
        return 1.0;
    }
    let cx = compressed_len(x) as f64;
    let cy = compressed_len(y) as f64;
    let mut xy = Vec::with_capacity(x.len() + y.len());
    xy.extend_from_slice(x);
    xy.extend_from_slice(y);
    let cxy = compressed_len(&xy) as f64;
    let min_c = cx.min(cy);
    let max_c = cx.max(cy).max(1.0);
    ((cxy - min_c) / max_c).clamp(0.0, 1.0)
}

/// Parameter-free compression similarity: 1 - NCD(x, y) in [0, 1].
pub fn compression_similarity(x: &[u8], y: &[u8]) -> f64 {
    (1.0 - ncd(x, y)).clamp(0.0, 1.0)
}

/// Fast O(|u|) Prefix-Dictionary Conditional Compressor for incremental marginal novelty:
/// Delta-C(u | S) approx C_{dict(S)}(u).
/// Caches the compiled `zstd::bulk::Compressor` across all candidate evaluations in the same
/// CELF selection round so dictionary hash tables are built once per selection, not per candidate!
pub struct PrefixDictNovelty {
    dict_buf: Vec<u8>,
    max_dict_bytes: usize,
    cached_standalone: HashMap<u64, usize>,
    dict_dirty: bool,
    compressor: Option<zstd::bulk::Compressor<'static>>,
}

impl Default for PrefixDictNovelty {
    fn default() -> Self {
        Self::new(64 * 1024)
    }
}

impl PrefixDictNovelty {
    pub fn new(max_dict_bytes: usize) -> Self {
        Self {
            dict_buf: Vec::with_capacity(max_dict_bytes.min(32 * 1024)),
            max_dict_bytes,
            cached_standalone: HashMap::new(),
            dict_dirty: false,
            compressor: None,
        }
    }

    pub fn clear(&mut self) {
        self.dict_buf.clear();
        self.dict_dirty = false;
        self.compressor = None;
    }

    /// Appends newly selected item bytes into the prefix dictionary window.
    pub fn push_selected(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.dict_dirty = true;
        if data.len() >= self.max_dict_bytes {
            self.dict_buf.clear();
            let start = data.len() - self.max_dict_bytes;
            self.dict_buf.extend_from_slice(&data[start..]);
            return;
        }
        if self.dict_buf.len() + data.len() > self.max_dict_bytes {
            let overflow = self.dict_buf.len() + data.len() - self.max_dict_bytes;
            self.dict_buf.drain(..overflow);
        }
        self.dict_buf.extend_from_slice(data);
    }

    /// Computes standalone C(u) with memoization by node id.
    pub fn standalone_c(&mut self, key_id: u64, data: &[u8]) -> usize {
        if let Some(&c) = self.cached_standalone.get(&key_id) {
            return c;
        }
        let c = compressed_len(data);
        self.cached_standalone.insert(key_id, c);
        c
    }

    /// Computes conditional marginal compressed bytes Delta-C(u | S) using cached zstd dictionary.
    pub fn marginal_novelty(&mut self, key_id: u64, candidate: &[u8]) -> (f64, f64) {
        if candidate.is_empty() {
            return (0.0, 0.0);
        }
        let c_u = self.standalone_c(key_id, candidate).max(1) as f64;
        if self.dict_buf.is_empty() {
            return (c_u, 1.0);
        }
        if self.dict_dirty || self.compressor.is_none() {
            self.compressor = zstd::bulk::Compressor::with_dictionary(1, &self.dict_buf).ok();
            self.dict_dirty = false;
        }
        let cond_len = match self.compressor.as_mut() {
            Some(comp) => match comp.compress(candidate) {
                Ok(buf) => buf.len().saturating_sub(9).max(1) as f64,
                Err(_) => c_u,
            },
            None => c_u,
        };
        let delta = cond_len.min(c_u);
        let ratio = (delta / c_u).clamp(0.0, 1.0);
        (delta, ratio)
    }
}
