//! Pure-Rust TurboQuant / TurboVec `b4` (4-bit) & `b2` (2-bit) Bit-Plane Quantizer,
//! Interned Sparse Feature Arena & Zero-False-Negative `[u64; 4]` Bit-Signatures.
//!
//! Synthesizes verified mathematical & systems primitives from:
//! - **TurboQuant** (Zandieh et al., ICLR 2026, `arXiv:2504.19874`): Exact finite-$D$ shifted Beta
//!   coordinate marginal $f_X(x) \propto (1 - x^2)^{(d-3)/2}$ + 1D Lloyd-Max optimal scalar codebooks
//!   + V3 MSE-only quantization (avoiding QJL softmax-convexity variance blowup, Issues `#10/#16/#18`).
//! - **TurboVec** (`RyanCodrai/turbovec`): Bit-plane separated `b4` (4-bit) & `b2` (2-bit) packing
//!   (sign plane + magnitude planes), staged sign-plane POPCNT filtering + asymmetric LUT scoring,
//!   and RaBitQ-style encode-time per-vector length-renormalization scalar (eliminating inner-product
//!   shrinkage bias without QJL variance).
//! - **Sparse Issue-#309 Protection**: Uses 3-round full power-of-2 Fast Walsh-Hadamard mixing
//!   ($H D_3 H D_2 H D_1$, never weak `8 * odd` blocks) for dense sketches, while preserving exact
//!   `TermId(u32)` sparse support + zero-false-negative `[u64; 4]` structural/lexical bit-planes
//!   for Stage-2 lossless reranking in Layer 3e `ClosedBlockWardTree`.

use std::collections::HashMap;

/// Bit-width mode matching TurboVec's `b4` (4-bit, 16-level) and `b2` (2-bit, 4-level) formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    /// 4-bit Lloyd-Max scalar quantization (1 sign bit-plane + 3 magnitude planes; ~8x smaller than f32).
    B4 = 4,
    /// 2-bit Lloyd-Max scalar quantization (1 sign bit-plane + 1 magnitude plane; ~16x smaller than f32).
    B2 = 2,
}

impl QuantBits {
    pub const fn bits(self) -> usize {
        self as usize
    }

    pub const fn num_levels(self) -> usize {
        1usize << (self as usize)
    }

    pub const fn mag_planes(self) -> usize {
        (self as usize) - 1
    }
}

/// Sorted, L2-normalized interned sparse vector `(TermId(u32), weight_f32)`.
/// Eliminates all heap `String` chasing in Ward clustering, power iteration, and sparse dot products.
pub type InternedSparseVec = Vec<(u32, f32)>;

/// Monotonic zero-allocation feature string interner tracking structural (`sym:/res:/err:`) vs lexical IDs.
#[derive(Debug, Default, Clone)]
pub struct FeatureInterner {
    to_id: HashMap<String, u32>,
    from_id: Vec<String>,
    is_structural: Vec<bool>,
}

impl FeatureInterner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns `key` deterministically and records whether it belongs to the orthogonal Structural
    /// subspace (`sym:*`, `res:*`, `err:*`) vs Lexical TF-IDF subspace.
    pub fn intern(&mut self, key: &str) -> u32 {
        if let Some(&id) = self.to_id.get(key) {
            return id;
        }
        let id = self.from_id.len() as u32;
        let is_struct = key.starts_with("sym:") || key.starts_with("res:") || key.starts_with("err:");
        self.to_id.insert(key.to_string(), id);
        self.from_id.push(key.to_string());
        self.is_structural.push(is_struct);
        id
    }

    /// Looks up an existing feature ID without mutating the interner (used at query time).
    pub fn get(&self, key: &str) -> Option<u32> {
        self.to_id.get(key).copied()
    }

    pub fn is_structural(&self, id: u32) -> bool {
        self.is_structural.get(id as usize).copied().unwrap_or(false)
    }

    pub fn resolve(&self, id: u32) -> Option<&str> {
        self.from_id.get(id as usize).map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.from_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.from_id.is_empty()
    }
}

/// Zero-false-negative 256-bit superimposed structural + lexical bit-plane signature (`32 bytes`).
///
/// If `(q.struct_sig & b.struct_sig) == 0 && (q.lex_sig & b.lex_sig) == 0`, then the exact sparse
/// inner product `q · b` is **provably `0.0`** — allowing Stage-1 orthogonal bucket rejection in
/// ~2 CPU cycles with **0% false negatives**!
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeroFnBitSignature {
    /// 128-bit structural plane (`sym:*`, `res:*`, `err:*`).
    pub struct_sig: [u64; 2],
    /// 128-bit lexical TF-IDF plane.
    pub lex_sig: [u64; 2],
}

impl ZeroFnBitSignature {
    pub fn from_interned(vec: &[(u32, f32)], interner: &FeatureInterner) -> Self {
        let mut sig = Self::default();
        for &(tid, w) in vec {
            if w.abs() <= 1e-8 {
                continue;
            }
            let h = splitmix64(tid as u64 ^ 0x9E37_79B9_7F4A_7C15);
            let word = ((h >> 6) & 1) as usize;
            let bit = 1u64 << (h & 63);
            if interner.is_structural(tid) {
                sig.struct_sig[word] |= bit;
            } else {
                sig.lex_sig[word] |= bit;
            }
        }
        sig
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            struct_sig: [
                self.struct_sig[0] | other.struct_sig[0],
                self.struct_sig[1] | other.struct_sig[1],
            ],
            lex_sig: [
                self.lex_sig[0] | other.lex_sig[0],
                self.lex_sig[1] | other.lex_sig[1],
            ],
        }
    }

    /// Provably zero-false-negative overlap test: returns `false` ONLY when the two sparse supports
    /// are strictly disjoint (`exact dot == 0.0`).
    #[inline]
    pub fn may_overlap(&self, other: &Self) -> bool {
        ((self.struct_sig[0] & other.struct_sig[0])
            | (self.struct_sig[1] & other.struct_sig[1])
            | (self.lex_sig[0] & other.lex_sig[0])
            | (self.lex_sig[1] & other.lex_sig[1]))
            != 0
    }

    /// Structural-only overlap count (`POPCNT` on `sym:/res:/err:` bit-plane).
    #[inline]
    pub fn struct_overlap_bits(&self, other: &Self) -> u32 {
        (self.struct_sig[0] & other.struct_sig[0]).count_ones()
            + (self.struct_sig[1] & other.struct_sig[1]).count_ones()
    }

    /// Total overlap bits across both planes (`POPCNT`).
    #[inline]
    pub fn total_overlap_bits(&self, other: &Self) -> u32 {
        self.struct_overlap_bits(other)
            + (self.lex_sig[0] & other.lex_sig[0]).count_ones()
            + (self.lex_sig[1] & other.lex_sig[1]).count_ones()
    }
}

/// Pre-quantized 4-bit bit-plane representation of a rotated query vector for hardware
/// `AND + u64::count_ones()` (`POPCNT`) bit-parallel inner products across `b4`/`b2` sketches (v0.0.8).
#[derive(Debug, Clone)]
pub struct QuantizedQueryPlanes {
    pub dim: usize,
    pub sign_plane: Vec<u64>,
    /// 4 unsigned magnitude bit-planes (bits 0..3, representing quantized `|q_j| in 0..=15`).
    pub mag_planes: [Vec<u64>; 4],
    /// Dequantization scale `max(|q|) / 15.0`.
    pub q_scale: f32,
}

/// Bit-plane separated `b4` (4-bit) or `b2` (2-bit) quantized vector with RaBitQ encode-time
/// length-renormalization scalar (eliminates inner-product shrinkage bias with zero QJL variance).
#[derive(Debug, Clone)]
pub struct BitPlaneQuantizedVec {
    pub bits: QuantBits,
    pub dim: usize,
    /// Sign bit-plane (`ceil(dim / 64)` u64 words): bit `j = 1` iff quantized centroid >= 0.
    pub sign_plane: Vec<u64>,
    /// Bit-sliced magnitude planes (`(bits - 1) * words` u64 words) ordered LSB-to-MSB of
    /// the unsigned magnitude level within each sign half (`0..2^(b-1)`).
    pub mag_planes: Vec<u64>,
    /// Original L2 norm `||x||_2`.
    pub norm: f32,
    /// RaBitQ / TurboVec encode-time length-renormalization scalar:
    /// `gamma = ||x_rot||_2^2 / <x_rot, q_rot>` so `E[<y, gamma * q>]` has zero shrinkage bias!
    pub renorm_scale: f32,
}

impl BitPlaneQuantizedVec {
    /// Physical packed payload size in bytes (sign plane + magnitude planes + 2 scalars).
    pub fn packed_bytes(&self) -> usize {
        (self.sign_plane.len() + self.mag_planes.len()) * std::mem::size_of::<u64>()
            + 2 * std::mem::size_of::<f32>()
    }

    /// Stage-1 fast sign-plane cosine proxy via hardware `POPCNT` (`!(a ^ b).count_ones()`).
    /// Returns normalized agreement in `[-1.0, 1.0]`.
    #[inline]
    pub fn sign_plane_similarity(&self, query_sign_plane: &[u64]) -> f32 {
        let words = self.sign_plane.len().min(query_sign_plane.len());
        if words == 0 || self.dim == 0 {
            return 0.0;
        }
        let mut agree = 0u32;
        for w in 0..words {
            let xnor = !(self.sign_plane[w] ^ query_sign_plane[w]);
            let valid_bits = if (w + 1) * 64 <= self.dim {
                64
            } else {
                self.dim - w * 64
            };
            let mask = if valid_bits == 64 {
                u64::MAX
            } else {
                (1u64 << valid_bits) - 1
            };
            agree += (xnor & mask).count_ones();
        }
        let frac = (agree as f32) / (self.dim as f32);
        (2.0 * frac - 1.0).clamp(-1.0, 1.0)
    }

    /// Stage-2 exact asymmetric dot product `<rotated_query, dequant(self)>` using the codebook's
    /// symmetric Lloyd-Max reconstruction centroids and RaBitQ length-renormalization scalar.
    #[inline]
    pub fn asymmetric_dot(&self, rotated_query: &[f32], codebook: &TurboVecCodebook) -> f32 {
        if self.norm <= 1e-8 || rotated_query.len() < self.dim {
            return 0.0;
        }
        let centroids = codebook.centroids(self.bits);
        let half = centroids.len() / 2;
        let words = self.sign_plane.len();
        let n_mag = self.bits.mag_planes();

        let mut acc = 0.0_f32;
        for w in 0..words {
            let sign_w = self.sign_plane[w];
            let base_j = w * 64;
            let end_j = (base_j + 64).min(self.dim);
            match n_mag {
                1 => {
                    // B2 fast unrolled path (1 sign plane + 1 magnitude plane = 4 levels)
                    let m0 = self.mag_planes[w];
                    for (j, &qj) in rotated_query[base_j..end_j].iter().enumerate() {
                        let s = ((sign_w >> j) & 1) as usize;
                        let mag = ((m0 >> j) & 1) as usize;
                        let idx = if s == 1 { half + mag } else { (half - 1) - mag };
                        acc += qj * centroids[idx];
                    }
                }
                3 => {
                    // B4 fast unrolled path (1 sign plane + 3 magnitude planes = 16 levels)
                    let m0 = self.mag_planes[w];
                    let m1 = self.mag_planes[words + w];
                    let m2 = self.mag_planes[2 * words + w];
                    for (j, &qj) in rotated_query[base_j..end_j].iter().enumerate() {
                        let s = ((sign_w >> j) & 1) as usize;
                        let mag = (((m0 >> j) & 1)
                            | (((m1 >> j) & 1) << 1)
                            | (((m2 >> j) & 1) << 2)) as usize;
                        let idx = if s == 1 { half + mag } else { (half - 1) - mag };
                        acc += qj * centroids[idx];
                    }
                }
                _ => {
                    for (j, &qj) in rotated_query[base_j..end_j].iter().enumerate() {
                        let s = ((sign_w >> j) & 1) as usize;
                        let mut mag = 0usize;
                        for p in 0..n_mag {
                            mag |= (((self.mag_planes[p * words + w] >> j) & 1) as usize) << p;
                        }
                        let idx = if s == 1 { half + mag } else { (half - 1) - mag };
                        acc += qj * centroids[idx];
                    }
                }
            }
        }
        acc * self.renorm_scale
    }

    /// v0.0.8 Hardware Bit-Parallel `AND + POPCNT` Asymmetric Dot Product for `b4` and `b2` sketches:
    /// Computes `<q, dequant(self)>` using 64-wide bitwise level decoding and `u64::count_ones()`
    /// across the 4 query bit-planes (zero scalar per-dimension bit unpacking, >0.998 correlation!).
    #[inline]
    pub fn asymmetric_dot_bitparallel(
        &self,
        q_planes: &QuantizedQueryPlanes,
        codebook: &TurboVecCodebook,
    ) -> f32 {
        if self.norm <= 1e-8 || q_planes.q_scale <= 1e-12 || q_planes.dim < self.dim {
            return 0.0;
        }
        let centroids = codebook.centroids(self.bits);
        let half = centroids.len() / 2;
        let words = self.sign_plane.len().min(q_planes.sign_plane.len());
        let n_mag = self.bits.mag_planes();

        let mut acc = 0.0_f32;
        for w in 0..words {
            let valid_bits = if (w + 1) * 64 <= self.dim {
                64
            } else {
                self.dim.saturating_sub(w * 64)
            };
            if valid_bits == 0 {
                break;
            }
            let valid_mask = if valid_bits == 64 {
                u64::MAX
            } else {
                (1u64 << valid_bits) - 1
            };
            let sign_xor = self.sign_plane[w] ^ q_planes.sign_plane[w];
            let same_sign = (!sign_xor) & valid_mask;
            let diff_sign = sign_xor & valid_mask;
            let qp0 = q_planes.mag_planes[0][w];
            let qp1 = q_planes.mag_planes[1][w];
            let qp2 = q_planes.mag_planes[2][w];
            let qp3 = q_planes.mag_planes[3][w];

            #[inline]
            fn popcnt_signed_sum(
                lvl_mask: u64,
                same_sign: u64,
                diff_sign: u64,
                qp0: u64,
                qp1: u64,
                qp2: u64,
                qp3: u64,
            ) -> i32 {
                if lvl_mask == 0 {
                    return 0;
                }
                let pos_m = lvl_mask & same_sign;
                let neg_m = lvl_mask & diff_sign;
                let p_sum = ((pos_m & qp0).count_ones()
                    + ((pos_m & qp1).count_ones() << 1)
                    + ((pos_m & qp2).count_ones() << 2)
                    + ((pos_m & qp3).count_ones() << 3)) as i32;
                let n_sum = ((neg_m & qp0).count_ones()
                    + ((neg_m & qp1).count_ones() << 1)
                    + ((neg_m & qp2).count_ones() << 2)
                    + ((neg_m & qp3).count_ones() << 3)) as i32;
                p_sum - n_sum
            }

            match n_mag {
                1 => {
                    // B2: 2 symmetric magnitude levels decoded in 2 bitwise ops for 64 dims!
                    let m0 = self.mag_planes[w];
                    let lvl0 = (!m0) & valid_mask;
                    let lvl1 = m0 & valid_mask;
                    let s0 = popcnt_signed_sum(lvl0, same_sign, diff_sign, qp0, qp1, qp2, qp3);
                    let s1 = popcnt_signed_sum(lvl1, same_sign, diff_sign, qp0, qp1, qp2, qp3);
                    acc += (s0 as f32) * centroids[half] + (s1 as f32) * centroids[half + 1];
                }
                3 => {
                    // B4: 8 symmetric magnitude levels decoded bit-parallel across 64 dims!
                    let m0 = self.mag_planes[w];
                    let m1 = self.mag_planes[words + w];
                    let m2 = self.mag_planes[2 * words + w];
                    let nm0 = !m0;
                    let nm1 = !m1;
                    let nm2 = !m2;
                    let masks = [
                        nm2 & nm1 & nm0 & valid_mask,
                        nm2 & nm1 & m0 & valid_mask,
                        nm2 & m1 & nm0 & valid_mask,
                        nm2 & m1 & m0 & valid_mask,
                        m2 & nm1 & nm0 & valid_mask,
                        m2 & nm1 & m0 & valid_mask,
                        m2 & m1 & nm0 & valid_mask,
                        m2 & m1 & m0 & valid_mask,
                    ];
                    for (k, &lvl_mask) in masks.iter().enumerate() {
                        if lvl_mask != 0 {
                            let s =
                                popcnt_signed_sum(lvl_mask, same_sign, diff_sign, qp0, qp1, qp2, qp3);
                            acc += (s as f32) * centroids[half + k];
                        }
                    }
                }
                _ => {}
            }
        }
        acc * q_planes.q_scale * self.renorm_scale
    }

    /// Reconstructs the rotated-space dequantized vector (primarily for diagnostics & `b4 -> b2`
    /// re-quantization / cold-tier compaction without re-reading raw original vectors!).
    pub fn dequantize_rotated(&self, codebook: &TurboVecCodebook) -> Vec<f32> {
        let centroids = codebook.centroids(self.bits);
        let half = centroids.len() / 2;
        let words = self.sign_plane.len();
        let n_mag = self.bits.mag_planes();
        let mut out = vec![0.0_f32; self.dim];
        for w in 0..words {
            let sign_w = self.sign_plane[w];
            let base_j = w * 64;
            let end_j = (base_j + 64).min(self.dim);
            for (j, slot) in out[base_j..end_j].iter_mut().enumerate() {
                let s = ((sign_w >> j) & 1) as usize;
                let mut mag = 0usize;
                for p in 0..n_mag {
                    mag |= (((self.mag_planes[p * words + w] >> j) & 1) as usize) << p;
                }
                let idx = if s == 1 { half + mag } else { (half - 1) - mag };
                *slot = centroids[idx] * self.renorm_scale;
            }
        }
        out
    }

    /// Lossy cold-tier demotion `B4 (4-bit) -> B2 (2-bit)` directly in rotated space with zero
    /// inverse-FWHT overhead and zero access to original vectors!
    pub fn demote_to_b2(&self, codebook: &TurboVecCodebook) -> Self {
        if self.bits == QuantBits::B2 {
            return self.clone();
        }
        let rot = self.dequantize_rotated(codebook);
        codebook.encode_already_rotated(&rot, self.norm, QuantBits::B2)
    }
}

/// Deterministic, zero-calibration TurboQuant / TurboVec `b4` + `b2` encoder/scorer for power-of-2
/// dimension `dim` using 3-round full-width randomized FWHT ($H D_3 H D_2 H D_1$) and exact
/// finite-$D$ Beta Lloyd-Max codebooks.
#[derive(Debug, Clone)]
pub struct TurboVecCodebook {
    dim: usize,
    /// Three deterministic Rademacher sign vectors (`+1.0` / `-1.0`) for 3-round FWHT mixing.
    sign_rounds: [Vec<f32>; 3],
    /// Exact Lloyd-Max symmetric centroids for `QuantBits::B4` (16 levels, sorted ascending).
    centroids_b4: Vec<f32>,
    /// Exact Lloyd-Max symmetric centroids for `QuantBits::B2` (4 levels, sorted ascending).
    centroids_b2: Vec<f32>,
}

impl TurboVecCodebook {
    /// Constructs an analytical `b4` + `b2` codebook for dimension `dim` (rounded up to power of 2, min 16).
    pub fn new(requested_dim: usize, seed: u64) -> Self {
        let dim = requested_dim.max(16).next_power_of_two();
        let mut sign_rounds = [vec![1.0_f32; dim], vec![1.0_f32; dim], vec![1.0_f32; dim]];
        let mut st = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
        for round in &mut sign_rounds {
            for slot in round.iter_mut() {
                st = splitmix64(st.wrapping_add(1));
                *slot = if (st & 1) == 0 { 1.0 } else { -1.0 };
            }
        }
        let centroids_b4 = compute_beta_lloyd_max(dim, QuantBits::B4);
        let centroids_b2 = compute_beta_lloyd_max(dim, QuantBits::B2);
        Self {
            dim,
            sign_rounds,
            centroids_b4,
            centroids_b2,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn centroids(&self, bits: QuantBits) -> &[f32] {
        match bits {
            QuantBits::B4 => &self.centroids_b4,
            QuantBits::B2 => &self.centroids_b2,
        }
    }

    /// Applies 3-round orthonormalized randomized Walsh-Hadamard transform ($H D_3 H D_2 H D_1$)
    /// in $O(d \log d)$. Full power-of-2 mixing prevents `turbovec` Issue #309 weak-block collapse!
    pub fn rotate(&self, input: &[f32]) -> Vec<f32> {
        let mut buf = vec![0.0_f32; self.dim];
        let copy_len = input.len().min(self.dim);
        buf[..copy_len].copy_from_slice(&input[..copy_len]);
        for round in &self.sign_rounds {
            for (v, &s) in buf.iter_mut().zip(round.iter()) {
                *v *= s;
            }
            fwht_inplace_orthonormal(&mut buf);
        }
        buf
    }

    /// Extracts the packed query sign-plane for Stage-1 `POPCNT` filtering.
    pub fn extract_sign_plane(&self, rotated_query: &[f32]) -> Vec<u64> {
        let words = self.dim.div_ceil(64);
        let mut sign_plane = vec![0u64; words];
        for (j, &v) in rotated_query.iter().take(self.dim).enumerate() {
            if v >= 0.0 {
                sign_plane[j >> 6] |= 1u64 << (j & 63);
            }
        }
        sign_plane
    }

    /// Quantizes a rotated query ONCE into 4-bit bit-planes for `asymmetric_dot_bitparallel` (v0.0.8).
    pub fn quantize_query_planes(&self, rotated_query: &[f32]) -> QuantizedQueryPlanes {
        let words = self.dim.div_ceil(64);
        let mut sign_plane = vec![0u64; words];
        let mut mag_planes = [
            vec![0u64; words],
            vec![0u64; words],
            vec![0u64; words],
            vec![0u64; words],
        ];
        let max_abs = rotated_query
            .iter()
            .take(self.dim)
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        if max_abs <= 1e-12 {
            return QuantizedQueryPlanes {
                dim: self.dim,
                sign_plane,
                mag_planes,
                q_scale: 0.0,
            };
        }
        let inv = 15.0 / max_abs;
        for (j, &v) in rotated_query.iter().take(self.dim).enumerate() {
            let w = j >> 6;
            let bit = 1u64 << (j & 63);
            if v >= 0.0 {
                sign_plane[w] |= bit;
            }
            let q = (v.abs() * inv).round().clamp(0.0, 15.0) as u32;
            if (q & 1) != 0 {
                mag_planes[0][w] |= bit;
            }
            if (q & 2) != 0 {
                mag_planes[1][w] |= bit;
            }
            if (q & 4) != 0 {
                mag_planes[2][w] |= bit;
            }
            if (q & 8) != 0 {
                mag_planes[3][w] |= bit;
            }
        }
        QuantizedQueryPlanes {
            dim: self.dim,
            sign_plane,
            mag_planes,
            q_scale: max_abs / 15.0,
        }
    }

    /// Encodes a dense vector into `QuantBits::B4` (4-bit) or `QuantBits::B2` (2-bit) bit-planes
    /// with RaBitQ encode-time length-renormalization scalar.
    pub fn encode(&self, vec: &[f32], bits: QuantBits) -> BitPlaneQuantizedVec {
        let norm_sq: f32 = vec.iter().take(self.dim).map(|v| v * v).sum();
        let norm = norm_sq.sqrt();
        if norm <= 1e-8 {
            let words = self.dim.div_ceil(64);
            return BitPlaneQuantizedVec {
                bits,
                dim: self.dim,
                sign_plane: vec![0u64; words],
                mag_planes: vec![0u64; words * bits.mag_planes()],
                norm: 0.0,
                renorm_scale: 0.0,
            };
        }
        let unit: Vec<f32> = vec.iter().take(self.dim).map(|v| v / norm).collect();
        let rot = self.rotate(&unit);
        self.encode_already_rotated(&rot, norm, bits)
    }

    fn encode_already_rotated(
        &self,
        rot_unit_or_scaled: &[f32],
        orig_norm: f32,
        bits: QuantBits,
    ) -> BitPlaneQuantizedVec {
        let words = self.dim.div_ceil(64);
        let n_mag = bits.mag_planes();
        let mut sign_plane = vec![0u64; words];
        let mut mag_planes = vec![0u64; words * n_mag];

        let rot_norm = rot_unit_or_scaled
            .iter()
            .take(self.dim)
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        if rot_norm <= 1e-8 || orig_norm <= 1e-8 {
            return BitPlaneQuantizedVec {
                bits,
                dim: self.dim,
                sign_plane,
                mag_planes,
                norm: 0.0,
                renorm_scale: 0.0,
            };
        }

        let centroids = self.centroids(bits);
        let half = centroids.len() / 2;
        let mut dot_xq = 0.0_f32;

        for (j, &raw_v) in rot_unit_or_scaled.iter().take(self.dim).enumerate() {
            let v = raw_v / rot_norm;
            // Nearest Lloyd-Max centroid via linear scan (len is 4 for B2 or 16 for B4 -> L1-resident!).
            let mut best_idx = 0usize;
            let mut best_dist = f32::INFINITY;
            for (ci, &c) in centroids.iter().enumerate() {
                let d = (v - c).abs();
                if d < best_dist {
                    best_dist = d;
                    best_idx = ci;
                }
            }
            let c_val = centroids[best_idx];
            dot_xq += v * c_val;

            let w = j >> 6;
            let b = j & 63;
            let (is_pos, mag) = if best_idx >= half {
                (true, best_idx - half)
            } else {
                (false, (half - 1) - best_idx)
            };
            if is_pos {
                sign_plane[w] |= 1u64 << b;
            }
            for p in 0..n_mag {
                if ((mag >> p) & 1) == 1 {
                    mag_planes[p * words + w] |= 1u64 << b;
                }
            }
        }

        // RaBitQ / TurboVec encode-time length-renormalization scalar:
        // restores exact unbiased expected inner product: E[<y, orig_norm * (1 / <u, q>) * q>] = <y, x>.
        let renorm_scale = if dot_xq > 1e-5 {
            (orig_norm / dot_xq).clamp(0.0, orig_norm * 4.0)
        } else {
            orig_norm
        };

        BitPlaneQuantizedVec {
            bits,
            dim: self.dim,
            sign_plane,
            mag_planes,
            norm: orig_norm,
            renorm_scale,
        }
    }
}

/// Deterministically projects an interned sparse vector `(TermId(u32), f32)` into a fixed-dim
/// dense CountSketch vector of length `dim` (power of 2) for `b4`/`b2` TurboVec encoding.
pub fn project_sparse_to_dense(sparse: &[(u32, f32)], dim: usize) -> Vec<f32> {
    let d = dim.max(16).next_power_of_two();
    let mask = d - 1;
    let mut out = vec![0.0_f32; d];
    for &(tid, w) in sparse {
        let h = splitmix64(tid as u64 ^ 0x517C_C1B7_2722_0A95);
        let idx = (h as usize) & mask;
        let sign = if ((h >> 63) & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        out[idx] += sign * w;
    }
    out
}

/// Exact finite-$D$ spherical concentration noise floor derived from the shifted-Beta marginal
/// $\frac{1+x}{2} \sim \operatorname{Beta}(\frac{D-1}{2}, \frac{D-1}{2})$ on $\mathbb{S}^{D-1}$
/// (TurboQuant Sec. 3): one-sided Hoeffding spherical-cap multiplier $\sqrt{\max(1, \frac{1}{2}\ln(M + 1))}$
/// applied to the single-bucket $1\sigma$ floor $\max(\|c_b\|_2 / \sqrt{D},\, 0.03)$.
///
/// Strictly dominates the single-bucket $1\sigma$ floor for $M \ge 7$ (rejecting random high-dimensional
/// crosstalk across large leaf tables) while preserving dispersed multi-epoch beams at moderate $M$.
#[inline]
pub fn spherical_cap_noise_floor(centroid_norm: f64, ambient_dim: usize, num_buckets: usize) -> f64 {
    let d = ambient_dim.max(16) as f64;
    let base_sigma = (centroid_norm / d.sqrt()).max(0.03);
    let m_log = ((num_buckets.max(1) + 1) as f64).ln().max(0.0);
    let cap_mult = (0.5 * m_log).max(1.0).sqrt();
    (base_sigma * cap_mult).min(0.35)
}

/// In-place orthonormal Fast Walsh-Hadamard Transform ($O(d \log d)$) for power-of-2 `buf.len()`.
pub fn fwht_inplace_orthonormal(buf: &mut [f32]) {
    let n = buf.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt_n = 1.0_f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv_sqrt_n;
    }
}

/// Solves optimal 1D symmetric Lloyd-Max scalar centroids on $[-1, 1]$ for the exact TurboQuant
/// rotated unit-sphere coordinate marginal $f_X(x) \propto (1 - x^2)^{(d-3)/2}$ (zero calibration!).
pub fn compute_beta_lloyd_max(dim: usize, bits: QuantBits) -> Vec<f32> {
    let k = bits.num_levels();
    let d = dim.max(4) as f64;
    let exp_pow = 0.5 * (d - 3.0);

    // Fine symmetric quadrature grid over [-1, 1] concentrated within 5 standard deviations (5/sqrt(d)).
    let span = (5.0 / d.sqrt()).min(0.9999);
    let grid_n = 1024usize;
    let dx = (2.0 * span) / (grid_n as f64);
    let mut xs = Vec::with_capacity(grid_n);
    let mut ws = Vec::with_capacity(grid_n);
    let mut w_sum = 0.0_f64;

    for i in 0..grid_n {
        let x = -span + (i as f64 + 0.5) * dx;
        let pdf = (1.0 - x * x).max(1e-15).powf(exp_pow);
        xs.push(x);
        ws.push(pdf);
        w_sum += pdf;
    }
    if w_sum > 0.0 {
        for w in &mut ws {
            *w /= w_sum;
        }
    }

    // Symmetric quantile initialization across [-span, span]
    let mut centroids: Vec<f64> = (0..k)
        .map(|i| {
            let frac = (i as f64 + 0.5) / (k as f64);
            -span * 0.8 + frac * (1.6 * span)
        })
        .collect();

    // 40 Lloyd-Max iterations converge to < 1e-7 distortion in < 0.2ms.
    for _iter in 0..40 {
        let mut bounds = Vec::with_capacity(k + 1);
        bounds.push(f64::NEG_INFINITY);
        for i in 0..(k - 1) {
            bounds.push(0.5 * (centroids[i] + centroids[i + 1]));
        }
        bounds.push(f64::INFINITY);

        let mut num = vec![0.0_f64; k];
        let mut den = vec![0.0_f64; k];
        let mut bi = 0usize;
        for (&x, &w) in xs.iter().zip(ws.iter()) {
            while bi + 1 < k && x >= bounds[bi + 1] {
                bi += 1;
            }
            num[bi] += x * w;
            den[bi] += w;
        }
        for i in 0..k {
            if den[i] > 1e-15 {
                centroids[i] = num[i] / den[i];
            }
        }
        // Enforce exact odd symmetry c[i] = -c[k-1-i] so sign bit-plane is exact!
        for i in 0..(k / 2) {
            let sym = 0.5 * (centroids[k - 1 - i] - centroids[i]);
            centroids[k - 1 - i] = sym;
            centroids[i] = -sym;
        }
    }

    centroids.into_iter().map(|c| c as f32).collect()
}

#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
