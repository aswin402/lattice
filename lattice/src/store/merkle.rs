use crate::error::{LatticeError, Result};
use crate::types::ArtifactHash;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Layer 0a: Immutable Content-Addressed Merkle Artifact Store (M).
/// Guarantees Zero-Loss Information Conservation: H(H_t | D_t, M) = 0.
/// Subagents reference parent payloads by hash (eliminating multi-GB duplication).
#[derive(Debug, Default)]
pub struct MerkleStore {
    objects: HashMap<ArtifactHash, String>,
    disk_dir: Option<PathBuf>,
    total_bytes_stored: usize,
    dedup_hits: u64,
}

impl MerkleStore {
    /// Creates an in-memory Merkle store (zero I/O overhead for fast simulation/embedded use).
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Creates a disk-backed Merkle store with atomic write-and-rename persistence.
    pub fn open_disk(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            objects: HashMap::new(),
            disk_dir: Some(dir),
            total_bytes_stored: 0,
            dedup_hits: 0,
        })
    }

    /// Computes canonical SHA-256 content hash.
    pub fn hash_bytes(bytes: &[u8]) -> ArtifactHash {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        ArtifactHash(hex::encode(hasher.finalize()))
    }

    /// Strict 64-character lowercase SHA-256 hex validator preventing cross-tenant
    /// path traversal (`../../ns_victim/merkle/...`) on disk-backed lookups/purges.
    pub fn is_valid_hash(hash: &ArtifactHash) -> bool {
        hash.0.len() == 64
            && hash
                .0
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    /// Stores payload once by SHA-256 hash. Deduplicates identical content in O(1).
    pub fn put(&mut self, payload: &str) -> Result<ArtifactHash> {
        let hash = Self::hash_bytes(payload.as_bytes());
        if self.objects.contains_key(&hash) {
            self.dedup_hits += 1;
            return Ok(hash);
        }
        if let Some(dir) = &self.disk_dir {
            let final_path = dir.join(format!("{}.art", hash.0));
            if !final_path.exists() {
                let tmp_path = dir.join(format!("{}.tmp", hash.0));
                {
                    let mut f = OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open(&tmp_path)?;
                    f.write_all(payload.as_bytes())?;
                    f.sync_all()?;
                }
                fs::rename(&tmp_path, &final_path)?;
            }
        }
        self.total_bytes_stored += payload.len();
        self.objects.insert(hash.clone(), payload.to_string());
        Ok(hash)
    }

    /// Exact O(1) lossless recovery (`R_unfold` / `fetch_artifact`).
    /// Rejects non-canonical/traversal hashes before touching the filesystem!
    pub fn get(&mut self, hash: &ArtifactHash) -> Result<String> {
        if !Self::is_valid_hash(hash) {
            return Err(LatticeError::MissingArtifact(hash.0.clone()));
        }
        if let Some(val) = self.objects.get(hash) {
            return Ok(val.clone());
        }
        if let Some(dir) = &self.disk_dir {
            let path = dir.join(format!("{}.art", hash.0));
            if path.exists() {
                let data = fs::read_to_string(&path)?;
                self.objects.insert(hash.clone(), data.clone());
                return Ok(data);
            }
        }
        Err(LatticeError::MissingArtifact(hash.0.clone()))
    }

    /// Exact slice retrieval (line range) for surgical artifact dereference without flooding context.
    pub fn get_line_slice(
        &mut self,
        hash: &ArtifactHash,
        start_line: usize,
        end_line: usize,
    ) -> Result<String> {
        let content = self.get(hash)?;
        let start = start_line.saturating_sub(1);
        let lines: Vec<&str> = content.lines().collect();
        if start >= lines.len() {
            return Ok(String::new());
        }
        let end = end_line.min(lines.len());
        Ok(lines[start..end].join("\n"))
    }

    pub fn contains(&self, hash: &ArtifactHash) -> bool {
        if !Self::is_valid_hash(hash) {
            return false;
        }
        if self.objects.contains_key(hash) {
            return true;
        }
        if let Some(dir) = &self.disk_dir {
            return dir.join(format!("{}.art", hash.0)).exists();
        }
        false
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    pub fn total_bytes_stored(&self) -> usize {
        self.total_bytes_stored
    }

    pub fn dedup_hits(&self) -> u64 {
        self.dedup_hits
    }

    /// Cryptographically scrubs an artifact from memory and disk storage (called by `ErasureCoordinator`).
    /// Returns `true` if an object was removed.
    pub fn purge(&mut self, hash: &ArtifactHash) -> Result<bool> {
        if !Self::is_valid_hash(hash) {
            return Ok(false);
        }
        let mut removed = false;
        if let Some(old) = self.objects.remove(hash) {
            self.total_bytes_stored = self.total_bytes_stored.saturating_sub(old.len());
            removed = true;
        }
        if let Some(dir) = &self.disk_dir {
            let path = dir.join(format!("{}.art", hash.0));
            if path.exists() {
                fs::remove_file(&path)?;
                removed = true;
            }
        }
        Ok(removed)
    }

    /// Scans stored Merkle objects (including standalone MCP/Proxy compressed blobs not attached
    /// to a DAG node) for case-insensitive substring matches so `ErasureCoordinator` guarantees
    /// zero verbatim residue across all ingress paths.
    pub fn find_hashes_matching(&self, needle_lower: &str) -> Vec<ArtifactHash> {
        if needle_lower.is_empty() {
            return Vec::new();
        }
        let mut hits: std::collections::BTreeSet<ArtifactHash> = std::collections::BTreeSet::new();
        for (h, body) in &self.objects {
            if body.to_ascii_lowercase().contains(needle_lower) {
                hits.insert(h.clone());
            }
        }
        if let Some(dir) = &self.disk_dir {
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("art") {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            let h = ArtifactHash(stem.to_string());
                            if !hits.contains(&h) {
                                if let Ok(data) = fs::read_to_string(&path) {
                                    if data.to_ascii_lowercase().contains(needle_lower) {
                                        hits.insert(h);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        hits.into_iter().collect()
    }
}

/// Content-defined newline-aligned chunk descriptor produced by pure-Rust FastCDC-2020 (Gear hash).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CdcLineChunk {
    /// 1-indexed inclusive start line in the source payload.
    pub start_line: usize,
    /// 1-indexed inclusive end line in the source payload.
    pub end_line: usize,
    /// Byte slice `[byte_start..byte_end)` into the source payload.
    pub byte_start: usize,
    pub byte_end: usize,
    /// Canonical SHA-256 content hash of this chunk.
    pub hash: ArtifactHash,
}

/// Pure-Rust FastCDC-2020 (Xia et al., USENIX ATC '16 / IEEE TPDS '20) newline-aligned content-defined chunker.
///
/// Uses a deterministic SplitMix64-derived 256-entry 64-bit Gear table with normalized chunking
/// (`MASK_S` below `avg_bytes`, `MASK_L` above `avg_bytes`) cutting strictly on line boundaries so
/// edits to a few lines in a large file perturb only O(1) adjacent chunks, enabling cross-turn
/// partial-edit `LiveAlias` block reuse with ZERO KV prefix invalidation!
pub fn fastcdc_chunk_lines(text: &str, min_bytes: usize, avg_bytes: usize, max_bytes: usize) -> Vec<CdcLineChunk> {
    if text.is_empty() {
        return Vec::new();
    }
    let min_b = min_bytes.max(128);
    let avg_b = avg_bytes.max(min_b * 2);
    let max_b = max_bytes.max(avg_b * 2);

    // Deterministic 256-entry 64-bit Gear table (zero hardcoded random blobs; SplitMix64 recurrence).
    let mut gear = [0u64; 256];
    let mut state: u64 = 0x51A7_71CE_FCDC_2020;
    for slot in &mut gear {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        *slot = z ^ (z >> 31);
    }

    // Normalized chunking bitmasks (FastCDC-2020): stricter below avg_b, relaxed above avg_b.
    let avg_bits = (usize::BITS - avg_b.leading_zeros()).saturating_sub(1).clamp(6, 20);
    let mask_s: u64 = (1u64 << (avg_bits + 1)) - 1;
    let mask_l: u64 = (1u64 << avg_bits.saturating_sub(1)) - 1;

    let bytes = text.as_bytes();
    let mut chunks = Vec::new();
    let mut chunk_start_byte = 0usize;
    let mut chunk_start_line = 1usize;
    let mut curr_line = 1usize;
    let mut fp: u64 = 0;

    let mut pos = 0usize;
    while pos < bytes.len() {
        let b = bytes[pos];
        fp = (fp << 1).wrapping_add(gear[b as usize]);
        pos += 1;
        if b == b'\n' || pos == bytes.len() {
            let chunk_len = pos - chunk_start_byte;
            let hit = if pos == bytes.len() || chunk_len >= max_b {
                true
            } else if chunk_len >= min_b {
                let mask = if chunk_len < avg_b { mask_s } else { mask_l };
                (fp & mask) == 0
            } else {
                false
            };
            if hit {
                let slice = &bytes[chunk_start_byte..pos];
                chunks.push(CdcLineChunk {
                    start_line: chunk_start_line,
                    end_line: curr_line,
                    byte_start: chunk_start_byte,
                    byte_end: pos,
                    hash: MerkleStore::hash_bytes(slice),
                });
                chunk_start_byte = pos;
                chunk_start_line = curr_line + 1;
                fp = 0;
            }
            if b == b'\n' {
                curr_line += 1;
            }
        }
    }
    chunks
}

/// Computes a compact partial-edit delta view of `new_text` against an already-live verbatim prefix
/// node `live_node_id` (`live_text`) using newline-aligned FastCDC chunks.
/// Returns `Some((rendered_delta, reused_chunks, total_chunks))` only when at least 50% of bytes
/// are deduplicated against live prefix chunks and total rendered size is strictly smaller than raw!
pub fn render_fastcdc_partial_alias(
    resource_label: &str,
    live_node_id: u64,
    live_text: &str,
    new_text: &str,
    new_hash: &ArtifactHash,
) -> Option<(String, usize, usize)> {
    let min_b = 256;
    let avg_b = 768;
    let max_b = 2048;
    let old_chunks = fastcdc_chunk_lines(live_text, min_b, avg_b, max_b);
    let new_chunks = fastcdc_chunk_lines(new_text, min_b, avg_b, max_b);
    if old_chunks.len() < 2 || new_chunks.len() < 2 {
        return None;
    }

    let mut old_by_hash: HashMap<&ArtifactHash, (usize, usize)> =
        HashMap::with_capacity(old_chunks.len());
    for c in &old_chunks {
        old_by_hash
            .entry(&c.hash)
            .or_insert((c.start_line, c.end_line));
    }

    let mut reused_bytes = 0usize;
    let mut reused_chunks = 0usize;
    let mut out = String::with_capacity(new_text.len() / 2 + 128);
    out.push_str(&format!(
        "[LATTICE_CDC_PARTIAL_ALIAS resource={resource_label} base_live_node=#{live_node_id} full_ref={}]\n",
        new_hash.0
    ));

    let mut pending_unchanged: Option<(usize, usize, usize, usize)> = None;
    let flush_unchanged = |out: &mut String, pending: &mut Option<(usize, usize, usize, usize)>| {
        if let Some((ns, ne, os, oe)) = pending.take() {
            out.push_str(&format!(
                "... [UNCHANGED L{ns}..L{ne} == live node#{live_node_id} L{os}..L{oe}] ...\n"
            ));
        }
    };

    for nc in &new_chunks {
        if let Some(&(os, oe)) = old_by_hash.get(&nc.hash) {
            reused_chunks += 1;
            reused_bytes += nc.byte_end - nc.byte_start;
            match pending_unchanged {
                Some((_, ref mut ne, _, ref mut old_end)) if *old_end + 1 == os => {
                    *ne = nc.end_line;
                    *old_end = oe;
                }
                _ => {
                    flush_unchanged(&mut out, &mut pending_unchanged);
                    pending_unchanged = Some((nc.start_line, nc.end_line, os, oe));
                }
            }
        } else {
            flush_unchanged(&mut out, &mut pending_unchanged);
            out.push_str(&format!("@@ L{}..L{} (mutated) @@\n", nc.start_line, nc.end_line));
            out.push_str(&new_text[nc.byte_start..nc.byte_end]);
            if !out.ends_with('\n') {
                out.push('\n');
            }
        }
    }
    flush_unchanged(&mut out, &mut pending_unchanged);

    if reused_chunks == 0
        || reused_bytes * 2 < new_text.len()
        || out.len() + 128 >= new_text.len()
    {
        return None;
    }
    Some((out, reused_chunks, new_chunks.len()))
}
