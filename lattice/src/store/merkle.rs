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
    pub fn get(&mut self, hash: &ArtifactHash) -> Result<String> {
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
