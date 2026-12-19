use crate::error::Result;
use crate::types::{ArtifactHash, NodeId};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;

/// Result returned by zero-embedding SQLite FTS5 BM25 session search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSearchHit {
    pub node_id: NodeId,
    pub turn_index: u64,
    pub kind: String,
    pub artifact_hash: Option<ArtifactHash>,
    pub bm25_score: f64,
    pub snippet: String,
}

/// Result returned by zero-baseline progressive tool/skill/rule discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub id: String,
    pub category: String,
    pub name: String,
    pub description: String,
    pub schema_json: String,
    pub tags: Vec<String>,
    pub token_cost: usize,
}

/// Layer 0c: Bundled SQLite + FTS5 BM25 Cold Recall & Progressive Disclosure Index.
/// Zero neural embeddings, <1ms lookup, WAL serialized (eliminates Crush #2682 concurrency bugs).
pub struct FtsIndex {
    conn: Connection,
    /// Tracks indexed `NodeId`s so monotonic append-only ingests skip the O(N) unindexed FTS5 DELETE scan!
    indexed_nodes: RefCell<HashSet<NodeId>>,
}

impl FtsIndex {
    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let idx = Self {
            conn,
            indexed_nodes: RefCell::new(HashSet::new()),
        };
        idx.init_schema()?;
        Ok(idx)
    }

    pub fn open_disk(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        let idx = Self {
            conn,
            indexed_nodes: RefCell::new(HashSet::new()),
        };
        idx.init_schema()?;
        idx.load_existing_node_ids()?;
        Ok(idx)
    }

    fn load_existing_node_ids(&self) -> Result<()> {
        let mut stmt = self.conn.prepare("SELECT node_id FROM session_meta")?;
        let rows = stmt.query_map([], |row| row.get::<_, i64>(0))?;
        let mut set = self.indexed_nodes.borrow_mut();
        for id in rows.flatten() {
            if id >= 0 {
                set.insert(NodeId(id as u64));
            }
        }
        Ok(())
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            CREATE TABLE IF NOT EXISTS session_meta (
                node_id INTEGER PRIMARY KEY,
                turn_index INTEGER NOT NULL,
                kind TEXT NOT NULL,
                artifact_hash TEXT
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS session_fts USING fts5(
                node_id UNINDEXED,
                symbols,
                body,
                tokenize = 'porter unicode61 tokenchars ''_-:/.'''
            );

            CREATE TABLE IF NOT EXISTS catalog_items (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                schema_json TEXT NOT NULL,
                tags TEXT NOT NULL,
                token_cost INTEGER NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS catalog_fts USING fts5(
                id UNINDEXED,
                category,
                name,
                description,
                tags,
                tokenize = 'porter unicode61 tokenchars ''_-'''
            );
            ",
        )?;
        Ok(())
    }

    /// Indexes a trajectory node for zero-LLM cold recall (uses `prepare_cached` + O(1) append path).
    pub fn index_node(
        &self,
        node_id: NodeId,
        turn_index: u64,
        kind: &str,
        artifact_hash: Option<&ArtifactHash>,
        symbols: &str,
        body: &str,
    ) -> Result<()> {
        let nid = node_id.0 as i64;
        {
            let mut stmt = self.conn.prepare_cached(
                "INSERT OR REPLACE INTO session_meta (node_id, turn_index, kind, artifact_hash)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            stmt.execute(params![
                nid,
                turn_index as i64,
                kind,
                artifact_hash.map(|h| h.0.as_str())
            ])?;
        }
        let already_indexed = !self.indexed_nodes.borrow_mut().insert(node_id);
        if already_indexed {
            let mut del = self
                .conn
                .prepare_cached("DELETE FROM session_fts WHERE node_id = ?1")?;
            del.execute(params![nid])?;
        }
        {
            let mut ins = self.conn.prepare_cached(
                "INSERT INTO session_fts (node_id, symbols, body) VALUES (?1, ?2, ?3)",
            )?;
            ins.execute(params![nid, symbols, body])?;
        }
        Ok(())
    }

    /// Purges a node cleanly from both `session_meta` and `session_fts` (`ErasureCoordinator`).
    pub fn delete_node(&self, node_id: NodeId) -> Result<()> {
        let nid = node_id.0 as i64;
        self.indexed_nodes.borrow_mut().remove(&node_id);
        {
            let mut s1 = self
                .conn
                .prepare_cached("DELETE FROM session_meta WHERE node_id = ?1")?;
            s1.execute(params![nid])?;
        }
        {
            let mut s2 = self
                .conn
                .prepare_cached("DELETE FROM session_fts WHERE node_id = ?1")?;
            s2.execute(params![nid])?;
        }
        Ok(())
    }

    /// Searches historical trajectory nodes using a 3-stage SQLite FTS5 BM25 cascade:
    /// Stage 1: Exact/Path AND match (preserves `_-:/.` tokenchars for file paths & error codes)
    /// Stage 2: Prefix match (`"tok"*`) for morphological/identifier stems
    /// Stage 3: Broad OR fallback (including path-component split terms) deduplicated by `node_id`
    pub fn search_session(&self, raw_query: &str, limit: usize) -> Result<Vec<SessionSearchHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let terms = extract_fts_terms(raw_query, true);
        if terms.is_empty() {
            return Ok(Vec::new());
        }

        let mut stages: Vec<String> = Vec::with_capacity(3);
        // Stage 1: high-precision implicit AND across exact/path tokens
        let exact_and = terms
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" ");
        stages.push(exact_and);

        // Stage 2: prefix match (`"tok"*`) when tokens are >= 3 chars
        let prefix_and = terms
            .iter()
            .map(|t| {
                if t.len() >= 3 && !t.contains('/') && !t.contains(':') {
                    format!("\"{t}\"*")
                } else {
                    format!("\"{t}\"")
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        if prefix_and != stages[0] {
            stages.push(prefix_and);
        }

        // Stage 3: broad OR fallback combining full path tokens + identifier sub-tokens
        let mut broad_terms = terms.clone();
        for sub in extract_fts_terms(raw_query, false) {
            if !broad_terms.contains(&sub) && broad_terms.len() < 16 {
                broad_terms.push(sub);
            }
        }
        let broad_or = broad_terms
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" OR ");
        if !stages.contains(&broad_or) {
            stages.push(broad_or);
        }

        let mut out: Vec<SessionSearchHit> = Vec::new();
        let mut seen: HashSet<NodeId> = HashSet::new();
        for stage_query in stages {
            if out.len() >= limit {
                break;
            }
            let remaining = limit - out.len();
            let batch = self.run_session_fts_stage(&stage_query, remaining + seen.len())?;
            for hit in batch {
                if seen.insert(hit.node_id) {
                    out.push(hit);
                    if out.len() >= limit {
                        break;
                    }
                }
            }
        }
        Ok(out)
    }

    fn run_session_fts_stage(&self, query: &str, limit: usize) -> Result<Vec<SessionSearchHit>> {
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT m.node_id, m.turn_index, m.kind, m.artifact_hash,
                    bm25(session_fts, 0.0, 2.0, 1.0) AS score,
                    snippet(session_fts, 2, '[', ']', '...', 18) AS snip
             FROM session_fts f
             JOIN session_meta m ON m.node_id = f.node_id
             WHERE session_fts MATCH ?1
             ORDER BY score ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![query, limit as i64], |row| {
            let nid: i64 = row.get(0)?;
            let turn: i64 = row.get(1)?;
            let kind: String = row.get(2)?;
            let hash: Option<String> = row.get(3)?;
            let score: f64 = row.get(4)?;
            let snippet: String = row.get(5)?;
            Ok(SessionSearchHit {
                node_id: NodeId(nid as u64),
                turn_index: turn as u64,
                kind,
                artifact_hash: hash.map(ArtifactHash),
                bm25_score: -score,
                snippet,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Registers a tool, skill, or rule into the zero-baseline-token progressive disclosure catalog.
    pub fn register_catalog_entry(&self, entry: &CatalogEntry) -> Result<()> {
        let tags_joined = entry.tags.join(" ");
        self.conn.execute(
            "INSERT OR REPLACE INTO catalog_items
             (id, category, name, description, schema_json, tags, token_cost)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                entry.id,
                entry.category,
                entry.name,
                entry.description,
                entry.schema_json,
                tags_joined,
                entry.token_cost as i64
            ],
        )?;
        self.conn.execute(
            "DELETE FROM catalog_fts WHERE id = ?1",
            params![entry.id],
        )?;
        self.conn.execute(
            "INSERT INTO catalog_fts (id, category, name, description, tags)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                entry.id,
                entry.category,
                entry.name,
                entry.description,
                tags_joined
            ],
        )?;
        Ok(())
    }

    /// Discovers top-k matching tools/skills/rules via BM25 (<1ms, zero LLM cost).
    pub fn discover_catalog(
        &self,
        raw_query: &str,
        category_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(CatalogEntry, f64)>> {
        let query = sanitize_fts_query(raw_query);
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let sql = if category_filter.is_some() {
            "SELECT c.id, c.category, c.name, c.description, c.schema_json, c.tags, c.token_cost,
                    bm25(catalog_fts, 0.0, 0.5, 3.0, 1.5, 2.0) AS score
             FROM catalog_fts f
             JOIN catalog_items c ON c.id = f.id
             WHERE catalog_fts MATCH ?1 AND c.category = ?2
             ORDER BY score ASC
             LIMIT ?3"
        } else {
            "SELECT c.id, c.category, c.name, c.description, c.schema_json, c.tags, c.token_cost,
                    bm25(catalog_fts, 0.0, 0.5, 3.0, 1.5, 2.0) AS score
             FROM catalog_fts f
             JOIN catalog_items c ON c.id = f.id
             WHERE catalog_fts MATCH ?1
             ORDER BY score ASC
             LIMIT ?2"
        };
        let mut stmt = self.conn.prepare(sql)?;
        let mut results = Vec::new();
        if let Some(cat) = category_filter {
            let rows = stmt.query_map(params![query, cat, limit as i64], map_catalog_row)?;
            for r in rows {
                results.push(r?);
            }
        } else {
            let rows = stmt.query_map(params![query, limit as i64], map_catalog_row)?;
            for r in rows {
                results.push(r?);
            }
        }
        Ok(results)
    }

    pub fn get_catalog_entry(&self, id: &str) -> Result<Option<CatalogEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, category, name, description, schema_json, tags, token_cost
             FROM catalog_items WHERE id = ?1",
        )?;
        let mut rows = stmt.query_map(params![id], |row| {
            let tags_raw: String = row.get(5)?;
            Ok(CatalogEntry {
                id: row.get(0)?,
                category: row.get(1)?,
                name: row.get(2)?,
                description: row.get(3)?,
                schema_json: row.get(4)?,
                tags: tags_raw.split_whitespace().map(str::to_string).collect(),
                token_cost: row.get::<_, i64>(6)? as usize,
            })
        })?;
        match rows.next() {
            Some(r) => Ok(Some(r?)),
            None => Ok(None),
        }
    }
}

fn map_catalog_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<(CatalogEntry, f64)> {
    let tags_raw: String = row.get(5)?;
    let score: f64 = row.get(7)?;
    Ok((
        CatalogEntry {
            id: row.get(0)?,
            category: row.get(1)?,
            name: row.get(2)?,
            description: row.get(3)?,
            schema_json: row.get(4)?,
            tags: tags_raw.split_whitespace().map(str::to_string).collect(),
            token_cost: row.get::<_, i64>(6)? as usize,
        },
        -score,
    ))
}

fn extract_fts_terms(raw: &str, keep_path_chars: bool) -> Vec<String> {
    let mut out = Vec::new();
    for piece in raw.split(|c: char| {
        if keep_path_chars {
            !c.is_alphanumeric() && !matches!(c, '_' | '-' | ':' | '/' | '.')
        } else {
            !c.is_alphanumeric() && c != '_' && c != '-'
        }
    }) {
        let cleaned = piece
            .trim_matches(|c: char| matches!(c, '.' | ':' | '/'))
            .replace('"', "");
        if cleaned.len() >= 2 && !out.contains(&cleaned) {
            out.push(cleaned);
            if out.len() >= 12 {
                break;
            }
        }
    }
    out
}

/// Converts arbitrary user/agent queries into safe FTS5 OR-queries without syntax injection,
/// preserving `session_fts` path/symbol tokenchars (`_`, `-`, `:`, `/`, `.`) cleanly.
pub fn sanitize_fts_query(raw: &str) -> String {
    let tokens: Vec<String> = extract_fts_terms(raw, false)
        .into_iter()
        .map(|t| format!("\"{t}\""))
        .collect();
    tokens.join(" OR ")
}
