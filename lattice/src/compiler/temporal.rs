//! Layer 1e: Bitemporal Coordinates (`valid_at` × `known_at`) & Allen's 13 Interval Algebra Relations.
//!
//! Orthogonalizes real-world/document validity time (`valid_from..valid_to`) from system
//! ingestion/belief time (`known_at`), enabling:
//! 1. Exact deterministic classification of all **13 Allen (1983) Interval Algebra relations**.
//! 2. Deterministic temporal conflict detection across overlapping intervals on the same resource.
//! 3. Exact `as_of(valid_at, known_at)` bitemporal historical state slicing.
//! 4. Deterministic `ttl_turn` (`forget_after`) expiry feeding directly into DRed TMS retraction.

use crate::types::{NodeId, ResourceKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Half-open or closed-point discrete interval `[start, end]` where `end == None` means open (`+∞`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TimeInterval {
    pub start: u64,
    pub end: Option<u64>,
}

impl TimeInterval {
    pub fn open_from(start: u64) -> Self {
        Self { start, end: None }
    }

    pub fn closed(start: u64, end: u64) -> Self {
        Self {
            start,
            end: Some(end.max(start)),
        }
    }

    fn effective_end(&self) -> u64 {
        self.end.unwrap_or(u64::MAX)
    }

    /// True if timestamp `t` falls inside `[start, end]` (inclusive start, exclusive closed end unless point interval).
    pub fn contains_point(&self, t: u64) -> bool {
        if t < self.start {
            return false;
        }
        match self.end {
            None => true,
            Some(e) if e == self.start => t == self.start,
            Some(e) => t < e,
        }
    }
}

/// All 13 mutually exclusive, collectively exhaustive Allen Interval Algebra relations (Allen 1983).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AllenRelation {
    Before,       // a.end < b.start
    After,        // b.end < a.start
    Meets,        // a.end == b.start
    MetBy,        // b.end == a.start
    Overlaps,     // a.start < b.start < a.end < b.end
    OverlappedBy, // b.start < a.start < b.end < a.end
    During,       // b.start < a.start && a.end < b.end
    Contains,     // a.start < b.start && b.end < a.end
    Starts,       // a.start == b.start && a.end < b.end
    StartedBy,    // a.start == b.start && b.end < a.end
    Finishes,     // b.start < a.start && a.end == b.end
    FinishedBy,   // a.start < b.start && a.end == b.end
    Equals,       // a.start == b.start && a.end == b.end
}

impl AllenRelation {
    /// True if the two intervals share strictly positive temporal overlap (potential temporal contradiction).
    pub fn is_overlapping(&self) -> bool {
        !matches!(
            self,
            Self::Before | Self::After | Self::Meets | Self::MetBy
        )
    }
}

/// Exact deterministic classifier for all 13 Allen (1983) interval relations.
pub fn classify_allen(a: TimeInterval, b: TimeInterval) -> AllenRelation {
    let a1 = a.start;
    let a2 = a.effective_end();
    let b1 = b.start;
    let b2 = b.effective_end();

    if a1 == b1 && a2 == b2 {
        AllenRelation::Equals
    } else if a2 < b1 {
        AllenRelation::Before
    } else if b2 < a1 {
        AllenRelation::After
    } else if a2 == b1 && a1 < a2 {
        AllenRelation::Meets
    } else if b2 == a1 && b1 < b2 {
        AllenRelation::MetBy
    } else if a1 == b1 {
        if a2 < b2 {
            AllenRelation::Starts
        } else {
            AllenRelation::StartedBy
        }
    } else if a2 == b2 {
        if a1 > b1 {
            AllenRelation::Finishes
        } else {
            AllenRelation::FinishedBy
        }
    } else if a1 < b1 && b1 < a2 && a2 < b2 {
        AllenRelation::Overlaps
    } else if b1 < a1 && a1 < b2 && b2 < a2 {
        AllenRelation::OverlappedBy
    } else if a1 > b1 && a2 < b2 {
        AllenRelation::During
    } else {
        AllenRelation::Contains
    }
}

/// Bitemporal coordinate record attached to a DAG node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitemporalRecord {
    pub node_id: NodeId,
    pub resource: Option<ResourceKey>,
    /// System/belief coordinate: turn index when the agent learned this record.
    pub known_at: u64,
    /// Real-world/document validity interval `[valid_from, valid_to)`.
    pub validity: TimeInterval,
    /// Optional explicit turn-horizon TTL (`forget_after`) after which validity auto-closes.
    pub ttl_turn: Option<u64>,
    /// v0.0.7 (OKF `stale_after`): optional explicit soft review horizon (advisory freshness warning;
    /// orthogonal to hard `ttl_turn` DRed closure — never auto-fabricated with magic defaults!).
    #[serde(default)]
    pub review_after: Option<u64>,
}

/// Layer 1e Bitemporal Index tracking orthogonal `(valid_at, known_at)` state across the trajectory.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BitemporalIndex {
    records: BTreeMap<NodeId, BitemporalRecord>,
    #[serde(skip)]
    by_resource: BTreeMap<ResourceKey, Vec<NodeId>>,
}

impl BitemporalIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds secondary `by_resource` index after deserialization from disk.
    pub fn rebuild_indices(&mut self) {
        self.by_resource.clear();
        for (&nid, rec) in &self.records {
            if let Some(rk) = &rec.resource {
                let list = self.by_resource.entry(rk.clone()).or_default();
                if !list.contains(&nid) {
                    list.push(nid);
                }
            }
        }
    }

    pub fn record_node(
        &mut self,
        node_id: NodeId,
        resource: Option<ResourceKey>,
        known_at: u64,
        valid_from: u64,
        ttl_turn: Option<u64>,
    ) {
        self.record_node_with_review(node_id, resource, known_at, valid_from, ttl_turn, None);
    }

    /// Full v0.0.7 bitemporal registration supporting orthogonal soft `review_after` (`stale_after`)
    /// warnings alongside hard `ttl_turn` expiration.
    pub fn record_node_with_review(
        &mut self,
        node_id: NodeId,
        resource: Option<ResourceKey>,
        known_at: u64,
        valid_from: u64,
        ttl_turn: Option<u64>,
        review_after: Option<u64>,
    ) {
        let rec = BitemporalRecord {
            node_id,
            resource: resource.clone(),
            known_at,
            validity: TimeInterval::open_from(valid_from),
            ttl_turn,
            review_after,
        };
        if let Some(rk) = resource {
            let list = self.by_resource.entry(rk).or_default();
            if !list.contains(&node_id) {
                list.push(node_id);
            }
        }
        self.records.insert(node_id, rec);
    }

    /// Returns true if an open record has crossed its explicitly authored soft `review_after` horizon.
    pub fn is_stale_at(&self, node_id: NodeId, current_turn: u64) -> bool {
        self.records.get(&node_id).is_some_and(|rec| {
            rec.validity.end.is_none()
                && rec.review_after.is_some_and(|ra| current_turn >= ra)
        })
    }

    /// Returns all currently open records whose explicitly authored `review_after` (`stale_after`)
    /// horizon has been crossed (non-blocking advisory warning — records remain queryable!).
    pub fn stale_nodes_at(&self, current_turn: u64) -> Vec<NodeId> {
        self.records
            .values()
            .filter(|rec| {
                rec.validity.end.is_none()
                    && rec.review_after.is_some_and(|ra| current_turn >= ra)
            })
            .map(|rec| rec.node_id)
            .collect()
    }

    /// Closes the real-world validity interval `[valid_from, closed_at)` on SSA kill,
    /// `TestPass` resolution, semantic forget, or TTL expiry.
    pub fn close_validity(&mut self, node_id: NodeId, closed_at: u64) {
        if let Some(rec) = self.records.get_mut(&node_id) {
            if rec.validity.end.is_none() {
                rec.validity.end = Some(closed_at.max(rec.validity.start));
            }
        }
    }

    /// Deterministically expires any open records whose `ttl_turn <= current_turn`.
    /// Returns the newly expired `NodeId`s so DRed TMS can transitively retract dependents.
    pub fn expire_ttls(&mut self, current_turn: u64) -> Vec<NodeId> {
        let mut expired = Vec::new();
        for rec in self.records.values_mut() {
            if rec.validity.end.is_none() {
                if let Some(ttl) = rec.ttl_turn {
                    if current_turn >= ttl {
                        rec.validity.end = Some(current_turn.max(rec.validity.start));
                        expired.push(rec.node_id);
                    }
                }
            }
        }
        expired
    }

    /// Exact bitemporal state slice: returns all nodes known by `known_at` whose validity
    /// interval contained `valid_at` (`known <= known_at && valid_at in [valid_from, valid_to)`).
    pub fn as_of(&self, valid_at: u64, known_at: u64) -> Vec<NodeId> {
        self.records
            .values()
            .filter(|rec| rec.known_at <= known_at && rec.validity.contains_point(valid_at))
            .map(|rec| rec.node_id)
            .collect()
    }

    /// Detects pairwise overlapping temporal records on the same `ResourceKey` using Allen's algebra.
    pub fn detect_temporal_conflicts(
        &self,
        resource: &ResourceKey,
    ) -> Vec<(NodeId, NodeId, AllenRelation)> {
        let mut conflicts = Vec::new();
        let Some(ids) = self.by_resource.get(resource) else {
            return conflicts;
        };
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                if let (Some(ra), Some(rb)) = (self.records.get(&ids[i]), self.records.get(&ids[j]))
                {
                    let rel = classify_allen(ra.validity, rb.validity);
                    if rel.is_overlapping() {
                        conflicts.push((ra.node_id, rb.node_id, rel));
                    }
                }
            }
        }
        conflicts
    }

    /// Detects pairwise overlapping temporal records across ALL tracked resources using Allen's algebra.
    pub fn all_temporal_conflicts(&self) -> Vec<(ResourceKey, NodeId, NodeId, AllenRelation)> {
        let mut all = Vec::new();
        for rk in self.by_resource.keys() {
            for (a, b, rel) in self.detect_temporal_conflicts(rk) {
                all.push((rk.clone(), a, b, rel));
            }
        }
        all
    }

    /// Returns total count of active/historical Allen-overlapping temporal intervals across all resources.
    pub fn total_temporal_conflicts(&self) -> usize {
        self.by_resource
            .keys()
            .map(|rk| self.detect_temporal_conflicts(rk).len())
            .sum()
    }

    pub fn get(&self, node_id: NodeId) -> Option<&BitemporalRecord> {
        self.records.get(&node_id)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}
