pub mod eviction;
pub mod lazysweep;

pub use eviction::{AdaptiveCachePrior, CacheKey};
pub use lazysweep::{LazySweepScheduler, SweepDecision, SweepReason};
