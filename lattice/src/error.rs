use thiserror::Error;

/// Typed library errors for LATTICE. Production paths propagate these cleanly without panics.
#[derive(Debug, Error)]
pub enum LatticeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("SQLite error: {0}")]
    Sql(#[from] rusqlite::Error),

    #[error("JSON serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("Regex error: {0}")]
    Regex(#[from] regex::Error),

    #[error("Compression error: {0}")]
    Compression(String),

    #[error("Artifact not found in Merkle store: {0}")]
    MissingArtifact(String),

    #[error("Invalid DAG operation: {0}")]
    InvalidDag(String),

    #[error("Protocol safety violation: {0}")]
    ProtocolViolation(String),

    #[error("Invariant violation: {0}")]
    InvariantViolation(String),

    #[error("Subagent isolation violation: {0}")]
    SubagentViolation(String),

    #[error("Invalid model or budget configuration: {0}")]
    InvalidConfig(String),
}

pub type Result<T> = std::result::Result<T, LatticeError>;
