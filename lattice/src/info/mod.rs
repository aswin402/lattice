pub mod compression;
pub mod lexical;

pub use compression::{
    compressed_len, compression_similarity, intrinsic_density, ncd, PrefixDictNovelty,
};
pub use lexical::{
    jensen_shannon_divergence, tokenize_identifiers, CorpusBm25, PhaseShiftDetector,
};
