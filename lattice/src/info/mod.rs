pub mod compression;
pub mod engram;
pub mod lexical;
pub mod quantizer;

pub use compression::{
    compressed_len, compressed_len_fast, compression_similarity, intrinsic_density,
    intrinsic_density_fast, ncd, PrefixDictNovelty,
};
pub use engram::{canonicalize_surjective, EngramBoilerplateTable, EngramPhraseIndex};
pub use lexical::{
    jensen_shannon_divergence, tokenize_identifiers, CorpusBm25, PhaseShiftDetector,
};
pub use quantizer::{
    compute_beta_lloyd_max, fwht_inplace_orthonormal, project_sparse_to_dense,
    spherical_cap_noise_floor, BitPlaneQuantizedVec, FeatureInterner, InternedSparseVec,
    QuantBits, QuantizedQueryPlanes, TurboVecCodebook, ZeroFnBitSignature,
};
