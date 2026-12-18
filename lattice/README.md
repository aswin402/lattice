<div align="center">
  <img src="assets/logo.svg" alt="LATTICE Logo" width="72" height="72" />
  <h2>LATTICE Rust Crate (v0.0.1)</h2>
  <p><em>Liveness-Aware, Theory-Tuned, Invariant-Certified Context Engine</em></p>
</div>

See the root [README.md](../README.md) and [Documentation Hub](../docs/README.md) for the full project guide, mathematical formulation, research dossiers, and benchmark results.

## Quick Commands (`just` + `forge`)

Run from the repository root (`..`):

```sh
just ci          # Zero-unwrap check, strict forge clippy, forge test, forge release build
just bench       # Run full 7-workload x 7-strategy benchmark arena
just ablate      # Run 10-variant layer-by-layer ablation suite
just stress      # Run W6 adversarial bug & protocol stress suite
just demo        # Exercise all 12 context tools & subagent isolation
```

Or invoke `forge` directly inside `lattice/`:

```sh
forge test --offline
forge build --release --offline
forge run --release --offline -- bench
```
