# Lean formalization

This directory is a self-contained Lean 4 project. The toolchain and Mathlib
revision are pinned by `lean-toolchain`, `lakefile.toml`, and
`lake-manifest.json`.

```sh
lake build
```

`DistanceToInstability.lean` imports the complete development. The modules are
organized by mathematical role:

- `Basic`: raw moments and merge identities;
- `Scatter`: multivariate trace-scatter merge and exact lower-endpoint algebra;
- `DenseInteractions`: additive lifting of dense finite-rank pair kernels;
- `Attainability`: radius balls and attainable-set nesting;
- `Extremizer`, `Localization`, `FirstOrder`, `SupportTwo`, and `Endpoint`: PCC
  endpoint algebra, localization, and normal-cone incompatibility kernels;
- `FastCertificate`: sensitivity normalization, maximum closure, and DTI
  domination for sorted-score safety certificates;
- `Optimization`: reachable-state images and bad-set reductions;
- `RobustDecision`: selective decisions, threshold monotonicity, and robust
  envelopes;
- `Bayesian`: completion and posterior identities.

[`SHORT_PAPER.md`](SHORT_PAPER.md) gives a human-readable, result-by-result
crosswalk for the primary theory paper, including the exact declarations that
support the sharp PCC and reachable-state reduction kernels.
[`theorem_registry.json`](theorem_registry.json) is the machine-authoritative
map from both monograph and short-paper locators to Lean declarations. It
distinguishes `full`, `kernel`, and `paper-proof` coverage. The repository
verifier checks every listed source and declaration against the selected
manuscript and rejects accidental claims of Lean coverage for paper-only
results.
