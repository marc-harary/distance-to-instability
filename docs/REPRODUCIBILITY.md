# Reproducibility and provenance

The repository uses four independently inspectable layers.

1. **Paper.** `paper/short_theory_paper.tex` compiles to the primary released
   paper; `paper/distance_to_instability.tex` compiles to the supplementary
   archival monograph. Both use the repository bibliography, and figure source
   links are embedded in the manuscripts.
2. **Formalization.** `formalization/DistanceToInstability.lean` imports the
   pinned Lean development. `formalization/SHORT_PAPER.md` gives the readable
   crosswalk, while `formalization/theorem_registry.json` maps every indexed
   monograph and short-paper result to its declarations or explicitly marks it
   as a paper proof.
3. **Experiments.** `experiments/reproduce.py` is the single entry point.
   `experiments/claim_evidence.json` maps claims to exact JSON pointers, and
   `experiments/figure_registry.json` maps every figure to code, evidence, and
   output.
4. **Integrity.** `experiments/verify_results.py` validates scientific
   invariants and registry structure. `REPRODUCIBILITY.sha256` then checks the
   exact released bytes.

## Minimal audit

```sh
make verify
make proofs
make short-paper
make paper
```

`make quick` additionally runs a fresh dependency-free lattice experiment and
the exact one-record PCC certificate. `make certificates` adds the SageMath
two-record certificate. `make full` rebuilds the public-data atlas in the
ignored `experiments/reproduced-results/` directory; it never overwrites the
committed reference results. `make venue` runs the larger modular suite; its
exact OLS and directed-rounding distribution modules require SageMath, while
the remaining modules use the locked Python environment.

## Provenance rules

- Generated figures must have one entry in `experiments/figure_registry.json`.
- Empirical claims must have a stable claim ID and exact evidence pointers in
  `experiments/claim_evidence.json`.
- Lean coverage must be declared in `formalization/theorem_registry.json`.
- Raw third-party data are not committed. Their URLs, terms, and hashes are in
  `experiments/DATA_SOURCES.md` and the input checksum manifest.
- Reference result files are treated as immutable release artifacts. Fresh
  runs write elsewhere and are compared against invariant expectations.
- Any intentional release-byte change requires regenerating
  `REPRODUCIBILITY.sha256` after all checks pass.

The build targets write PDFs to `output/pdf/`. The reference copies in
`paper/` retain their release checksums. Local PDF identifiers may vary
with the build directory even when every page is identical.
