# Computing Distance to Instability from Additive Summaries

Marc Harary<br>
Department of Computer Science, University of Illinois Urbana--Champaign<br>
[mharary2@illinois.edu](mailto:mharary2@illinois.edu) · correspondence:
[hararymarc2@gmail.com](mailto:hararymarc2@gmail.com)

This repository contains the paper, Lean 4 development, proofs, experiments,
and reproducibility package for a general method for computing distance to
instability (DTI) from fixed-dimensional additive data summaries.

**Start here:**
[paper PDF](paper/short_theory_paper.pdf) ·
[LaTeX source](paper/short_theory_paper.tex) ·
[Lean guide](formalization/SHORT_PAPER.md) ·
[expanded NP-completeness proof](docs/WEAK_NP_COMPLETENESS.md) ·
[reproduction guide](docs/REPRODUCIBILITY.md)

## Scope

For statistics of the form

```text
M(D) = sum_{z in D} psi(z),            T(D) = phi(|D|, M(D)),
```

the framework computes or certifies which decisions are reachable after a
bounded number of record replacements. It applies to means, variances,
covariances, correlation, fixed-dimensional regression, contingency tables,
polynomial moment tests, and other procedures determined by a fixed number of
additive features.

The central construction is not specific to Pearson correlation and is not
specific to differential privacy. PCC is the principal worked example: its
continuous addition problem admits a universal two-support theorem, improving
the generic polynomial-feature support bound without defining the scope of the
general method.

### What is general, and what is PCC-specific?

| Result | Scope |
|---|---|
| Exact replacement = removal + equal-cardinality addition | Any additive summary |
| Multidimensional subset-sum removal | Any integer-scaled feature map |
| Common-score endpoint localization | Differentiable summary objectives on compact stratified domains |
| `(ell+1)^p` support bound | Degree-`ell` polynomial features on a `p`-dimensional box |
| Projected-hypersimplex and sorted-moment outer certificates | General bounded additive summaries under the stated assumptions |
| Conversion from reachable profiles to DTI, robustness, and private release | Any represented nested reachable-state profile |
| Weak NP-completeness of exact discrete reachability | Binary-`y` zero-PCC deletion and scalar full replacement |
| Sharp two-support endpoint theorem | Pearson correlation on a box |

## Main results

- **Exact factorization.** Every radius-`K` replacement state decomposes into
  an exact subset-removal state and an equal-size added batch.
- **Finite continuous reduction.** A common-score theorem localizes regular
  addition endpoints; polynomial summaries on boxes have support bounded
  independently of the batch size.
- **Sharp PCC geometry.** For Pearson correlation, two support points always
  suffice, and one does not.
- **Matched algorithms and hardness.** Lattice convolution gives an exact
  pseudopolynomial removal algorithm. The corresponding exact reachability
  problem is weakly NP-complete; the full reductions are
  [written out separately](docs/WEAK_NP_COMPLETENESS.md).
- **Range-independent certificates.** Projected-hypersimplex and sorted-moment
  constructions provide one-sided outer certificates when exact reachability
  is too expensive.
- **Reuse across decisions.** One nested reachable-summary profile yields
  decision-change radii, textbook DTI, finite-sample robustness certificates,
  categorical smooth sensitivity, and selectively correct private release.

## Reading the examples

The [UK Biobank calculation](experiments/uk_biobank_snp_radius.py) uses six
published counts. The first reversal takes 1,272 replacements, so the
distance to instability is 1,271. The [cohort experiments](experiments/results/cohort-scale/README.md)
compare abstention and error near a decision threshold. The [paper guide](paper/README.md)
links the scan, simulation results and small-sample calculations.

## Artifacts

| Path | Contents |
|---|---|
| [`paper/short_theory_paper.pdf`](paper/short_theory_paper.pdf) | Theory paper with a GWAS edit audit and a comparison of PTR with direct private release |
| [`paper/short_theory_paper.tex`](paper/short_theory_paper.tex) | Primary paper source |
| [`paper/distance_to_instability.pdf`](paper/distance_to_instability.pdf) | Supplementary archival monograph |
| [`formalization/SHORT_PAPER.md`](formalization/SHORT_PAPER.md) | Result-by-result Lean coverage guide |
| [`formalization/theorem_registry.json`](formalization/theorem_registry.json) | Machine-checked theorem/declaration registry |
| [`experiments/`](experiments/) | Frozen results, reproduction drivers, and data provenance |
| [`experiments/figure_registry.json`](experiments/figure_registry.json) | Figure-to-code and figure-to-evidence map |
| [`experiments/claim_evidence.json`](experiments/claim_evidence.json) | Empirical claim-to-evidence map |
| [`REPRODUCIBILITY.sha256`](REPRODUCIBILITY.sha256) | Integrity manifest for released artifacts |

## Formal verification boundary

The Lean development checks the reusable algebraic and order-theoretic kernels;
it does not label every manuscript theorem as fully formalized. In particular,
the sharp PCC result is assembled in the paper from machine-checked derivative,
mean-saddle, endpoint-localization, and normal-cone kernels, while the global
analytic assembly remains a paper proof. The complexity and NP-completeness
arguments are also paper proofs.

The authoritative coverage status is
[`formalization/theorem_registry.json`](formalization/theorem_registry.json):

- `full` means the listed Lean declaration proves the stated result;
- `kernel` means Lean checks named ingredients and the manuscript supplies the
  global assembly; and
- `paper-proof` means no Lean claim is made.

See [`formalization/SHORT_PAPER.md`](formalization/SHORT_PAPER.md) for the
human-readable crosswalk and exact declarations.

## Reproduce and audit

The fastest integrity check uses only Python's standard library:

```sh
python3 experiments/reproduce.py verify
```

Useful top-level commands:

| Command | Purpose |
|---|---|
| `make verify` | Check committed artifacts, registries, and hashes |
| `make quick` | Rerun the dependency-free exact small-instance suite |
| `make proofs` | Compile the pinned Lean 4 development |
| `make short-paper` | Compile the primary theory paper |
| `make paper` | Compile the supplementary monograph |
| `make certificates` | Run the exact one- and two-record PCC certificates |
| `make full` | Rerun the public-data empirical suite |

Fresh outputs are written to ignored reproduction directories; committed
reference artifacts are not silently overwritten. See
[`experiments/README.md`](experiments/README.md) for expected cost,
[`experiments/DATA_SOURCES.md`](experiments/DATA_SOURCES.md) for provenance and
terms, and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the complete
audit path.

## Repository structure

| Directory | Contents |
|---|---|
| [`paper/`](paper/) | Paper and monograph sources, PDFs, bibliography, and figures |
| [`formalization/`](formalization/) | Pinned Lean project and theorem coverage maps |
| [`experiments/`](experiments/) | Reproduction code, frozen aggregate evidence, and registries |
| [`docs/`](docs/) | Expanded proofs, reproducibility documentation, and data provenance |

The [data guide](experiments/DATA_SOURCES.md) identifies upstream inputs.
Published results omit participant identifiers, row-level edit locations
for human cohorts and machine hostnames. The scan and the simulations
report agreement with the empirical decision. They do not establish a
clinical association.

## Citation and license

Machine-readable citation metadata are in [`CITATION.cff`](CITATION.cff).
No open-source license has yet been selected; see [`LICENSE.md`](LICENSE.md).
Third-party datasets are not redistributed and retain their original terms.
