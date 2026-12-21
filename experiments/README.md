# Experiments

For the short paper's [cohort-scale benchmark](results/cohort-scale/README.md),
the archived counts, plot, data sources, parameter grid and reproduction
command are available together. The benchmark examines whole-record replacement
on observed cohorts of up to 479,035 people and simulated cohorts up to 100,000.

## Reproduction levels

Run commands from the repository root. There are three deliberately separate
levels:

1. `python3 experiments/reproduce.py verify` reads the committed result files,
   checks the scientific invariants in `expected_results.json`, validates the
   claim, figure, and theorem registries and their required manifest coverage,
   and verifies every published artifact in `REPRODUCIBILITY.sha256`. It needs no scientific
   Python packages and performs no downloads.
2. `python3 experiments/reproduce.py quick` reruns the dependency-free exact
   lattice benchmark and exhaustive cross-check on 24 seeded instances. It
   writes to `experiments/reproduced-results/` and normally takes seconds.
3. `.venv/bin/python experiments/reproduce.py full` downloads all public
   inputs, repeats the lattice benchmark five times, reruns every case study,
   regenerates figures, hashes the input cache, and validates the new results.
   This includes the six-family atlas, real-data ANOVA/regression/Hotelling
   examples, deletion-radius release-schedule comparisons, compactness diagnostics, and the
   end-to-end full-replacement validation. It is
   CPU-, network-, and storage-intensive because the Criteo input has
   13,979,592 rows and the exhaustive profiles enumerate millions of subsets.

Set up the exact Python 3.11 environment with `make setup`. To resume a partial
full run, pass `--resume`; otherwise the driver refuses to use a nonempty
output directory. Choose alternate locations with `--output` and `--cache`.
The committed `results/` tree is never the runner's default output.

Container alternative (Python 3.11.11 on a minimal Debian 12 base; use the GCP
recipe below when matching the original Python 3.11.2 patch release matters):

```sh
docker build -f experiments/Dockerfile -t distance-to-instability-experiments .
docker run --rm distance-to-instability-experiments verify
```

The base image is pinned by digest, and all Python packages are pinned by exact
version. Debian security updates for `curl` can advance at image-build time;
their version is captured in `environment.json`, and downloaded inputs are
independently hashed, so a transfer-tool update cannot pass unnoticed as a
data change.

For a full container run, bind-mount persistent cache and output directories:

```sh
mkdir -p experiments/data-cache experiments/reproduced-results
docker run --rm \
  -v "$PWD/experiments/data-cache:/repo/experiments/data-cache" \
  -v "$PWD/experiments/reproduced-results:/repo/experiments/reproduced-results" \
  distance-to-instability-experiments full --resume
```

The reproduction driver records platform, Python, package, Git, Lean, and LaTeX metadata in
`environment.json`. The full run also writes `input-checksums.sha256`.
Downloaded data, precise scopes, licenses/terms, and citations are documented
in [`DATA_SOURCES.md`](DATA_SOURCES.md).

The stable provenance interfaces are
[`claim_evidence.json`](claim_evidence.json), which gives exact JSON pointers
for manuscript claims, and [`figure_registry.json`](figure_registry.json),
which maps every manuscript figure to source code, evidence, released output,
and its reproduction command. The verifier requires the figure registry to
match the manuscript's figure labels exactly.

## Extended monograph suite

The original `full` mode reproduces the committed empirical atlas.  The
separate extended suite adds deeper exact-certificate, replacement, privacy,
and multivariate experiments without changing that baseline:

```sh
.venv/bin/python experiments/run_venue_suite.py \
  --output experiments/venue-results \
  --workers 8 \
  --privacy-replicates 2000
```

Use `--quick` for a smoke test. Sage is required for the exact OLS, PCC
sharpness, and directed-rounding distribution packages; the sorted-score DTI
packages use ordinary Python. The suite contains sixteen modules:

1. exact rational closed-form anchors for bounded means and variances, the
   rational one-record PCC certificate, and a separate Sage real-algebraic
   two-record PCC certificate;
2. expanded KKT, projected-geometry, degeneracy, and end-to-end PCC
   replacement diagnostics;
3. an exact rational global convex certificate for bounded variance and a
   rank-stratified two-predictor OLS replacement study with exhaustive grid
   anchors and a public-data case;
4. an exact rational multivariate total-scatter certificate on a continuous
   two-dimensional box;
5. exact one-replacement real-algebraic endpoints for both coefficients in a
   two-predictor OLS instance;
6. an exact two-record simple-OLS batch certificate and independent numerical
   cross-check;
7. directed-rounding normal, Student-t, chi-square, and low-df F cutoffs;
8. adaptive certified comparison of exact rational and algebraic endpoints
   with those transcendental boundaries;
9. exact bounded-treewidth interaction reachability with exhaustive checks;
10. exact partition-lattice lifts and edit-ball reachability for dense
    finite-rank interactions;
11. exact normal-cone sign and algebraic sharpness audits for the PCC
    two-support theorem;
12. exact OLS deletion profiles against influence, greedy, and random controls;
13. exact-rational sorted-score and adjacency-coherent moment-box DTI
    certificates, including exhaustive finite-alphabet validation, public-data
    PCC profiles, and scaling through 100,000 records;
14. a complete-state adversarial audit of those certificates, including two
    non-PCC decisions, aligned exact-DTI selective-release baselines, replayable
    witnesses, and repeated domain/precision/runtime stress;
15. a matched private-decision benchmark comparing exact and certified PTR
   with analytic-Gaussian release of the complete jointly calibrated additive
   summary, including identical public priors, abstention losses, and separate
   population and empirical-oracle risks;
16. a complete-state two-predictor OLS benchmark with regular and
   near-collinear designs, exact DTI, a globally sensitivity-one six-moment box
   score, and the same jointly calibrated Gaussian comparator;
17. a 24,000-profile full-replacement privacy-utility grid with Monte Carlo
   standard errors; and
18. genuine replacement-ball studies for the public-data Criteo and HMDA
   four-cell tables.

[`venue_suite_registry.json`](venue_suite_registry.json) maps each claim to
its driver, guarantee level, and evidence class.  Continuous
PCC searches remain numerical diagnostics; the registry does not promote them
to certified global solves. The top-level `REPRODUCIBILITY.sha256` is the
authoritative byte-level manifest for the registry, and the main verifier fails
if the registry is absent, malformed, or omitted from that manifest.

## Individual experiment drivers

`benchmark_removal.py` empirically checks the exact lattice reachability layer
from the paper. It uses only the Python standard library.

The benchmark contains four suites:

1. exhaustive subset enumeration versus five-moment reachability on 24 seeded
   small instances;
2. scaling in `n` over a fixed nine-point alphabet;
3. output-sensitive scaling on nearly collision-free moment sums; and
4. scaling as the integer coordinate range grows.

Run it with:

```sh
python3 experiments/benchmark_removal.py \
  --output experiments/results/removal-benchmark.json
```

The JSON output includes machine metadata, reachable-state counts, endpoint
errors, and wall-clock times. Timings are prototype measurements, not an
optimized implementation or a direct benchmark of the NC construction.

`certified_pcc_endpoint.py` is the dependency-free exact continuous-layer
example:

```sh
python3 experiments/certified_pcc_endpoint.py
```

It uses rational arithmetic to enumerate the complete corner/edge candidate
set for the paper's declared one-record PCC instance, compares the algebraic
correlations by exact signed squares, and writes endpoint witnesses and
rational isolating intervals to `results/certified-pcc/`. It is deliberately a
small auditable certificate, not a replacement for general-purpose real
quantifier-elimination software.

`certified_pcc_batch_endpoint.py` is the exact two-record counterpart:

```sh
sage -python experiments/certified_pcc_batch_endpoint.py
```

It enumerates all 36 integer multiplicity patterns and all 124
boundary/interior strata, isolates and orders the resulting real-algebraic
stationary candidates exactly, and checks the winning stationarity equations
in $\mathbb Q(\sqrt{21})$.  It is an executable instance certificate rather
than a general quantifier-elimination implementation.

`global_certificate_ols.py` closes two previously separate implementation
loops:

```sh
.venv/bin/python experiments/global_certificate_ols.py
```

Its variance component uses exact `Fraction` arithmetic to construct the
projected retained-moment polygon, combine it with the exact continuous
quadratic-moment hull on `[-1,1]`, and return rational outer endpoints and
witnesses. Exhaustive equal-weight replacement supplies the independent true
endpoint. Its two-predictor OLS component exhausts removals and all unordered
one- and two-record batches over `{-1,0,1}^3`; a deterministic Sobol design and
local polishing enlarge those anchors to numerical continuous-box profiles.
Predictor-rank and constant-response radii are computed combinatorially, and a
UCI Concrete Slump case is included without outcome-based sample selection.

`fast_dti_certificate.py` implements the sorted-score practical path. It sorts
record scores and coordinate moments once, evaluates every safety comparison
in exact rational arithmetic, and combines a Taylor certificate with an
adjacency-coherent moment-box certificate. Thirty exhaustive finite-alphabet
instances validate the DTI interval and sensitivity-one PTR score; five public
datasets exercise the full replacement certificate, and a synthetic scaling
study reaches 100,000 records. Run it with:

```sh
.venv/bin/python experiments/fast_dti_certificate.py
```

`fast_dti_stress.py` is the adversarial validation layer for that path.  It
enumerates complete four-point PCC state spaces through exact DTI six, audits
every relevant adjacency and reachable-box inclusion, serializes replayable
upper witnesses, and repeats the same certificate logic for bounded variance
and a studentized-mean decision (including zero-variance singular strata).  It
also compares fast PTR with exact-DTI PTR, the optimal radial selective
recurrence, and a zero-score control over a full privacy-budget grid, then
repeats timing, public-domain, and fixed-point-precision sweeps. Run it with:

```sh
.venv/bin/python experiments/fast_dti_stress.py
```

`bayesian_dti.py` keeps the privacy guarantee worst case while using a public
prior for abstention updating, Bayes-optimal completion, and the objective of
a quotient-graph private-channel linear program.  It exactly enumerates three
finite histogram models (PCC, Studentized mean, and variance), compares exact
and fast DTI, and checks the completion-regret bound.

```bash
.venv/bin/python experiments/bayesian_dti.py
```

`matched_privacy_benchmark.py` performs the direct comparison that the
selective-release experiments alone cannot answer.  On complete histogram
spaces for PCC, near-singular PCC, Studentized means, and variance decisions,
it compares exact-DTI and sorted-score PTR with release of the full additive
summary under analytic Gaussian noise.  The Gaussian covariance is calibrated
against the joint replacement-sensitivity set and selected on a public
validation stream; a disjoint stream reports population and empirical-oracle
risk--coverage curves under identical priors and abstention costs.

```bash
.venv/bin/python experiments/matched_privacy_benchmark.py
```

`matched_privacy_regression.py` repeats that design for the sign of the first
slope in a bounded two-predictor OLS model.  It exhausts the replacement graph,
including singular Gram strata, and audits an adjacency-coherent six-moment
box score on every edge before using it in PTR.

```bash
.venv/bin/python experiments/matched_privacy_regression.py
```

`multivariate_trace_certificate.py` constructs the projected retained-state
polytope for the feature map `(z_1,z_2,z_1^2+z_2^2)` and solves its exact
piecewise-quadratic convex certificate by rational active-set enumeration.
Independent dataset--radius cases can be distributed with `--jobs`.
`certified_ols_coefficient.py` uses Sage real-algebraic root isolation to cover
all one-replacement predictor faces for both slopes in a declared rational
two-predictor regression. `validated_distribution_boundaries.py` isolates
normal, Student-t, chi-square, and F cutoffs with Arb balls and exact dyadic
bisection. `interaction_treewidth.py` supplies the nonadditive bounded-width
message-passing experiment, while `finite_rank_interactions.py` supplies the
dense finite-rank lift.  The scripts under `research/ols-batch/`,
`research/pcc-support/`, and `research/certified-boundaries/` execute the
two-record OLS certificate, the sharp two-support PCC audit, and the adaptive
endpoint-to-boundary comparison. `ols_baseline_comparison.py` aligns exact OLS
deletion endpoints with three transparent heuristic controls.

The five-run GCP benchmark and its interpretation are recorded in
[`results/gcp-e2-standard-4.md`](results/gcp-e2-standard-4.md). A compact,
machine-readable summary is in
[`results/gcp-e2-standard-4-summary.json`](results/gcp-e2-standard-4-summary.json).

`real_data_robustness.py` downloads five public datasets and computes
exhaustively enumerated fixed-cardinality deletion envelopes. Its canonical experiment enumerates all
subsets through five deletions on seeded samples of 64 records, and its
replication experiment uses 20 seeded samples per dataset. Run it with:

```sh
python3 experiments/real_data_robustness.py
```

`gwas_hapmap.py` performs a genome-wide correlation scan on the PLINK tutorial
bundle, then computes exhaustive-search deletion profiles through radius five for the
known simulated-trait SNP and the SNP nearest the Bonferroni threshold:

```sh
python3 experiments/gwas_hapmap.py
```

The HapMap genotypes are real; the quantitative teaching phenotype is
simulated. The script and figures label this distinction explicitly.
The tutorial archive is frozen at SHA-256
`ece80a18bb9418318dc41e6e2afbf80fc386bbb51809c75f35f1238385b84c70`.
To reproduce the independent source reconciliation with a supplied PLINK
v1.9.0 (27 Sep 2026) binary, run:

```sh
.venv/bin/python experiments/reconcile_plink_gwas.py \
  --plink /path/to/plink \
  --archive /path/to/hapmap1.zip
```

The resulting `results/gwas/plink_reconciliation.json` records the PLINK raw
`qassoc` output, an independent Pearson/OLS computation, the committed scan,
input and executable hashes, and the documented PLINK 1.07 `--adjust` bug that
explains the conflicting legacy tutorial adjusted-file example. Allele
orientation may reverse coefficient signs, so the cross-method comparison uses
the absolute t statistic and two-sided p-value.

The real-data and GWAS experiments require the packages in
`requirements-lock.txt`. Downloaded inputs are cached under `experiments/data-cache`
and are not committed. Generated results, figure data, and paper-ready PDF and
PNG figures are documented in [`results/README.md`](results/README.md).

All real-data and GWAS profiles in this directory use deletion adjacency.
They validate and illustrate the paper's subset-removal layer, but are not
silently presented as full bounded-replacement profiles; the addition stage is
a separate part of the replacement decomposition.

Every empirical significance predicate uses the weak boundary
`p_value <= alpha`; for PCC this is equivalent to `abs(r) >= tau`. The PCC
deletion oracle is total: a retained sample with fewer than three observations
or with zero variance in either coordinate receives the separate label `u`,
and reaching `u` counts as a decision change. Floating-point distributional
comparisons remain numerical labels even when subset enumeration is exhaustive.

`additive_stress.py` is the broader empirical-atlas driver:

```sh
python3 experiments/additive_stress.py
```

It applies one exhaustive fixed-cardinality deletion engine to Criteo randomized
visit outcomes, a descriptive HMDA approval-rate audit, and a one-sample
industry-return t test; runs controlled null/alternative table simulations;
compares global p-value perturbation, randomized response, inverse sensitivity,
and two radial schedules across parameter values; computes the exact probability that random
deletion finds an adversarial subset; and measures a triangle-count
non-additivity obstruction on a public Facebook graph. Generated data and
figures are under `results/additive-stress/`. Raw source files are cached but
not committed.

`tightness_validation.py` directly probes the two continuous claims that the
deletion-only experiments do not address:

```sh
python3 experiments/tightness_validation.py
```

For the removal layer it exhaustively enumerates the discrete PCC endpoints on
72 controlled datasets and compares all 576 endpoints with multistart numerical
optimization over the hypersimplex. It records integrality, endpoint gaps,
false threshold crossings, and exhaustive-search-versus-relaxed decision-radius labels. It also reruns the
three-point fractional counterexample from the appendix. For the addition
layer it tests batches of size 10 and 12: an independent Sobol-initialized
global heuristic is compared with a legacy conservative search over every
integer multiplicity partition having at most eight parts, after which all
atoms are released and repolished independently. The sharp theorem proved
later reduces exact PCC support to two; retaining the older superset search
makes this an independent numerical diagnostic. The continuous optimizers are
not certified replacements for the proofs. Results and the paper-ready figure
are under `results/tightness/`. Because SciPy optimizer trajectories can vary
slightly across supported builds, fresh-run verification uses declared
scientific tolerances for continuous gaps while the committed reference bytes
remain covered exactly by the SHA-256 manifest.

`full_replacement_validation.py` closes the composition loop:

```sh
python3 experiments/full_replacement_validation.py
```

For PCC it enumerates every removal subset on four controlled datasets and
passes every retained sample to the bounded multiplicity-localized addition
solver. The selected endpoints are expanded into independently movable atoms
and repolished in the unrestricted parameterization. For a non-PCC example it
uses the analytic bounded-addition formula for scalar variance; the attainable
profile is analytic, while the reported decision radius uses floating-point
chi-square comparisons. Finally, 160 exhaustively generated variance
replacement profiles drive diagnostic power, false-positive, false-negative,
abstention, and oracle-disagreement curves for the pointwise radial schedule,
Laplace-style schedule, randomized response, and inverse sensitivity. Results
and the four-panel figure are under `results/full-replacement/`.

`family_atlas.py` stress-tests the master theorem beyond PCC:

```sh
python3 experiments/family_atlas.py
```

It exhaustively enumerates every fixed-cardinality deletion through radius four
for six decision families: one-sample t, variance, two proportions, three-group
ANOVA, PCC/simple slope, and two-sample Hotelling T-squared. The controlled
phase diagram contains 120 fixed-seed `(family,n,effect)` cells; an independent
repeated-sampling study contains 720 exhaustively enumerated profiles. Three
real-data examples
are deliberately selected near the 0.05 boundary from 100 fixed-seed samples:
penguin body-mass ANOVA by species, a two-predictor concrete-slump regression
F test, and an NHANES two-dimensional mean test of BMI and systolic blood
pressure by sex. The same driver evaluates five decision/release formulas and
compares the pointwise radial recurrence with the Laplace-style schedule as a
diagnostic conditional on the supplied deletion-radius labels. Finally, exact
scalar calculations and constructive PCC batches show why a compact record
domain is substantive rather than cosmetic. Results and five paper-ready figures are under
`results/family-atlas/`.

`oracle_applications.py` tests the oracle interface itself rather than another
single statistic:

```sh
.venv/bin/python experiments/oracle_applications.py
```

It reuses the committed Criteo and HMDA four-cell states and adds fixed-seed
portfolio, sensor-monitoring, and plurality/runoff examples. Each application
computes its exhaustive fixed-cardinality deletion profile once and evaluates
four
or five different unsafe sets on that shared state set. The 22 queries include
significance and p-value bins, practical-effect and compliance thresholds,
portfolio-weight and short-sale changes, trend alarms and fit-quality flags,
and winner, top-two, close-race, and runoff decisions. The driver records
explicit witnesses, first-hit radii, the exact combinatorial fraction of
radius-k subsets that are actually
counterexamples, the state searches avoided by reuse, and two radial release-
schedule outputs. Results,
the four-panel overview, and print-readable `*_top` and `*_bottom` main-text
figures are under `results/oracle-applications/`. These are deletion
experiments; their schedule plots are not replacement- or add/remove-DP
guarantees and do not stand in for the paper's numerically evaluated
full-replacement variance study.

## Reproducibility contract

The verifier treats combinatorial state counts, exact endpoint agreement,
selected decision-change and deletion-reversal radii, decisions, test counts, release-schedule inequalities,
compactness limits, and obstruction ratios as invariants. It does not require
equal wall-clock timing, host metadata, or byte-identical freshly rendered
PDFs. The committed reference artifacts and the claim-to-evidence registry are
covered by the top-level byte-level SHA-256 manifest. The verifier also checks
the registry's schema and declared package boundary. This distinction prevents
benign machine or renderer
variation from being mistaken for a scientific failure while still detecting
edits to the released artifacts.

The numerical code uses fixed seeds and no hidden services. Network access is
needed only to populate the public-data cache. If an upstream URL changes,
reuse a cache whose hash matches a preserved `input-checksums.sha256`, or
record and disclose the new hash. Do not replace the teaching phenotype in the
GWAS example with a biomedical outcome without changing the claims and ethics
review accordingly.
