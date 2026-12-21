# Empirical results

The public-data atlas and lattice benchmarks were first run on 2026-11-14 on a
Google Cloud `e2-standard-4` instance (4 logical CPUs, 16 GB RAM, Debian 12).
The expanded canonical suite was rerun on the same retained VM under Python
3.11.2, including the continuous-layer diagnostic, six-family atlas, additional
real-data tests, privacy frontiers, and compactness stress tests. Full package
metadata and cached-input hashes from that run are committed as
`gcp-expanded-environment.json` and `gcp-expanded-input-checksums.sha256`.
The JSON and CSV files retain seeds, endpoints and aggregate statistics.
The public human-cohort summaries omit individual edit locations.

These are the immutable reference artifacts. From the repository root,
`python3 experiments/reproduce.py verify` checks their substantive invariants
against `experiments/expected_results.json` and their bytes against
`REPRODUCIBILITY.sha256`. Fresh runs are written to
`experiments/reproduced-results/` so verification never mutates this directory.
Runtime and renderer bytes are not scientific invariants; exact state counts,
endpoint agreement, decisions, test counts, and deletion radii are.

## Extended experiments

`venue-suite/` contains the additional full-replacement experiments from 2026-11-18.
The file `venue-suite/SHA256SUMS` records the hashes of the files in that directory.

The exact anchor suite produced 200 rational bounded-mean certificates, 200
rational bounded-variance certificates, and the exact six-candidate
one-record PCC certificate.  A separate Sage certificate enumerates all 36
two-record multiplicity patterns, 124 strata, and 89 feasible stationary
candidates, returning exact algebraic endpoints with no unresolved branch.
The expanded continuous study contains 135 datasets and 1,350
relaxed-versus-exhaustive endpoints.  Its numerical relaxation was tight for
96.52% of endpoints; the 95th-percentile absolute gap was
`8.07e-14`.  Exactly one near-integral endpoint approached an undefined
zero-variance boundary and is labeled separately rather than treated as an
integral discrete solution.  The largest nondegenerate gap was `0.382`, on a
duplicated-record instance; geometry-stratified results are stored in the
same JSON.  Across the experiment the largest fractional
block had four coordinates.  The 24 end-to-end PCC datasets contributed 60
replacement-radius cases; releasing and repolishing every selected support
changed no endpoint by more than `1.56e-15`.

The 2026-11-20 extension adds six complementary packages. Thirty exact
rational two-dimensional total-scatter cases all satisfied the projected
convex certificate, with exact lower endpoints and 1,543,558 enumerated
active-set systems.  A separate Sage calculation certified both slopes of a
declared one-replacement, two-predictor OLS instance after ordering 96 corners,
57 real edge-stationary roots, and nine real interior roots, with no unresolved
positive-dimensional branch.  Arb directed rounding isolated 26 normal,
Student-t, chi-square, and F cutoffs.  Exact interaction message passing agreed
with exhaustive enumeration in 12 small cases and ran through `n=512` at
treewidth four.  Finally, 141,768 exact OLS deletion subsets benchmarked
first-order influence, adaptive greedy deletion, and random search on aligned
coefficient targets.

The sorted-score DTI package adds 30 exact finite-alphabet PCC cases, 297
radiuswise certificate-sensitivity checks, and 99 combined-score sensitivity
checks. Every outer endpoint contained the exhaustive
decision-change radius, every normalized score was below exact DTI, and the
largest observed sensitivity-to-bound ratio was `0.03223`. Full-replacement
certificates were also computed for five public datasets; the exact-rational
prototype scaled through 100,000 records in approximately 12 seconds on the recorded local
environment. The package reports interval-valued DTI, degeneracy radii,
and classical PTR release probabilities rather than converting a
numerical endpoint search into an exact claim.

The adversarial fast-DTI extension replaces that small smoke test with a
complete-state audit.  Across three PCC thresholds it checks all 5,041
releasable histograms at `n=20`, including 3,063 positive-DTI states through
DTI six, 474,080 radiuswise sensitivity inequalities, and 948,160
adjacency-coherent moment-box inclusions.  The combined score is nonzero on
62.8% of the positive-DTI PCC states.  Six non-PCC designs contribute 1,364
variance and studentized-mean states; after explicitly capping the
studentized certificate at the zero-variance stratum, all dominance and
adjacency checks pass and the score is nonzero on 97.5% of positive-DTI
states.  A 6,000-dataset selective-release study spans 288
mechanism--budget cells, while repeated exact-rational timings reach 100,000
records.  The full state summaries, Monte Carlo errors, domain and precision
sweeps, and replayable upper witnesses are stored in
`venue-suite/fast-dti-stress/fast_dti_stress.json`.

`venue-suite/bayesian-dti/bayesian_dti.json` contains the complete-state
prior-aware DTI study: exact transcript likelihoods, posterior updates,
exact-versus-fast completion regret, and quotient-graph private-channel LP
solutions under ordinary worst-case DP.

The powered privacy study contains 24,000 full-replacement variance profiles,
with analytic addition envelopes and exhaustive removal through radius five.
It spans three sample sizes, four effect levels, three significance levels,
six epsilon values, three delta values, and five mechanisms.  The largest
reported Monte Carlo standard error is `0.0112`; right-censored radii are
retained explicitly and selective utility is reported conservatively.  The
committed error--abstention frontier shows the selective and nonselective
output contracts without collapsing them into one utility score.

Finally, the four-cell count-state study computes genuine replacement balls
for the public-data Criteo and HMDA examples.  The canonical Criteo
significance-change radius is one under replacement rather than five under
deletion; the canonical HMDA radius is 20 rather than 24.  All 40 replication
profiles reached a replacement crossing within radius 60.  This is the
real-data end-to-end replacement comparison that the deletion-only atlas did
not provide.

## Certified PCC endpoint

`certified-pcc/certified_pcc_endpoint.json` is a dependency-free exact
certificate for the rational one-record addition instance in the paper. It
records all six corner/edge candidates, exact centered moments, signed
algebraic correlations, rational isolating intervals, and endpoint witnesses.
The minimum is `-sqrt(3/136)` at `(1,-1)`; the maximum is `sqrt(19/28)` at both
`(-1,-9/11)` and `(-1/11,1)`.

`certified-pcc/certified_pcc_batch_endpoint.json` records the exact
two-record certificate.  Its minimum is `-sqrt(529/4148)`, attained by two
copies of `(1,-1)`.  Its maximum is `(4+sqrt(21))/10`, attained at the distinct
left- and top-edge stationary points recorded in the artifact.

The original run retained Debian 12 and Python 3.11.2 metadata but not the
patch versions of NumPy, SciPy, pandas, and Matplotlib. The expanded rerun closes
that legacy gap: `experiments/requirements-lock.txt` pins the Debian-compatible
scientific stack, and `gcp-expanded-environment.json` records the installed
versions. The original artifacts and metadata remain available for audit.

## Lattice reachability

Five fresh Python processes reproduced all 24 seeded exhaustive-validation
cases per run. Five-moment reachability and direct subset enumeration agreed on
every state count and correlation endpoint, with maximum absolute endpoint
error zero. The median of the per-run median speedups was 6.57x.

The scaling experiment shows both regimes predicted by the algorithm:

- over a repeated nine-point alphabet, the number of reachable four-removal
  states saturated at 471 by `n=64` and remained 471 through `n=1024`;
- on nearly collision-free inputs, every four-subset produced a distinct
  moment sum, reaching all 58,905 states at `n=36`;
- as the coordinate bound rose from 1 to 64 at `n=32`, the fraction of
  distinct four-subset sums rose from 0.0112 to 1;
- across the repeated-alphabet and near-collision-free series,
  `corr(log(states), log(time/n)) = 0.967`.

Paper-ready figure: `removal_scaling.pdf`. Detailed values and interpretation:
`gcp-e2-standard-4.md`. The five raw runs are in `removal-raw/`.

## Real-world deletion profiles

For each dataset, a fixed seeded sample of 64 complete records was used. Every
subset of sizes zero through five was enumerated, so the discrete search is
exhaustive in that window. The endpoint values and threshold labels use
floating-point distributional evaluations. The full dataset
correlation is included for context, but it is not substituted for the sampled
calculation.

| Dataset and variables | Full n | Full r | Sample r | Deletion reversal radius at 0.05 |
|---|---:|---:|---:|---:|
| Palmer penguins: flipper length / body mass | 342 | 0.871 | 0.862 | >5 |
| Auto MPG: horsepower / fuel economy | 392 | -0.778 | -0.756 | >5 |
| Red wine: alcohol / quality | 1,599 | 0.476 | 0.419 | 4 |
| Concrete slump: water / slump | 103 | 0.467 | 0.409 | 5 |
| NHANES adults: BMI / mean systolic BP | 4,935 | 0.133 | 0.178 | 2 |

The additional replication experiment drew 20 seeded samples of 32 records
per dataset and enumerated every subset through four deletions. Penguins and
Auto MPG remained stable beyond four deletions in all 20 samples. The weaker
relationships exhibited heterogeneous radii, which is useful evidence that a
single global sensitivity number obscures substantial instance variation.

Paper-ready figures: `real-data/real_data_envelopes.pdf` and
`real-data/real_data_dti.pdf`. Numerical values and exhaustive-search results
are in
`real-data/real_data_results.json` and `real-data/real_data_envelopes.csv`.

Data sources:

- Palmer Penguins: Horst, Hill, and Gorman (2020),
  [doi:10.5281/zenodo.3960218](https://doi.org/10.5281/zenodo.3960218).
- Auto MPG: Quinlan (1993), UCI Machine Learning Repository,
  [doi:10.24432/C5859H](https://doi.org/10.24432/C5859H).
- Wine Quality: Cortez et al. (2009), UCI Machine Learning Repository,
  [doi:10.24432/C56S3T](https://doi.org/10.24432/C56S3T).
- Concrete Slump Test: Yeh (2007), UCI Machine Learning Repository,
  [doi:10.24432/C5FG7D](https://doi.org/10.24432/C5FG7D).
- NHANES 2017-2018: CDC/National Center for Health Statistics,
  [public data and documentation](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017).

## GWAS case study

The PLINK tutorial bundle contains 83,534 markers on 89 real Asian HapMap
samples and a simulated quantitative phenotype depending on noise,
Chinese/Japanese population, and `rs2222162`. Of 68,727 markers with defined
correlation tests, the Bonferroni cutoff was `7.275e-7`.

- `rs2222162` was the sole Bonferroni hit (`r=0.571`, `p=5.27e-9`) and had
  deletion reversal radius 4: no subset of at most three records reversed
  the hit,
  while a four-record subset did.
- `rs219746`, the marker nearest the cutoff (`r=-0.490`, `p=1.10e-6`), was
  nonsignificant but had deletion reversal radius 1. It is the intended
  borderline
  example: a selectively private significance oracle should treat it as an
  abstention candidate rather than as a robust negative.
- Across the full scan, no Bonferroni hit was unstable to one deletion and
  exactly one nonsignificant marker was unstable to one deletion.

Paper-ready figures are `gwas/gwas_manhattan.pdf`,
`gwas/gwas_deletion_profiles.pdf`, and `gwas/gwas_ptr_bound.pdf`. Exhaustively
enumerated selected profiles and the top-hit table are in
`gwas/gwas_results.json` and
`gwas/gwas_top_hits.csv`.

Source reconciliation is machine-readable in
`gwas/plink_reconciliation.json` (claim `GWAS-RECON-01`). On the frozen tutorial
archive (SHA-256
`ece80a18bb9418318dc41e6e2afbf80fc386bbb51809c75f35f1238385b84c70`),
PLINK v1.9.0 (27 Sep 2026) raw `qassoc`, an independent Pearson/OLS
calculation, and the committed scan agree for `rs2222162` and `rs219746`.
The conflicting values in the legacy `quant1.qassoc.adjust` example are
separated from these raw results because the official PLINK 1.07 changelog
documents a quantitative-trait `--assoc --adjust` bug. Regenerate the artifact
with `experiments/reconcile_plink_gwas.py --plink /path/to/plink`; allele
orientation may reverse regression signs, so the comparison uses absolute
t-statistics and two-sided p-values.

The phenotype is a teaching simulation and the sample is intentionally small;
these results demonstrate the statistical decision geometry and are not a
biomedical association claim. The source is the PLINK tutorial described by
Purcell et al. (2007), with the original bundle retrieved from an archived copy
because the historical host no longer serves the file.

Stable manuscript claim IDs, result files, and JSON pointers for this and the
other empirical studies are listed in `experiments/claim_evidence.json` and
checked by `experiments/verify_results.py`.

## Additive-statistic atlas and controlled stress tests

`additive-stress/additive_stress_results.json` contains every aggregate,
fixed seed, adversarial witness, replication row, controlled simulation, and
privacy-grid value used by the appendix figures.

Real cross-domain anchors:

| Domain and decision | Canonical n | Nonprivate result | Deletion reversal radius |
|---|---:|---|---:|
| Criteo randomized advertising, visit-rate difference | 4,096 | gap 0.01955, p=0.03883 | 5 |
| 2023 Champaign County HMDA, unadjusted Black/White approval-rate difference | 2,371 | gap -0.1110, p=1.293e-6 | 24 |
| Kenneth French Health-industry daily returns, one-sample t test | 64 | t=1.264, p=0.2108 | 2 |

The Criteo file contains 13,979,592 records; its full-data visit-rate gap was
0.01034. The canonical result uses a reproducible uniform priority sample and
then a seeded 4,096-record subsample. The HMDA result is a descriptive
stability audit, not a causal discrimination estimate. The finance result uses
a seeded common sample of trading days from 2015--2024.

At the first flipping radius, the exact fraction of deletion subsets that
reverse the decision was `1.736e-7` (Criteo), `1.227e-38` (HMDA), and
`9.921e-4` (finance). Uniform random deletion would therefore need about 17.3
million, 2.44e38, and 3,019 independent trials, respectively, for a 95% chance
of finding one flipping subset. First-order extrapolation from the one-delete
endpoints had maximum displayed-profile errors 1.253, 1.416, and 0.729 in the
corresponding z/t statistic.

The deletion-radius schedule grid compares:

- Laplace perturbation of a p-value using its unit global range;
- randomized response on the decision bit;
- the binary inverse-sensitivity formula scored by the deletion radius;
- a Laplace-style radial schedule; and
- the pointwise radial recurrence.

Because these inputs are deletion reversal radii rather than decision-change radii on the symmetric
replacement or add/remove graph, the schedule curves are diagnostics rather
than DP guarantees. The full-replacement variance study below is the
end-to-end composition experiment, with numerical chi-square comparisons.

Controlled two-by-two tables vary sample size, effect size, null/alternative,
deletion reversal radius, epsilon, and approximate-DP slack. A separate 2,400-table experiment uses 200 binomial
draws per `(n, effect)` cell for calibration and power. On the SNAP Facebook
graph (4,039 vertices, 88,234 edges), naive addition of one-edge triangle
losses overcounts exact dense ego-star batch loss by a factor of two, providing
a concrete boundary example for fixed record additivity.

Paper-ready figures:

- `additive-stress/cross_domain_profiles.pdf`
- `additive-stress/controlled_stress.pdf`
- `additive-stress/method_comparison.pdf`
- `additive-stress/graph_obstruction.pdf`

Sources: [Criteo Uplift](https://ailab.criteo.com/criteo-uplift-prediction-dataset/),
[FFIEC HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/),
[Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
and [SNAP Facebook social circles](https://snap.stanford.edu/data/ego-Facebook.html).

## Six-family master-theorem atlas

`family-atlas/family_atlas_results.json` extends the empirical study from PCC
and selected categorical examples to six additive-summary decision families.
For every profile, all deletion subsets through radius four are enumerated:

| Family | Additive summary | Decision represented |
|---|---|---|
| One-sample t | count, sum, sum of squares | mean differs from zero |
| Variance | count, sum, sum of squares | variance exceeds a reference |
| Two proportions | four cell counts | treatment/control rate difference |
| Three-group ANOVA | group counts, sums, squares | equality of group means |
| PCC / simple slope | five bivariate moments | nonzero association |
| Two-sample Hotelling T-squared | groupwise first and second moments | multivariate mean equality |

The deterministic phase atlas has 120 cells spanning four sample sizes and five
effect levels per family. The repeated-sampling study adds 720 exhaustively
enumerated profiles
(40 replications at three effect levels per family), exposing both the expected
growth of stability away from the decision boundary and substantial
instance-to-instance variation at fixed nominal effect.

Three public-data examples exercise genuinely different statistics. Each is
the sample closest to the 0.05 threshold among 100 declared fixed-seed draws,
so the boundary stress is designed rather than post hoc hidden:

| Dataset and test | Sample p-value | Deletion reversal radius |
|---|---:|---:|
| Palmer penguins: body-mass ANOVA by species | `1.414e-8` | `>4` |
| Concrete slump: joint cement/water regression F test | `0.04713` | `1` |
| NHANES: Hotelling BMI/systolic BP by sex | `0.04731` | `1` |

The family-wide privacy grid contains 240 mechanism/budget cells. Conditional
on the supplied deletion-radius labels, the pointwise radial recurrence weakly
dominates the Laplace-style schedule in every cell. This is a diagnostic
comparison conditional on those labels. Randomized response and
inverse sensitivity are retained as nonselective comparators rather than being
mislabelled as members of the same contract.

The compactness diagnostic verifies exact formulas for scalar mean and variance
addition while constructive PCC batches move correlations toward both `-1` and
`+1` as their allowed magnitude grows. It demonstrates empirically the theorem's
warning that an unbounded record domain can make the addition problem degenerate.

Paper-ready figures:

- `family-atlas/family_stability.pdf`
- `family-atlas/family_sampling.pdf`
- `family-atlas/real_family_profiles.pdf`
- `family-atlas/family_privacy.pdf`
- `family-atlas/compactness_stress.pdf`

## Cross-application oracle reuse

`oracle-applications/oracle_applications_results.json` tests the paper's
stability-oracle interface directly. One exhaustively enumerated deletion profile is reused for
every declared unsafe set in each application:

| Application | State reused | Unsafe-set queries | Selected exhaustive-search deletion radius |
|---|---|---:|---:|
| Criteo visit lift | four treatment/outcome counts | 5 | risk-ratio threshold: 11 |
| HMDA approval audit | four group/decision counts | 5 | significance: 24 |
| Portfolio allocation | three-asset first and second moments | 4 | largest weight changes: 4 |
| Sensor trend alarm | time/measurement quadratic moments | 4 | alarm changes: 2 |
| Plurality and runoff | three candidate counts | 4 | winner changes: 5 |

Across the 22 queries, 19 boundaries are reached in the declared windows and
three are reported as right-censored. Every finite radius has an explicit
counterexample witness. Reusing the state profile avoids a factor of four or
five in adversarial state searches relative to independently solving each
query. This is an exact operation-count comparison, not a claim that predicate
evaluation is free.

The selected counterexamples can be extremely sparse among subsets at the
first-hit radius. For the Criteo risk-ratio and HMDA significance queries, the
fractions are `4.42e-14` and `1.23e-38`; uniform random deletion would require
about `6.78e13` and `2.44e38` trials for 95% detection. Even the controlled
portfolio, sensor, and voting cases require 1,450, 275, and 411 random trials
for their selected witnesses. The same finite-decision deletion radii are then
fed to the pointwise radial recurrence and a Laplace-style schedule. The panel
covers an effect threshold, a significance bit, an optimizer label, an alarm,
and an election winner. It is a schedule-reuse diagnostic, not a replacement-
or add/remove-DP claim.

Paper-ready figures:
`oracle-applications/oracle_applications.pdf` is the four-panel overview;
`oracle-applications/oracle_applications_top.pdf` and
`oracle-applications/oracle_applications_bottom.pdf` are the
larger-print main-text versions.

## KKT tightness and addition localization

For compatibility with the frozen result schema, JSON fields named `dti` and
`dti_agreement_fraction` retain their historical spelling. In deletion-only
artifacts they denote the deletion reversal radius $\rho^{\rm del}$; in
full-replacement artifacts they denote the replacement decision-change radius
$\rho^{\rm rep}$ (or agreement for that radius). They do not silently denote
textbook distance to instability.

The fixed-seed tightness diagnostic contains 72 simulated PCC datasets with
`n` in `{8,12,16}`, target correlations in `{0.35,0.50,0.65}`, full or
one-decimal precision, and deletion radii one through four. Exhaustive subset
enumeration supplies the discrete reference. Multistart numerical optimization
over the hypersimplex matched 567 of 576 endpoints (98.44%) to tolerance
`2e-7`; all nine loose endpoints were fractional. The median gap among loose
endpoints was `0.001184` and the maximum was `0.010962`. At the illustrative
threshold `|r| >= 0.5`, exhaustive-search and relaxed decision-radius labels agreed on all 72 datasets and no
random-grid radius produced a false crossing. The targeted three-point example
still produces the expected conservative failure: at threshold `0.99` the
relaxation crosses while no integral deletion does.

For bounded addition, eight base datasets and batch sizes 10 and 12 yield 16
endpoint comparisons. The legacy localized search enumerates the conservative
superset of every integer multiplicity partition with at most eight support
points. A generic independent high-dimensional global heuristic matched 6 of
16 localized endpoints on the
canonical Debian run; in the other ten it was less extreme, illustrating the
difficulty of searching the unrestricted parameterization. This heuristic hit
rate is intentionally not a cross-platform invariant because SciPy trajectories
depend on the numerical build. Expanding the selected localized batch into all
10 or 12 independent atoms, perturbing them, and repolishing produced no
improvement larger than `2.22e-16`. The numerical parameterizations retained
as many as five nearly redundant atoms. This does not conflict with the sharp
two-support theorem, which guarantees that an exact endpoint has a compressed
representative; it does not require a floating optimizer to discover that
representation. These are numerical consistency checks, not global-optimality
certificates.

Artifacts: `tightness/tightness_results.json`,
`tightness/tightness_validation.pdf`, and
`tightness/tightness_validation.png`.

## End-to-end bounded replacement

`full-replacement/full_replacement_results.json` composes removal and addition
rather than validating them separately. For four controlled PCC datasets of
size seven, every removal subset at radii one and two was enumerated and every
retained sample was passed to the localized addition solver. Expanding the 16
selected endpoints into independently movable atoms and repolishing produced a
maximum discrepancy of `5.551e-16`. The full-replacement decision-change and deletion reversal radii
through radius two differed on one of the four datasets. These PCC addition
endpoints remain numerical diagnostics; the removal enumeration is exhaustive.

The non-PCC example is an analytic two-sided variance test on `[-1,1]`. The
selected fixed-seed size-16 sample had base p-value `0.07651`; deletion first
changed the floating-point decision at radius two, while replacement did so at
radius one, where the analytically attainable p-value interval was
`[0.005458, 0.52265]`.

The privacy component computes replacement-radius labels for 80 null and 80
alternative variance samples of size 14 using exhaustive removal, analytic
addition endpoints, and floating-point chi-square comparisons. At
`(epsilon,delta)=(4,0.001)`, the pointwise radial schedule had power `0.1156`
and alternative abstention `0.8829`, versus `0.1094` and `0.8890` for the
Laplace-style schedule. Randomized response had
power `0.8133`, but false-positive probability `0.0421` and mean oracle
disagreement `0.0180`; its extra utility therefore comes from permitting wrong
decisions rather than satisfying the selective contract.

Artifacts: `full-replacement/full_replacement_results.json`,
`full-replacement/full_replacement_validation.pdf`, and
`full-replacement/full_replacement_validation.png`.

## Scope

The broad real-data and GWAS profiles use deletion adjacency and isolate the
exhaustive subset-removal layer. The targeted full-replacement experiment
composes
that layer with bounded addition, but its PCC continuous endpoints are still
numerical rather than global-optimality certificates. The scalar-variance
addition envelopes are analytic, while the reported chi-square comparisons
and radius labels are numerical.
The lattice experiments do not validate the parallel-complexity theorem. All
timings are from a serial CPython prototype.
