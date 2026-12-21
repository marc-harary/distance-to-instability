# Paper artifacts

`short_theory_paper.tex` and `short_theory_paper.pdf` are the primary source
and released rendering. The paper develops the general
additive-summary construction: exact replacement factorization, common-score
localization, the polynomial-feature support bound, exact lattice reachability,
range-independent outer certificates, weak NP-completeness, and the DTI
reduction. Pearson correlation is the worked example in which the generic
support bound improves to two. Section 8 opens with the exact first reversal
of the UK Biobank association at rs7903146. Every set of up to 1,271 replacements
preserves significance and a 1,272-record edit reverses it. The
[six-cell certificate](../experiments/uk_biobank_snp_radius.py) and its
[endpoint bounds](../experiments/results/cohort-scale/uk_biobank_radius.json)
accompany the proof in Appendix B. The main comparison follows private
release near a cutoff, then relates 107 expected releases to an upper bound
of 122.951 on 24,000 small-cohort variance decisions.

The HapMap example uses the PLINK tutorial to
locate two association calls on a [genome-wide Manhattan plot](figures/gwas_manhattan.pdf)
and measure how many deletions, insertions, or replacements reverse each call. The
[scan and plotting code](../experiments/gwas_hapmap.py) and
[deletion results](../experiments/results/gwas/gwas_results.json) accompany the
example. The figure and primary edit and privacy results use the panel threshold
$0.05/68{,}727$. To reproduce the deletion comparison at the conventional
$5\times10^{-8}$ threshold, read the stored layers in increasing deletion
count. At each layer use the retained sample size and the usual two-sided
Pearson test. The smallest absolute correlation gives the largest attainable
$p$-value for the hit; the largest absolute correlation gives the smallest
attainable $p$-value for the nonhit. The first crossings occur at two and
three deletions, respectively.

A [comparison of deletion searches](../experiments/results/gwas/deletion_baselines.json)
records how often uniform sampling finds a reversal and how many deletions
the greedy search needs. The [bounded edit audit](../experiments/results/gwas/bounded_edits.json)
gives the domain, the one-insertion intervals, and the added points and resulting test values.
For a fixed new dosage, let $a$ be its deviation from the observed mean dosage and
$b$ the new trait's deviation from the mean trait. Write $S_{xy},S_{yy}$ for
the unnormalized centered sums and $c=n/(n+1)$. As a function of $b$, the new
correlation is proportional to $(S_{xy}+cab)/\sqrt{S_{yy}+cb^2}$.
Its derivative has the sign of $aS_{yy}-bS_{xy}$. The two endpoints, a zero of
the numerator, and an interior stationary point exhaust the candidates for
extreme absolute correlation. The cutoff is fixed across edits and the test
uses the edited sample size.

The [large-cohort benchmark](../experiments/results/cohort-scale/README.md)
compares single-query private decisions in 12,000 simulated cohorts and on
observed associations from UK Biobank, UCI hospital records, NHANES, and maize.
The UK Biobank comparison includes both a centrally perturbed genotype-by-diagnosis
table and locally perturbed participant inputs.

The exhaustive small-sample check compares DTI-based Laplace PTR, randomized response, and direct
noise on the $p$-value using the [bounded-variance replacement benchmark](../experiments/results/venue-suite/privacy/expanded_privacy_utility.json).
The secondary [comparison of two release rules using the same distance](../experiments/results/radial_laplace.json)
is available separately. The monograph reports the population-risk benchmark.

To repeat the GWAS audits and produce the privacy table from the repository root with the experiment
environment active, run

```sh
out=experiments/reproduced-results/gwas
python experiments/gwas_hapmap.py --output "$out"
python experiments/gwas_deletion_baselines.py --output "$out"
python experiments/gwas_bounded_edits.py --output "$out"
python experiments/gwas_local_inputs.py --output "$out"
mkdir -p experiments/reproduced-results/venue-suite/privacy
cp experiments/results/venue-suite/privacy/expanded_privacy_utility.json experiments/reproduced-results/venue-suite/privacy/
python experiments/gwas_performance_diagnostic.py --results experiments/reproduced-results
python experiments/ptr_baseline_table.py
python experiments/ptr_baseline_table.py --release-bound
python experiments/uk_biobank_snp_radius.py
```

The GWAS commands check the PLINK archive against its recorded hash and use
the two markers and cutoff from the archived scan. The [local input results](../experiments/results/gwas/local_inputs.json)
contain counts for all three outputs and binomial confidence intervals for the
fraction of runs called significant. Each fixed marker receives its own
per-participant budget. At half-budget $h$, a participant reports the observed
dosage with probability $e^h/(e^h+2)$ and each other dosage with probability
$1/(e^h+2)$. For the trait, additive Laplace noise has scale $12/h$ and both
input and output are clipped to $[0,12]$. The ordinary Pearson decision on
these reports is a plug-in baseline. Its agreement with the original label
can be measured on this public dataset. The two selected loci cannot estimate
genome-wide discovery rates.

The [cutoff comparison](../experiments/results/gwas/performance_diagnostic.json)
reuses the same 20,000 local reports at three test thresholds. A second
experiment keeps the 89 observed dosages and generates a new clipped trait
for each cohort from a linear regression fitted to the public tutorial hit,
with independent Gaussian residuals. It measures recovery among cohorts
where the unperturbed test passes each threshold. This is a diagnostic of
the local plug-in rule at the fitted signal size. The artifact also reports
central PTR coverage for the separate four-point simulation with 80 records
and population correlation 0.6.

The [variance confusion counts and scores](../experiments/results/ptr_discovery_outcomes.csv)
give TP, explicit FN, abstentions on original positives, FP, TN, and
abstentions on original negatives for each of six epsilon values, three
delta values and three significance cutoffs. Counts average over
mechanism randomness on the same 24,000 datasets. F1 uses pooled expected
counts and treats an abstention on an original hit as a missed discovery.
The answered-only F1 column excludes all abstentions and is paired with
the expected number of answers. A blank score indicates a zero denominator.
Regenerate the CSV with `python experiments/ptr_baseline_table.py --full-grid --format csv`.
The default JSON also gives error among answers and abstention-loss crossovers.

`distance_to_instability.tex` and `distance_to_instability.pdf` are the
supplementary archival monograph. It retains the expanded edge cases,
applications, privacy and decision-theory consequences, empirical atlas, and
full formalization boundary. The bibliography is kept beside the manuscripts.
Empirical figure assets live in `figures/`; explanatory figures are inline TikZ
so their text and mathematical notation use the same TeX toolchain.

Build from the repository root with:

```sh
make paper
```

or from this directory with:

```sh
latexmk -pdf distance_to_instability.tex
```

Build the short paper from the repository root with:

```sh
make short-paper
```

The Makefile writes both builds to `output/pdf/` and leaves the two reference PDFs beside the sources intact.

The short paper draws its first five figures in TikZ. The two empirical captions link to their plotting scripts. The monograph maps figure labels to code, evidence, outputs and reproduction commands in
[`experiments/figure_registry.json`](../experiments/figure_registry.json).
Lean-covered results carry local certificate links in the monograph, while the
short paper links to its
[`human-readable Lean crosswalk`](../formalization/SHORT_PAPER.md). The
complete machine-readable result-level map for both manuscripts is
[`formalization/theorem_registry.json`](../formalization/theorem_registry.json).
The complete reductions for the short paper's weak NP-completeness theorem are
available as a standalone
[`expanded proof`](../docs/WEAK_NP_COMPLETENESS.md).

Build intermediates are ignored. The source, bibliography, final PDF, figure
assets, registries, and top-level SHA-256 manifest are the release artifacts.
