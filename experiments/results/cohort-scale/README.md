# Private decisions at cohort scale

The outcome is agreement with the significance decision on the observed cohort. Each privacy budget covers one public, fixed query under replacement of one person's entire record. For the maize panel, the unit is one line. The many-marker results average hypothetical single-marker releases. Releasing a scan on the same participants calls for a joint mechanism or composition.

## Observed data

| Dataset | Analysis | Data source |
|---|---|---|
| UK Biobank, 479,035 people | Two-sided Pearson test of allele dosage at rs7903146 against type 2 diabetes, cutoff \(5\times10^{-8}\). The published table gives CC, CT, TT counts of 230,399, 184,076, 36,801 among people with no diabetes and 11,942, 12,644, 3,173 among type 2 cases. We omit the 1,024 type 1 cases. All calculations use these observed counts. | [Lehrer and Rheinstein, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9121894/) |
| UCI diabetes care, 71,518 distinct patients | From 101,766 encounters, retain the smallest encounter ID per patient. Test length of stay (1–14 days) against recorded readmission within 30 days, and lab procedures (0–150) against medications (0–100), each at 0.05. | [UCI hospital records](https://doi.org/10.24432/C5230J) |
| NHANES 2017–18, 4,935 adults | Age at least 20 with complete BMI and at least one systolic reading. Test BMI (10–80) against the mean of up to four readings (50–250 mmHg) at 0.05. The target is the unweighted sample call. | [NCHS examination and demographics files](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017) |
| Maize diversity panel, 276 lines | Test the supplied numeric marker dosage against measured days to pollination (30–120). Bonferroni denominator 3,093 includes monomorphic sites. The 2,953 polymorphic markers give defined unadjusted tests, with 128 hits. Relatedness and population structure are outside this descriptive benchmark. | [Pinned GAPIT genotype and trait files](https://github.com/jiabowang/GAPIT/tree/ddf839ada45b668d821a8e324d477f7fc54a6e71/Documents) |

Parenthesized ranges are public clipping intervals. Each continuous variable is mapped to \([-1,1]\). Binary values map to \(-1,+1\) and genotype dosages to \(-1,0,1\). The square-domain box encloses all allowed participant replacements, including replacements by any admissible discrete genotype or diagnosis. Each test uses a two-sided, unadjusted empirical cutoff. In particular, the UK Biobank comparison covers one known hit and cannot estimate the false-positive rate across human markers.

The [six-cell certificate](../../uk_biobank_snp_radius.py) specializes the UK Biobank calculation to the six allowed genotype and diagnosis categories. It bounds the correlation derivative throughout the replacement neighborhood. Rational bounds on the two-sided Student tail establish the first reversal at 1,272 and DTI at 1,271. Run `python experiments/uk_biobank_snp_radius.py` to reproduce the [two endpoints](uk_biobank_radius.json) without downloading data.

## Simulation and privacy budgets

We used two tests, four sample sizes (100, 1,000, 10,000, 100,000), three signal settings, and 500 independently generated datasets per cell. The variance experiment draws normal observations clipped at \(\pm1\) and tests against variance 0.12 with a two-sided chi-square reference at 0.05. The three generating variances after clipping are 0.12, \(0.12(1.2)^2\), and the upper critical value for sample variance at that sample size. Clipping changes null calibration. The utility target is the call actually made on each clipped sample.

For the single-marker simulation, dosage \(G\) is binomial with two trials and allele frequency 0.30. Before clipping, the trait is \(r(G-0.6)/\sqrt{0.42}+\sqrt{1-r^2}Z\) for independent standard normal \(Z\). We set \(r\) to zero, 0.05, or the sample-size-specific critical correlation at \(5\times10^{-8}\). We clip the trait to \([-4,4]\). The local alternative makes many original calls fall on either side of the cutoff even at large \(n\).

Epsilon takes 0.5, 1, 2, 4, and 8. The three delta values are \(10^{-8},10^{-6},10^{-4}\). A pure-epsilon baseline also satisfies each listed approximate budget.

- **Box-based PTR.** For each moment, partial sorting gives the sums of the \(h\) largest and smallest entries for all \(h\leq128\). Removing those entries and adding public coordinate extrema bounds every whole-record replacement. Interval arithmetic bounds variance and squared covariance. For correlation the box must certify positive variances. The score is the last certified radius before the first failure, capped at 128. A score of 128 certifies stability through that radius. Lower scores can underestimate the exact distance. Given score \(s\), the release probability is \(\Pr[\mathrm{Laplace}(0,1)>\log(1/(2\delta))-\epsilon s]\); otherwise PTR abstains.
- **Direct release.** Binary randomized response flips the empirical call with probability \(1/(1+e^\epsilon)\). The noisy-p baseline adds Laplace noise of scale \(1/\epsilon\) before thresholding. For the simulation, noisy moments adds independent Laplace noise to each sum with common scale \(\Delta_1/\epsilon\), using 256 draws per dataset per epsilon and the same draws across budget comparisons. Negative estimated variances are clipped to zero. The direct marker rule calls nonsignificant if a variance is zero.
- **Moment calibration.** For features \((x,x^2)\) or \((x,x^2,y,y^2,xy)\), the replacement \(\ell_1\) diameter is the maximum over sign vectors of the range of the signed quadratic on the public box. In one dimension evaluate endpoints and the stationary point. In two dimensions evaluate corners, stationary points on the four edges and the interior stationary point when feasible. For signed coefficients \(a,b,c\in\{-1,1\}\) on \(x^2,y^2,xy\), respectively, the Hessian determinant \(4ab-c^2\) is nonzero. Enumerating the 4 or 32 sign vectors gives diameters \(9/4\) and \(16/3\), respectively. The continuous box also bounds the discrete dosage domain.
- **UK Biobank histogram and local controls.** One central method adds independent Laplace noise of scale \(2/\epsilon\) to each of six cell counts (replacement \(\ell_1\) sensitivity two), clips to zero, rescales to public \(n\), then recomputes the test. The local method sends independent three-way randomized response on dosage and two-way randomized response on diagnosis, each with \(\epsilon/2\). For each true cell, one multinomial draw produces the exact distribution of reports from all participants in that cell. Both controls use 20,000 private reruns per epsilon and report exact binomial Monte Carlo intervals.

## Read and reproduce the results

[mechanism_results.csv](mechanism_results.csv) gives expected TP, FP, TN, explicit FN, and abstentions split by the original label. Recall and discovery F1 charge abstentions on original hits as missed discoveries. Coverage is the share of tests answered. Its standard error in the simulations measures variation across independent cohorts.

[observed_tests.csv](observed_tests.csv) gives the original p-value, label, and box score for every defined observed test. Very small p-values may round to zero in floating point. [biobank_local_inputs.csv](biobank_local_inputs.csv) and [biobank_noisy_histogram.csv](biobank_noisy_histogram.csv) report the input-perturbation and histogram experiments. [boundary_f1.pdf](boundary_f1.pdf) plots the near-cutoff simulations. [run.json](run.json) records all generating parameters, software versions, worker count and the elapsed simulation phase.

From the repository root, after installing the locked requirements, run

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python experiments/cohort_scale.py \
    --workers 8 --replicates 500 --out experiments/reproduced-results/cohort-scale
~~~

The driver checks public downloads against SHA-256 hashes, then checks the variance boxes against exact continuous replacement endpoints and the correlation rule against small discrete replacement balls. The reference run used an eight-vCPU Compute Engine VM. Aggregate simulation outputs use a fixed seed; timing is machine dependent. The reported probabilities evaluate mathematical mechanisms using floating-point arithmetic.
