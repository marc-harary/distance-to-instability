# Data provenance and terms

The short paper's [cohort-scale source table](results/cohort-scale/README.md)
documents the UCI diabetes hospital extract, NHANES, the GAPIT maize diversity
panel and the six published UK Biobank counts, including cohort selection and
test thresholds.

The repository commits scripts, seeds, aggregate results,
and figures. It does **not** redistribute raw third-party data. Downloads go
to the ignored `experiments/data-cache/` directory. A full run writes
`input-checksums.sha256` beside its results so the exact bytes used in that run
can be audited even when an upstream file later changes.

The OLS example uses ten scaled concrete observations selected by predictor order.
Only the selection rule, derived results and upstream attribution are included.

The table below records the URLs used by the code and the relevant upstream
terms as checked through 2026-11-18. It is provenance documentation, not legal
advice; users remain responsible for following the linked current terms.

| Input | Code path and exact scope | Upstream terms / citation |
|---|---|---|
| Palmer Penguins | `penguins.csv`; complete flipper-length/body-mass pairs for PCC, and complete species/body-mass rows for three-group ANOVA | [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) credits Gorman, Williams, and Fraser; the package and data are released under [CC0 1.0](https://allisonhorst.github.io/palmerpenguins/LICENSE.html). Cite Horst, Hill, and Gorman (2020), DOI 10.5281/zenodo.3960218. |
| Auto MPG | UCI archive 9; horsepower and MPG | [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg), DOI 10.24432/C5859H, states CC BY 4.0. |
| Wine Quality | UCI archive 186; red-wine alcohol and quality | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), DOI 10.24432/C56S3T, states CC BY 4.0. |
| Concrete Slump Test | UCI archive 182; water/slump PCC, and cement plus water as predictors of measured slump | [UCI Concrete Slump Test](https://archive.ics.uci.edu/dataset/182/concrete+slump+test), DOI 10.24432/C5FG7D, states CC BY 4.0. |
| NHANES 2017--2018 | Public-use BMX_J, BPX_J, and DEMO_J XPT files; adults at least 20 years old; BMI and mean measured systolic pressure for PCC, with public sex category for the Hotelling test | [NHANES public data](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2017) and the [NCHS data-user agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html). The downloaded files are public-use, but NCHS restricts their use to statistical analysis and reporting. No restricted variables are used. |
| PLINK HapMap tutorial | Archived `hapmap1.zip`; 89 real Asian HapMap genotypes and PLINK's simulated quantitative teaching phenotype | [Archived tutorial bundle](https://web.archive.org/web/20220408071012id_/https://zzz.bwh.harvard.edu/plink/hapmap1.zip), frozen at SHA-256 `ece80a18bb9418318dc41e6e2afbf80fc386bbb51809c75f35f1238385b84c70`; [archived official PLINK 1.07 documentation](https://web.archive.org/web/20250805140709id_/https://zzz.bwh.harvard.edu/plink/dist/plink-doc-1.07.pdf), accessed 2026-11-19. Cite Purcell et al. (2007) for the software and the tutorial directly for the bundle. The phenotype is explicitly labeled simulated; the experiment makes no biomedical claim. `reconcile_plink_gwas.py` records the PLINK 1.9/Pearson/OLS reconciliation and the [official 1.07 changelog](https://zzz.nyspi.org/plink/changelog.shtml) explanation for the conflicting legacy adjusted-file example. |
| Criteo Uplift v2.1 | `criteo-research-uplift-v2.1.csv.gz`; treatment and visit fields; full counts plus a deterministic priority sample | [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/), checked 2026-11-18. The artifact repository—not the upstream page—pins and enforces SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`. Follow Criteo's linked v2.1 dataset terms. |
| HMDA 2023 | FFIEC Data Browser API; Champaign County FIPS 17019; actions 1, 2, 3; White and Black/African-American derived-race categories | [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/data/) public loan-application records. The analysis is a descriptive stability audit, not a causal discrimination estimate. The exact query is constructed in `additive_stress.py` and stored in the result JSON. |
| Kenneth French daily industries | `10_Industry_Portfolios_Daily_CSV.zip`; dates 2015-01-01 through 2024-12-31; ten industry returns | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), accessed 2026-11-18. The artifact pins SHA-256 `4c79bad80b6f4eee9d08e649ce223d1c51aadd65043b65baca50b54981d38d25`; this matters because the live library and its formats can change. Follow the library's current usage and citation guidance. |
| SNAP Facebook combined | `facebook_combined.txt.gz`; public ego-network edge list | [SNAP Facebook social circles](https://snap.stanford.edu/data/ego-Facebook.html). Cite McAuley and Leskovec (2012) and follow SNAP's current terms. |

## Deterministic transformations

The primary atlas uses seed `20261114`; the continuous diagnostic and
six-family atlas use seeds `20261115` and `20261116`, respectively. Fixed
offsets are documented in the scripts. The result JSON files retain aggregate results and experimental parameters.
To reproduce the row selection, apply the seeded code to the upstream inputs.
Participant IDs and individual edit locations in human data are omitted.
The Criteo streaming
sample uses independent uniform priorities and then a seeded 4,096-row
subsample. Real-PCC samples use NumPy's `default_rng`; finance uses one common
seeded set of trading days across industries. The GWAS scan uses all records
with nonmissing dosage for each marker and no stochastic sampling.

## Change detection

The Criteo and frozen PLINK tutorial downloads have artifact-pinned checksums
embedded in code. Other providers may update an archive at the same URL. Full runs
therefore hash every cached file after download. Preserve the generated
`input-checksums.sha256` with any published rerun, and compare it before
attributing a numerical difference to software or hardware.
