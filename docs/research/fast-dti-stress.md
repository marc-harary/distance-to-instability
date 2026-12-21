# Complete-state validation of the fast DTI certificate

`experiments/fast_dti_stress.py` is the adversarial validation layer for the
sorted-score certificate in `experiments/fast_dti_certificate.py`.  It is meant
to answer four questions that the original 30-case smoke test could not:

1. Does the certificate remain below exact DTI across complete state spaces
   with nontrivial radii?
2. Is the normalized score globally sensitivity one, including at label and
   singular-stratum boundaries?
3. Does the construction transfer to additive-summary decisions other than
   PCC?
4. How much selective-release utility is lost relative to exact DTI?

## Exact state spaces

For PCC, the public alphabet is
`{(-1,-1), (-1,1), (1,-1), (1,1)}`.  A size-`n` dataset is represented by a
four-count histogram, and replacement distance is half the histogram L1
distance.  Multi-source breadth-first search therefore gives exact DTI for
every histogram at once.  The full run uses `n=20` and thresholds `1/3`,
`1/2`, and `2/3`.

The scalar transfer audit uses the alphabet `{-1,0,1}` for bounded variance
and studentized-mean decisions.  Constant samples are explicit undefined
states.  The audit exposed an important edge case: the studentized polynomial
margin stays positive at zero variance.  The implemented certificate is thus
capped by the exact edit distance to a constant sample before its dominance or
sensitivity is tested.

Every safety comparison is made with `fractions.Fraction`.  Floating point is
used only for data generation, timing, plotting, and mechanism probabilities.
The JSON artifact stores complete summary counts and deterministic stratified
cases, including replayable upper-witness edits.

## Selective utility and stress tests

The utility study samples four-symbol bivariate histograms at three sample
sizes and four population correlations.  Exact graph DTI and the fast score
feed the same replacement-adjacency mechanisms: fast-certificate PTR,
exact-DTI PTR, the optimal radial selective recurrence, and a zero-score PTR
control.  All six `(epsilon, delta)` budgets and Monte Carlo standard errors
are retained.

Repeated timing uses fresh calls at `n=100`, `1,000`, `10,000`, and `100,000`.
Separate sweeps vary fixed-point scale and the declared public-domain width.
The former is a numerical-encoding check; the latter deliberately changes the
adversarial model and should change the certificate.

## Reproduction

```sh
.venv/bin/python experiments/fast_dti_stress.py
.venv/bin/python -m unittest \
  experiments/research/fast-dti-stress/test_fast_dti_stress.py
```

Reference outputs are in
`experiments/results/venue-suite/fast-dti-stress/`.  Stable claim and figure
mappings are `FAST-DTI-STRESS-01`, `fig:fastdtiadversarial`, and
`fig:fastdtiselectiveutility`.
