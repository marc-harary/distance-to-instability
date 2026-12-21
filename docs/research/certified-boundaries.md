# Certified arbitrary-endpoint boundary comparison

## Result

Let $T:[0,\infty)\to[0,1]$ be a continuous nonincreasing tail map and let
$\alpha\in\mathbb Q$.  Suppose an exact statistic endpoint $x$ can be
enclosed by real balls of arbitrarily small radius, and interval evaluation of
$T$ is convergent at $x$.  Repeated ball evaluation has the following
one-sided guarantee:

- if $T(x)<\alpha$, it eventually certifies `tail_below_alpha`;
- if $T(x)>\alpha$, it eventually certifies `tail_above_alpha`;
- otherwise it returns `boundary_equal_or_unresolved` after the declared
  precision budget.

It never returns an incorrect strict comparison.  The conclusion is immediate:
continuity and $T(x)\ne\alpha$ give a nonzero separation margin, while the
endpoint and propagated tail balls converge to $x$ and $T(x)$.  A sufficiently
fine enclosure lies wholly inside that margin.  Equality is intentionally not
claimed decidable for transcendental tails.

For an exact reachable interval $[L,U]\subseteq[0,\infty)$, monotonicity gives
the stronger classifier used by the implementation:

| Certified comparison | Reachable-set conclusion |
|---|---|
| $T(L)<\alpha$ | every attainable statistic is significant |
| $T(U)>\alpha$ | every attainable statistic is nonsignificant |
| $T(L)>\alpha>T(U)$ | the interval crosses the decision boundary |
| otherwise | boundary equality or unresolved at the precision budget |

The statements use strict significance.  A test that declares equality
significant must handle the unresolved equality state according to its stated
decision convention; it cannot obtain equality from rounded midpoints.

## Implemented API

`experiments/research/certified-boundaries/certified_endpoint_comparison.py`
provides:

- `ExactEndpoint.rational` for exact rational endpoints;
- `ExactEndpoint.algebraic_root` for a minimal polynomial plus rational
  isolating interval;
- `compare_tail_at_endpoint` for adaptive directed-rounding comparison; and
- `classify_reachable_interval` for attainable endpoint intervals.

The tail layer reuses the Arb implementations for two-sided normal and
Student-$t$, chi-square upper-tail, and $F$ upper-tail comparisons.  The
current certified $F$ implementation covers numerator degrees of freedom one
and two.  Negative inputs are rejected because these APIs consume nonnegative
absolute-$t$, chi-square, and $F$ statistics.

## Validation

The executed artifact checks both rational endpoints of all 26 committed
critical-value brackets.  It certifies 52 strict comparisons and 26 crossing
intervals.  Four real-algebraic endpoints exercise all four distribution
families.  A synthetic exact-equality case verifies that the pipeline returns
`boundary_equal_or_unresolved` rather than choosing a side.

Run from the repository root with:

```sh
sage -python experiments/research/certified-boundaries/certified_endpoint_comparison.py
```

The remaining integration task is statistic-specific: an endpoint solver must
provide the exact rational or real-algebraic endpoint object (or an equivalent
refinement oracle).  Numerical endpoints without a certified enclosure cannot
be upgraded by this comparison layer.
