# PCC bounded addition: a two-support sharpening

## Result

The previous eight-support theorem can be sharpened to two support points.
The strengthening is not merely numerical: it follows from the normal-cone
sign conditions at the four box edges.  The already certified two-record
example has a unique maximum supported on two distinct edge points, so the
new bound is sharp.

**Proposed theorem.** Let `A` be nondegenerate, let the added batch size be
positive, and let the record domain be a nontrivial rectangle.  Each endpoint
of the PCC addition interval is attained by a batch supported on at most two
points.  If the endpoint has correlation strictly between `-1` and `1`, every
endpoint optimizer has support at most two.  At perfect correlation, a
one-point representative exists.

## Proof

Fix a nonperfect endpoint optimizer and write the centered scatter of the
final dataset as `X,Y,C`.  For an added record, introduce standardized centered
coordinates

```
u = (x-mean_x)/sqrt(X),   v = (y-mean_y)/sqrt(Y),
rho = C/sqrt(XY).
```

The strict-interior mean property puts the standardized record box in the
form `[-a,b] x [-c,d]` with `a,b,c,d>0`.  The signs of the two PCC slice
derivatives are the signs of

```
D_x = v-rho*u,       D_y = u-rho*v.
```

The mean-saddle argument already excludes the only interior stationary point.
It remains to combine the edge stationarity equations with their normal-cone
signs.

Consider a local maximum.  On the left and right boundaries its necessary
conditions are respectively `D_x<=0` and `D_x>=0`; on the bottom and top they
are respectively `D_y<=0` and `D_y>=0`.  Suppose first that `rho>0`.
The off-diagonal corners `LT` and `RB` immediately violate these conditions.
The remaining localized labels divide into

```
{LB, B, L}       and       {RT, T, R}.
```

At the bottom stationary point, `u=-c/rho`, and relative-interior feasibility
requires `c<rho*a`.  At the left stationary point, `v=-a/rho`, and feasibility
requires `a<rho*c`.  These two strict inequalities cannot both hold because
they would imply `ac<rho^2 ac` while `rho^2<1`.  The `LB` corner conditions are
`c>=rho*a` and `a>=rho*c`, so `LB` excludes both incident edge points.
Consequently at most one of `{LB,B,L}` occurs.  The identical argument at the
opposite corner gives at most one of `{RT,T,R}`.  The support therefore has at
most two points.

If `rho<0`, every stationary edge point has the wrong outward-normal sign for
a local maximum.  The diagonal corners `LB` and `RT` are compatible.  Either
off-diagonal corner would require two inequalities whose product again gives
`1<=rho^2`, so neither can occur.  Thus there are again at most two candidate
points.  For `rho=0`, the edge equations have no relative-interior solution
and only `LB` and `RT` satisfy the corner signs.  This completes the maximum
case.  Reflecting the `y` coordinate negates PCC, preserves the rectangular
domain and support cardinality, and converts a minimum into a maximum; hence
the same bound holds for the lower endpoint.  The existing affine-line
argument gives a one-point representative when the correlation is perfect.

Every added record in an endpoint optimizer obeys the same slice derivatives
and the same final standardized geometry, so the candidate-set bound is a
batch-support bound, not merely a one-record assertion.

## Sharpness

The exact Sage artifact
`experiments/results/certified-pcc/certified_pcc_batch_endpoint.json` covers all
36 two-record multiplicity patterns and all 124 boundary/interior strata for
its declared rational dataset.  Its maximum is uniquely attained by the
distinct left- and top-edge points

```
(-1, (3-sqrt(21))/2),   ((sqrt(21)-5)/4, 1),
```

with correlation `(4+sqrt(21))/10`.  No one-support pattern ties it.  Hence a
universal one-support theorem is false and the two-support bound is sharp.
The independent audit
`experiments/research/pcc-support/sharpness_certificate.py` re-enumerates the
same exact candidates, asserts that the maximizer is unique, and compares it
strictly with the best repeated-label (one-support) candidate.

## Algorithmic consequence

The current eight-label multiplicity enumeration uses
`binom(q+7,7)=O(q^7)` patterns.  Under the sharpening, only support-one and
support-two patterns need be considered.  For `q>=1` their number is at most

```
8 + binom(8,2)(q-1) = 28q-20,
```

before removing infeasible or duplicate labels.  Thus the PCC-specific added
batch enumeration becomes linear rather than seventh-degree in the batch
size, with the same fixed-support algebraic solver.

## Mechanical sign audit

`experiments/research/pcc-support/support_compatibility.py` enumerates an exact
rational grid of standardized boundary distances and correlations, constructs
every corner and stationary-edge label satisfying the maximum normal-cone
conditions, and asserts that no case contains more than two labels.  It is a
regression test for the inequalities above, not a replacement for the proof.

## Lean coverage boundary

`formalization/DistanceToInstability/SupportTwo.lean` machine-checks the
normal-cone inequality kernel.  Its principal declarations are
`bottom_left_edges_incompatible`, `top_right_edges_incompatible`,
`lowerLeft_excludes_incident_edges`, `upperRight_excludes_incident_edges`,
`negativeCorr_upperLeft_incompatible`, and
`negativeCorr_lowerRight_incompatible`; `reciprocal_gap_pos` checks the wrong
normal sign of stationary edges under negative correlation.  The module also
contains the reusable strict and weak mutual-scale lemmas from which these
results follow.

This is kernel coverage, not a fully formalized two-support theorem.  The
existing endpoint modules supply the nine-label slice localization, but the
assembly connecting those analytic hypotheses, the two-cluster candidate
partition, coordinate reflection for minima, and the perfect-correlation
representative remains a paper proof.
