# Fixed-batch exact OLS coefficient endpoints

## Result

Let a removal choice leave (m) records whose centered predictor Gram matrix
(G_A) is positive definite.  Add (q) records
((u_j,y_j)in P\times[a,b]), where (P) is an algebraic predictor box in
(\mathbb R^p).  For fixed added predictors (U=(u_1,\ldots,u_q)), every
coordinate of the fitted slope and the fitted intercept is affine in
((y_1,\ldots,y_q)).  Therefore each coordinatewise coefficient endpoint has
a representative with

\[
  (y_1,\ldots,y_q)\in\{a,b\}^q.
\]

On each of these (2^q) response vertices, every coefficient is a rational
function of the (pq) predictor coordinates.  Its denominator is strictly
positive on (P^q).  Hence its exact endpoint is obtained by enumerating all
predictor-box faces, solving the numerator-cleared stationary equations on
each face, and ordering the resulting real-algebraic values.  A
positive-dimensional stationary branch is passed to exact semialgebraic
optimization on that face; it cannot simply be discarded.

For fixed (p) and (q), full (q)-replacement coefficient endpoints are
therefore exact real-algebraic computations over at most

\[
  \binom nq 2^q 3^{pq}
\]

removal/response/face systems, before symmetry reductions and infeasibility
pruning.  These systems are independent and can be solved in parallel.  This
is an XP-style fixed-batch bound, not a claim of uniform polynomiality as
(p) or (q) grows.

## Proof

For fixed predictors, write the full design matrix, including its intercept
column, as (Z(U)).  The fitted coefficient vector is

\[
  \widehat\theta(U,y)
  =\bigl(Z(U)^\top Z(U)\bigr)^{-1}Z(U)^\top y.
\]

The matrix multiplying (y) depends only on (U), proving joint affinity in
the added responses.  An affine function on ([a,b]^q) attains both endpoints
at a vertex.

It remains to justify the regular branch globally.  The scatter merge identity
gives

\[
 G_{A\cup B}
 =G_A+G_B+\frac{mq}{m+q}
   (\bar x_A-\bar x_B)(\bar x_A-\bar x_B)^\top\succeq G_A\succ0.
\]

Thus adding any bounded predictor batch cannot destroy retained full rank, and
(\det G_{A\cup B}) is positive throughout the box.  Cramer's rule expresses
each coefficient as a polynomial numerator divided by that positive
determinant.  A global extremum exists on the compact box.  On the relative
interior of any face it satisfies the quotient-rule equations after clearing
the positive denominator; otherwise the argument recurses to a proper face.
Real-algebraic root isolation orders zero-dimensional candidates.  Exact
semialgebraic optimization supplies sample values for positive-dimensional
critical sets and covers singular stationary ideals.

The same argument applies simultaneously to all removal subsets provided
(q<\nu_X(D)), the first radius at which a singular retained predictor Gram
matrix is reachable.  It is particularly useful below that radius because
positive definiteness is automatic for every removal choice.

## Executed (p=1,q=2) certificate

`experiments/research/ols-batch/certified_simple_ols_q2.py` executes the first
nontrivial batch case for simple OLS with an intercept.  It uses a declared
six-record rational dataset, removes every pair, and adds two arbitrary records
from ([-1,1]^2).  For both the intercept and slope it enumerates:

- 15 removal pairs;
- four response vertices per removal;
- every corner, edge, and interior predictor stratum;
- 480 corner candidates, 320 real edge roots, and 101 real interior roots in
  total; and
- zero flat edges and zero positive-dimensional interior branches.

The exact endpoint intervals are

| coefficient | minimum | maximum |
|---|---:|---:|
| intercept | (-0.609056044462870\ldots) | (0.6358731674265218\ldots) |
| slope | (-0.5494334377738355\ldots) | (1.362583837406014\ldots) |

The JSON certificate records a minimal polynomial, removal pair, algebraic
added-record witness, and box stratum for every selected endpoint.  The
independent script `validate_simple_ols_q2.py` ran 120 differential-evolution
optimizations, one for each removal/response/query combination.  Its maximum
absolute discrepancy from the exact endpoints was
(1.57\times10^{-13}); this numerical run is only a cross-check and is not used
to select the certified candidates.

## Edge cases and obstruction

The positive-retained-Gram hypothesis is substantive.  Once a removal subset
is singular, bounded added records can approach a singular final design from
the regular branch.  A coefficient can then diverge even though the record
domain is compact.  Declaring the exactly singular coefficient undefined does
not compactify the nearby defined graph.  A total oracle must therefore do one
of the following:

1. restrict to radii below (\nu_X(D));
2. report extended-real unbounded endpoints when a singular limit permits
   divergence;
3. impose a declared condition-number or eigenvalue floor; or
4. replace the coefficient by a total convention such as a regularized or
   Moore--Penrose observable, and analyze that observable separately.

The response-vertex reduction is coefficient-specific.  It does not apply to
(R^2), (F), or (t), because those objectives are nonlinear in the added
responses.  For fixed (p,q) they remain exact semialgebraic optimization
problems on the regular strata, with explicit (Q_y=0), residual-zero, and
rank-loss branches.  No scalable all-strata implementation of those larger
systems is claimed here.
