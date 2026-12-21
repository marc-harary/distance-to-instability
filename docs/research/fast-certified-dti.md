# Fast certified DTI without branch enumeration

## Setting

Let a size-`n` dataset have normalized additive state

\[
z(D)=\frac1n\sum_{i=1}^n\psi(x_i),
\]

where the feature image has Euclidean diameter at most `Delta`.  Fix a strict
decision label `y` and a differentiable oriented margin `H_y` such that

\[
H_y(z(D))<0,
\qquad
f(D')\ne y \Longrightarrow H_y(z(D'))\ge 0.
\]

Assume throughout the public summary region that

\[
\|\nabla H_y\|_2\le G,
\qquad
\|\nabla H_y(z)-\nabla H_y(z')\|_2\le L\|z-z'\|_2.
\]

For `g_D = grad H_y(z(D))`, put

\[
a_i(D)=\langle g_D,\psi(x_i)\rangle,
\qquad
m_D=\max_{x\in\mathcal X}\langle g_D,\psi(x)\rangle,
\]

and write `a_(1) <= ... <= a_(n)`.  The exact linearized gain from `h`
fixed-size replacements is

\[
A_h(D)=\frac{h m_D-\sum_{j=1}^h a_{(j)}(D)}{n}.
\]

The direct curvature certificate is

\[
C_h(D)=H_y(z(D))+A_h(D)+\frac{L\Delta^2h^2}{2n^2}.
\]

## Impact and witness theorem

For every dataset `D'` within `h` fixed-size replacements,

\[
H_y(z(D'))\le C_h(D).
\]

Indeed, `||z(D')-z(D)|| <= h Delta/n`; Taylor's theorem gives the quadratic
remainder, and sorting computes the exact maximum of the linear term.  Thus
`C_h(D) < 0` certifies stability through radius `h`.

If `x*` maximizes the common linear score, replacing the `h` lowest-scoring
records by copies of `x*` produces an explicit dataset `W_h(D)`.  Therefore

\[
H_y(z(W_h(D)))
\le
\max_{d(D,D')\le h} H_y(z(D'))
\le C_h(D).
\]

The first negative-to-nonnegative certificate and the first successful witness
give a certified interval containing the exact decision-change radius.  The
entire scan uses one support-oracle call, one sort, and prefix sums.

## Exact sensitivity of the certificate

For same-label neighbors `D ~ E`,

\[
\boxed{
|C_h(D)-C_h(E)|
\le
S_h:=\frac{2G\Delta}{n}+\frac{Lh\Delta^2}{n^2}.
}
\]

Proof: the base margins differ by at most `G Delta/n`.  Pair every `h`-edit
plan from `D` with the plan using the same edited indices and inserted records
from `E`.  The two displacement vectors agree unless the distinguished
neighboring record is edited, and in all cases their difference has norm at
most `Delta/n`; each displacement has norm at most `h Delta/n`.  Hence

\[
|A_h(D)-A_h(E)|
\le \frac{G\Delta}{n}+\frac{Lh\Delta^2}{n^2}.
\]

Adding the base-margin bound proves the claim.  Sorting creates no additional
term: `A_h` is the support function of the finite set of feasible linearized
displacements, and the pairing argument compares those support functions
directly.

## A standard PTR score

For `S_h > 0`, define

\[
q_h(D)=\left[-\frac{C_h(D)}{S_h}\right]_+,
\qquad
Q_K(D)=\max_{1\le h\le K}q_h(D).
\]

On same-label edges, every `q_h` is 1-Lipschitz.  On a different-label edge,
the neighboring dataset itself is a radius-one adverse witness, so
`C_h(D) >= 0` for every `h >= 1`; both endpoint scores are zero.  Positive
part and finite maximum preserve the Lipschitz constant.  Consequently

\[
Q_K \text{ is globally 1-Lipschitz},
\qquad
0\le Q_K(D)\le d_{\rm inst}(D).
\]

This turns the fast certificate into ordinary noisy-distance PTR: release
`f(D)` when

\[
Q_K(D)+\operatorname{Lap}(1/\epsilon)
>
\epsilon^{-1}\log(1/\delta),
\]

and otherwise abstain.  The usual same-label Laplace argument gives pure
`epsilon` privacy; on a different-label edge, either non-abstaining output has
probability at most `delta/2`.  Hence the mechanism is
`(epsilon, delta)`-differentially private.

## Adjacency-coherent moment boxes

There is a second `O(d n log n)` certificate that is often much tighter.  For
each additive coordinate, sorting separately gives its exact minimum and
maximum over the radius-`h` replacement ball.  Their Cartesian product
`B_h(D)` contains the exact reachable state set.  Exact ball inclusion on an
adjacency edge implies

\[
B_h(D)\subseteq B_{h+1}(E).
\]

Any inclusion-isotone interval extension of the decision margin therefore
gives an adjacency-coherent outer crossing radius.  Its DTI lower bound
`d_box` is integer-valued, 1-Lipschitz, and at most true DTI.  The combined
score

\[
Q_K^{\rm comb}(D)=\max\{Q_K(D),d_{\rm box}(D)\}
\]

retains all three properties and can be used in the same PTR mechanism.

## Pearson specialization and singular data

After public affine normalization to `[-1,1]^2`, use the polynomial margin

\[
G_t=(\operatorname{Cov}(X,Y))^2
-t^2\operatorname{Var}(X)\operatorname{Var}(Y).
\]

For a nonsignificant input take `H=G_t`; for a significant input take
`H=-G_t`.  If either marginal variance vanishes, positive-semidefiniteness of
the covariance matrix forces the covariance to vanish, hence `G_t=0`.
Threshold equality also gives `G_t=0`.  Both are explicit nonreleasable
boundary states, so the binary mechanism never assigns an artificial
correlation to a zero-variance dataset.

On the normalized moment region and for `0 < t < 1`, direct differentiation
gives

\[
\|\nabla G_t\|_2^2\le 38,
\qquad
\|\nabla^2G_t\|_{\rm op}\le16.
\]

The implementation uses the public feature-diameter bound `Delta^2 <= 14`,
so it may take

\[
C_h=H+A_h+112h^2/n^2,
\qquad
S_h=48/n+224h/n^2.
\]

The support oracle is the exact maximum of a quadratic polynomial on a box:
four corners, the concave stationary point of each edge, and the interior
stationary point suffice.  No endpoint-branch enumeration is performed.

## Certified implementation boundary

`experiments/fast_dti_certificate.py` treats the declared fixed-point dataset
as exact and performs every safety comparison in rational arithmetic.  The
standard Student-t critical correlation used in the public-data study is
frozen as a declared twelve-decimal rational; exactness is conditional on that
input threshold rather than a claim about floating-point tail evaluation. The
decimal endpoints written to JSON use directed floor/ceiling rounding.  The
implementation separately records the generic Taylor certificate, the
adjacency-coherent moment-box certificate, explicit linearized witnesses, and
the exact Pearson degeneracy radius.  Floating point is used only for input
quantization, plotting, timing, and simulated PTR probabilities; it never
decides whether a dataset is certified safe.
