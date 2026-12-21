# Dense finite-rank interactions admit exact additive lifts

## Result

Let

\[
H(D)=\sum_{\{i_1,\ldots,i_d\}\subseteq[n]}
h(z_{i_1},\ldots,z_{i_d})
\]

be a complete-graph, order-\(d\) interaction statistic.  Suppose the symmetric
kernel has a finite tensor expansion

\[
h(z_1,\ldots,z_d)
=\sum_{\rho=1}^R c_\rho\,
\operatorname{Sym}\!\left[
\prod_{j=1}^d f_{\rho j}(z_j)
\right].
\]

Then \(H\) is a deterministic polynomial of at most
\(R(2^d-1)\) additive record summaries.  One valid feature family is

\[
M_{\rho,B}(D)
=\sum_{i=1}^n\prod_{j\in B}f_{\rho j}(z_i),
\qquad
\varnothing\ne B\subseteq[d].
\]

Consequently, for fixed \(R\) and \(d\), every edit-ball, DTI, robust-bias,
PTR, and categorical smooth-sensitivity construction in the additive-summary
framework applies without a treewidth assumption.  The original interaction
graph may be complete.

## Exact identity

For one tensor term and a set partition \(\pi\) of \([d]\), put

\[
\mu(\pi)=\prod_{B\in\pi}(-1)^{|B|-1}(|B|-1)!.
\]

Möbius inversion on the partition lattice gives

\[
\sum_{i_1,\ldots,i_d\ \mathrm{distinct}}
\prod_{j=1}^d f_j(z_{i_j})
=
\sum_{\pi\in\Pi_d}\mu(\pi)
\prod_{B\in\pi}
\left(\sum_i\prod_{j\in B}f_j(z_i)\right).
\]

Dividing by \(d!\) turns the ordered-distinct sum into the complete
unordered-subset sum of the symmetrized kernel.  Summing the identity over the
\(R\) tensor terms proves the claim.  The formula includes all collision
corrections; it is not a mean-field or asymptotic approximation.

For polynomial scalar kernels, the lift often collapses further.  If a tensor
term has exponents \((a_1,\ldots,a_d)\), every required block summary is a
power sum \(p_r=\sum_i z_i^r\) with
\(r=\sum_{j\in B}a_j\).  The executed mixed order-two, order-three, and
order-four example therefore needs only \(p_1,p_2,p_3,p_4\).

## Executed validation

`experiments/finite_rank_interactions.py` performs two independent exact
checks:

1. direct complete-subset evaluation versus the partition-lattice formula;
2. exhaustive finite-alphabet relabeling versus an edit-ball dynamic program
   on the lifted moment vector.

The frozen full run contains 32/32 exact identity matches and 12/12 exact
edit-ball reachability matches.  A radius-three mixed pair/triple/quadruple
statistic was then processed through \(n=1024\).  All values and reachability
comparisons use integer or rational arithmetic; wall time alone is numerical.

## Boundary of the result

The theorem does not cover a kernel whose exact tensor rank grows with \(n\),
an interaction order that grows with \(n\), or arbitrary graph-dependent edge
weights that do not themselves have a fixed-dimensional separable
representation.  Bounded treewidth and finite tensor rank are complementary:
the former restricts interaction topology, while the latter can absorb dense
topology into a fixed additive lift.
