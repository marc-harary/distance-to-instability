# Weak NP-completeness of exact DTI reachability

This note gives the expanded reductions behind Theorem 5.3 of the short paper
and Theorems 6.20 and 6.23 of the monograph. It is included separately so that
the computational obstruction can be checked without searching the longer
manuscript.

The results are deliberately narrow and precise:

1. zero-Pearson-correlation deletion is weakly NP-complete, even with binary
   second coordinates; and
2. exact decision-change radius under full replacement is weakly NP-complete
   for a one-dimensional additive summary on a finite integer domain.

They establish hardness of the exact discrete reachability layer. They do not
assert hardness of the continuous addition endpoint problem or of the convex
outer certificates.

## 1. Zero-correlation deletion

### Problem

Given a nondegenerate indexed integer multiset
`D = ((x_i,y_i))_{i=1}^N` and an integer `k`, decide whether deleting at most
`k` records leaves a nondegenerate dataset with Pearson correlation zero.

The problem is in NP: a deletion set is a polynomial-size witness, and the
two variances and centered covariance can be checked exactly with integer
arithmetic after clearing denominators.

### Exact-cardinality padding

Start with a Subset Sum instance consisting of positive integers
`a_1,...,a_n` and a target `0 < T <= A := sum_i a_i`. Set

```text
B  = A + T + 1,
q  = n,
L  = 2n,
T' = nB + T.
```

Create `L` item weights

```text
c_i     = B + a_i    for 1 <= i <= n,
c_{n+i} = B          for 1 <= i <= n.
```

A subset of exactly `q` item weights sums to `T'` if and only if its selected
original items solve the starting Subset Sum instance; dummy `B`-items fill
the unused positions. No subset of fewer than `q` items reaches `T'`, because
such a subset has sum at most `(n-1)B + A < T'`.

Let `C_tot = sum_i c_i`. Put `u = q+1` and `P = q+1`. Choose an integer `K`
large enough that

```text
x_0 = K + 1/P > (C_tot + (u-1)T')/(L-q),
```

and define

```text
M = ((L-q+u)x_0 - C_tot + T')/u.
```

Then

```text
M - x_0 = ((L-q)x_0 - C_tot + T')/u > T'.
```

Construct the rational dataset from

- the `L` item records `(c_i,1)`;
- `u` copies of the upper anchor `(M,1)`; and
- `u` copies of the lower anchor `(x_0,0)`.

Multiplying every first coordinate by the common positive denominator `uP`
produces an integer dataset without changing whether the correlation is zero.

### Why only the intended deletion can work

Consider a deletion set of size at most `q`. Let it delete `s` item records
whose weights sum to `C_S`, `b` upper anchors, and `a` lower anchors. Each
anchor type has `q+1` copies, so both binary groups remain nonempty. For binary
`y`, zero covariance is equivalent to equality of the two group means. The
lower-group mean remains `x_0`; after substitution of the definition of `M`,
the equality of group means becomes

```text
C_S = T' + (s-q)x_0 - b(M-x_0).                 (1)
```

If `b >= 1`, the right side of (1) is at most
`T'-(M-x_0) < 0`, impossible because `C_S >= 0`. If `b = 0` and `s < q`, the
right side has nonzero fractional part `-(q-s)/P`, whereas `C_S` is an
integer. Hence every zero-correlation witness has `s=q` and `b=0`; the edit
budget then also forces `a=0`. Equation (1) reduces to `C_S=T'`, exactly the
padded Subset Sum instance.

Conversely, a Subset Sum solution padded with dummy items yields `q` item
deletions with equal surviving group means. The surviving anchors have
distinct first coordinates, so both coordinate variances are positive. The
construction has polynomial bit length. This proves NP-hardness and, together
with membership, NP-completeness.

The exact lattice-reachability dynamic program is pseudopolynomial in the
integer coordinate ranges. Thus the completeness result has the standard weak
Subset Sum profile; a strongly polynomial exact algorithm for this general
reachability problem would imply `P = NP`.

## 2. Full-replacement decision-change radius

The preceding obstruction is not an artifact of deletion adjacency, Pearson
correlation, a continuous domain, or a growing feature dimension.

Use the positive exact-cardinality instance `c_1,...,c_L,T_*,q` constructed
above (there `T_* = T'`). Let `W = sum_i c_i`, choose `B = W+1`, and define

```text
X     = {0, B+c_1, ..., B+c_L},
D     = {B+c_1, ..., B+c_L},
theta = sum_{x in D} x - (qB+T_*),
k     = q.
```

On this finite integer domain, define the binary decision

```text
f_theta(D') = 1{ |sum_{x in D'} x - theta| < 1/2 }.
```

All attainable sums are integers, so this decision equals one exactly at sum
`theta`; the starting dataset has label zero.

Consider a replacement within distance `q`. Let `I` be the changed positions
and let `h` new records equal zero. The decrease in total sum is

```text
hB + E,
E = sum_{i in I} c_i
    - sum_{i in I: new record is B+c_{j(i)}} c_{j(i)} <= W.
```

If the decrease equals `qB+T_*` while `h<q`, then
`E=(q-h)B+T_* > B > W`, a contradiction. Therefore `h=q`. The edit budget now
forces exactly `q` changed positions and every replacement value to be zero.
Reaching `theta` is consequently equivalent to choosing exactly `q` original
items whose `c_i` values sum to `T_*`. The converse is immediate by replacing
those records with zero.

The construction has polynomial bit length, a replacement witness is checked
in polynomial time, and a dynamic program over edit count and integer sum is
pseudopolynomial. The exact full-replacement decision-change-radius problem is
therefore weakly NP-complete even for a scalar additive summary on a finite
compact integer domain.

## 3. Consequence for the framework

The hardness result and the algorithms match at the appropriate level:

- exact lattice reachability is pseudopolynomial and weakly NP-complete in
  general;
- fixed-radius enumeration is still finite, and can be practical for small
  radius or small reachable state sets; and
- the range-independent projected-hypersimplex and sorted-moment constructions
  give one-sided certificates without claiming to solve the hard exact problem.

The manuscript source containing the same detailed argument is
[`paper/distance_to_instability.tex`](../paper/distance_to_instability.tex),
under `Weak NP-completeness reduction`. The concise theorem is in
[`paper/short_theory_paper.tex`](../paper/short_theory_paper.tex).
