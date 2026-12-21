# Lean guide for the short theory paper

This page maps every numbered result in
[`paper/short_theory_paper.tex`](../paper/short_theory_paper.tex) to its formal
verification status. It is the readable companion to the machine-authoritative
[`theorem_registry.json`](theorem_registry.json).

The coverage labels have a strict meaning:

- **full**: the listed Lean declaration proves the stated manuscript result;
- **kernel**: Lean proves named algebraic or order-theoretic ingredients, and
  the manuscript supplies the global assembly; and
- **paper proof**: the result is proved in the manuscript and no Lean claim is
  made for it.

The root module is
[`DistanceToInstability.lean`](DistanceToInstability.lean). Build the pinned
development with:

```sh
cd formalization
lake build
```

## Result crosswalk

| Short-paper result | Status | Lean sources and declarations |
|---|---|---|
| Theorem 2.1, exact bounded-replacement factorization (`thm:factorization`) | Paper proof | No Lean claim |
| Corollary 2.2, exact add/remove factorization (`thm:add-remove`) | Paper proof | No Lean claim |
| Proposition 2.3, scalar interval profiles (`prop:intervals`) | Paper proof | No Lean claim |
| Theorem 3.1, common-score localization (`thm:common-score`) | Paper proof | No Lean claim |
| Corollary 3.2, polynomial-box support bound (`cor:box-bound`) | Paper proof | No Lean claim |
| Proposition 4.1, PCC degeneracy radius (`prop:degeneracy`) | Paper proof | No Lean claim |
| Theorem 4.2, sharp PCC two-support theorem (`thm:pcc-two`) | **Kernel** | See the four modules and declarations below |
| Corollary 4.3, exact algebraic PCC endpoints (`cor:pcc-endpoints`) | Paper proof | No Lean claim |
| Theorem 5.1, exact lattice reachability (`thm:lattice`) | Paper proof | No Lean claim |
| Theorem 5.2, work/depth decomposition (`thm:runtime`) | Paper proof | No Lean claim |
| Theorem 5.3, weak NP-completeness (`thm:hardness`) | Paper proof | [Expanded reduction](../docs/WEAK_NP_COMPLETENESS.md) |
| Theorem 6.1, projected-hypersimplex certificate (`thm:projected`) | Paper proof | No Lean claim |
| Proposition 6.2, sorted moment boxes (`prop:boxes`) | Paper proof | No Lean claim |
| Theorem 7.1, reachable states to decision radii (`thm:profile-to-dti`) | **Kernel** | [`Optimization.lean`](DistanceToInstability/Optimization.lean), declarations below |
| Corollary 7.2, PTR and categorical smooth sensitivity (`cor:privacy`) | Paper proof | No Lean claim |
| Theorem 7.3, selective-release frontier (`thm:selective-frontier`) | Paper proof | No Lean claim |

## Sharp PCC theorem: checked kernels

Theorem 4.2 is not marked as fully formalized. The paper combines the following
machine-checked ingredients with an analytic classification of boundary
strata and support multiplicities:

- [`Endpoint.lean`](DistanceToInstability/Endpoint.lean):
  `card_batchSupport_le_nine_of_endpoint`, the preliminary finite-candidate
  endpoint localization;
- [`FirstOrder.lean`](DistanceToInstability/FirstOrder.lean):
  `meanSaddleForm_pos_diag` and `meanSaddleForm_neg_antidiag`, the opposite
  diagonal signs excluding the mean saddle;
- [`SupportTwo.lean`](DistanceToInstability/SupportTwo.lean):
  `bottom_left_edges_incompatible`, `top_right_edges_incompatible`,
  `negativeCorr_upperLeft_incompatible`, and
  `negativeCorr_lowerRight_incompatible`, the normal-cone incompatibilities;
  and
- [`Extremizer.lean`](DistanceToInstability/Extremizer.lean): retained
  two-atomic algebraic identities used as an independent consistency kernel.

The universal two-support conclusion, its treatment of exceptional faces, and
the exact algebraic endpoint procedure remain manuscript proofs. The registry
uses `kernel` precisely to prevent those checked ingredients from being
mistaken for a fully formalized global theorem.

## Reachable states to decision radii: checked kernel

[`Optimization.lean`](DistanceToInstability/Optimization.lean) proves the
set-theoretic core used by Theorem 7.1:

- `badSetHit_iff_exists_witness`;
- `outer_avoids_bad_certifies`; and
- `reachableValues_eq_image`.

The manuscript's algorithmic construction of each reachable profile and its
complexity bounds are paper proofs.

## Additional checked infrastructure

The formalization also contains reusable results that support the broader
monograph but are not advertised as full proofs of the short-paper theorems:

- [`Basic.lean`](DistanceToInstability/Basic.lean): raw moments and merge
  identities;
- [`Scatter.lean`](DistanceToInstability/Scatter.lean): multivariate
  trace-scatter merge identities;
- [`Attainability.lean`](DistanceToInstability/Attainability.lean): attainable
  balls and radius nesting;
- [`FastCertificate.lean`](DistanceToInstability/FastCertificate.lean): score
  normalization, maximum closure, and domination by true DTI;
- [`RobustDecision.lean`](DistanceToInstability/RobustDecision.lean): selective
  decisions, threshold monotonicity, and robust envelopes; and
- [`Bayesian.lean`](DistanceToInstability/Bayesian.lean): posterior and
  completion identities.

The repository verifier checks that every declaration named in
[`theorem_registry.json`](theorem_registry.json) exists in the listed source
and rejects paper-only entries that accidentally acquire a formalization
claim.
