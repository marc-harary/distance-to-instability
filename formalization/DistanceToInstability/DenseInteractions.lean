import Mathlib

/-!
# Dense finite-rank pair interactions

This module checks the order-two kernel of the partition-lattice lift. A
complete-graph symmetrized rank-one interaction is exactly a polynomial of
three additive summaries, irrespective of the graph's treewidth.
-/

namespace DistanceToInstability

namespace DenseInteractions

variable {α R : Type*} [CommRing R]

/-- Complete-graph interaction for the symmetric kernel
`f(x) g(y) + g(x) f(y)`, written recursively over unordered pairs. -/
def pairInteraction (f g : α → R) : List α → R
  | [] => 0
  | x :: xs =>
      f x * (xs.map g).sum + g x * (xs.map f).sum + pairInteraction f g xs

/-- A dense rank-one pair interaction is determined by three additive record
summaries: `sum f`, `sum g`, and `sum (f*g)`. -/
theorem pairInteraction_eq_additiveLift (f g : α → R) (xs : List α) :
    pairInteraction f g xs =
      (xs.map f).sum * (xs.map g).sum -
        (xs.map fun x => f x * g x).sum := by
  induction xs with
  | nil => simp [pairInteraction]
  | cons x xs ih =>
      simp only [pairInteraction, List.map_cons, List.sum_cons, ih]
      ring

end DenseInteractions

end DistanceToInstability
