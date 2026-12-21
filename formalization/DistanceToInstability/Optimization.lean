import Mathlib

/-!
# Additive-state and optimization closure

The results here certify the set-theoretic core of the paper's optimization
closure: once all edited additive states are known, values, optimizers,
feasibility labels, active sets, and any other state-derived object are obtained
by taking an image.  No statistic-specific argument is required.
-/

namespace DistanceToInstability

noncomputable section

/-- States reachable from `x` within edit radius `k`. -/
def reachableStates {X S : Type*} (dist : X → X → ℕ)
    (summary : X → S) (x : X) (k : ℕ) : Set S :=
  summary '' {y | dist x y ≤ k}

/-- The radius-`k` stability oracle: some reachable state lies in `bad`. -/
def badSetHit {X S : Type*} (dist : X → X → ℕ)
    (summary : X → S) (bad : Set S) (x : X) (k : ℕ) : Prop :=
  (reachableStates dist summary x k ∩ bad).Nonempty

/-- A positive bad-set query is exactly a radius-bounded dataset witness. -/
theorem badSetHit_iff_exists_witness {X S : Type*} (dist : X → X → ℕ)
    (summary : X → S) (bad : Set S) (x : X) (k : ℕ) :
    badSetHit dist summary bad x k ↔
      ∃ y, dist x y ≤ k ∧ summary y ∈ bad := by
  constructor
  · rintro ⟨s, ⟨⟨y, hy, rfl⟩, hs⟩⟩
    exact ⟨y, hy, hs⟩
  · rintro ⟨y, hy, hs⟩
    exact ⟨summary y, ⟨⟨y, hy, rfl⟩, hs⟩⟩

/-- If a certified outer reachable set avoids the bad set, then the exact
reachable set avoids it as well.  The converse is intentionally not claimed. -/
theorem outer_avoids_bad_certifies {X S : Type*} (dist : X → X → ℕ)
    (summary : X → S) (bad outer : Set S) (x : X) (k : ℕ)
    (hOuter : reachableStates dist summary x k ⊆ outer)
    (hSafe : outer ∩ bad = ∅) :
    ¬badSetHit dist summary bad x k := by
  intro hHit
  rcases hHit with ⟨s, hsReach, hsBad⟩
  have hsOuter : s ∈ outer := hOuter hsReach
  have : s ∈ outer ∩ bad := ⟨hsOuter, hsBad⟩
  simp [hSafe] at this

/-- Values of a state-dependent functional reachable within radius `k`. -/
def reachableValues {X S V : Type*} (dist : X → X → ℕ)
    (summary : X → S) (value : S → V) (x : X) (k : ℕ) : Set V :=
  (fun y => value (summary y)) '' {y | dist x y ≤ k}

/-- The reachable value set is exactly the image of the reachable state set. -/
theorem reachableValues_eq_image {X S V : Type*} (dist : X → X → ℕ)
    (summary : X → S) (value : S → V) (x : X) (k : ℕ) :
    reachableValues dist summary value x k =
      value '' reachableStates dist summary x k := by
  ext v
  constructor
  · rintro ⟨y, hy, rfl⟩
    exact ⟨summary y, ⟨y, hy, rfl⟩, rfl⟩
  · rintro ⟨s, ⟨y, hy, rfl⟩, rfl⟩
    exact ⟨y, hy, rfl⟩

/-- Any optimizer label, active set, feasibility flag, or other state-derived
decision obeys the same image identity. -/
theorem reachableDecisions_eq_image {X S Y : Type*} (dist : X → X → ℕ)
    (summary : X → S) (decision : S → Y) (x : X) (k : ℕ) :
    (fun y => decision (summary y)) '' {y | dist x y ≤ k} =
      decision '' reachableStates dist summary x k := by
  simpa only [reachableValues] using
    reachableValues_eq_image dist summary decision x k

/-- Radius profiles are nested before and after applying any state functional. -/
theorem reachableStates_mono {X S : Type*} (dist : X → X → ℕ)
    (summary : X → S) (x : X) {k l : ℕ} (hkl : k ≤ l) :
    reachableStates dist summary x k ⊆ reachableStates dist summary x l := by
  rintro s ⟨y, hy, rfl⟩
  exact ⟨y, hy.trans hkl, rfl⟩

theorem reachableValues_mono {X S V : Type*} (dist : X → X → ℕ)
    (summary : X → S) (value : S → V) (x : X) {k l : ℕ} (hkl : k ≤ l) :
    reachableValues dist summary value x k ⊆
      reachableValues dist summary value x l := by
  rintro v ⟨y, hy, rfl⟩
  exact ⟨y, hy.trans hkl, rfl⟩

/-- A parametric optimization problem represented only by its state-dependent
value, selected optimizer, feasibility, and active-set maps. -/
structure StateOptimization (S Xstar Active : Type*) where
  value : S → ℝ
  optimizer : S → Xstar
  feasible : S → Bool
  activeSet : S → Active

/-- Every observable of a state optimization problem is compiled from the
same reachable-state set. -/
theorem optimization_observable_closure {D S Xstar Active V : Type*}
    (dist : D → D → ℕ) (summary : D → S)
    (_P : StateOptimization S Xstar Active) (observable : S → V)
    (x : D) (k : ℕ) :
    (fun y => observable (summary y)) '' {y | dist x y ≤ k} =
      observable '' reachableStates dist summary x k := by
  exact reachableDecisions_eq_image dist summary observable x k

end

end DistanceToInstability
