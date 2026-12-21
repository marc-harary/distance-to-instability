import Mathlib

/-!
# Radius-k decision robustness

This file formalizes the statistic-independent reachable-state reduction used in the paper.
It treats a decision rule on an arbitrary dataset space equipped with a
natural-number-valued edit distance.  No Pearson-correlation assumptions enter.
-/

namespace DistanceToInstability

noncomputable section

/-- A decision is stable through radius `k` at `x` when it is constant on the
closed edit ball. -/
def StableAt {X Y : Type*} (dist : X → X → ℕ) (f : X → Y)
    (k : ℕ) (x : X) : Prop :=
  ∀ y, dist x y ≤ k → f y = f x

/-- The deterministic radius-`k` certified selector: release the decision
exactly when it is stable, and abstain otherwise. -/
noncomputable def certifiedDecision {X Y : Type*} (dist : X → X → ℕ)
    (f : X → Y) (k : ℕ) (x : X) : Option Y := by
  classical
  exact if StableAt dist f k x then some (f x) else none

theorem certifiedDecision_eq_some_iff {X Y : Type*}
    (dist : X → X → ℕ) (f : X → Y) (k : ℕ) (x : X) :
    certifiedDecision dist f k x = some (f x) ↔ StableAt dist f k x := by
  classical
  simp [certifiedDecision]

theorem certifiedDecision_eq_none_iff {X Y : Type*}
    (dist : X → X → ℕ) (f : X → Y) (k : ℕ) (x : X) :
    certifiedDecision dist f k x = none ↔ ¬ StableAt dist f k x := by
  classical
  simp [certifiedDecision]

/-- A selector is radius-`k` sound when every released label is correct on the
entire edit ball around the input. -/
def RadiusSound {X Y : Type*} (dist : X → X → ℕ) (f : X → Y)
    (k : ℕ) (M : X → Option Y) : Prop :=
  ∀ x y b, M x = some b → dist x y ≤ k → f y = b

/-- Any sound release implies stability.  This is the pointwise-maximality
kernel for certified selective testing. -/
theorem stable_of_radiusSound_release {X Y : Type*}
    (dist : X → X → ℕ) (f : X → Y) (k : ℕ) (M : X → Option Y)
    (hsound : RadiusSound dist f k M)
    (x : X) (hx : M x = some (f x)) : StableAt dist f k x := by
  intro y hy
  exact hsound x y (f x) hx hy

/-- Therefore every radius-sound selector abstains wherever the certified
selector abstains, provided selectors may only release the original decision. -/
theorem sound_selector_abstains_if_unstable {X Y : Type*}
    (dist : X → X → ℕ) (f : X → Y) (k : ℕ) (M : X → Option Y)
    (hsound : RadiusSound dist f k M)
    (hselective : ∀ x b, M x = some b → b = f x)
    (x : X) (hunstable : ¬ StableAt dist f k x) : M x = none := by
  cases hxM : M x with
  | none => rfl
  | some b =>
      have hb : b = f x := hselective x b hxM
      have hrelease : M x = some (f x) := by simpa [hb] using hxM
      exact False.elim (hunstable
        (stable_of_radiusSound_release dist f k M hsound x hrelease))

/-- An adversary can force a wrong decision within radius `k`. -/
def AdversariallyWrong {X Y : Type*} (dist : X → X → ℕ)
    (f truth : X → Y) (k : ℕ) (x : X) : Prop :=
  ∃ y, dist x y ≤ k ∧ f y ≠ truth x

/-- Exact pointwise robust-risk decomposition: an adversarial error is either
already present, or the original decision is correct but unstable. -/
theorem adversariallyWrong_iff {X Y : Type*}
    (dist : X → X → ℕ) (f truth : X → Y) (k : ℕ)
    (hrefl : ∀ x, dist x x = 0) (x : X) :
    AdversariallyWrong dist f truth k x ↔
      f x ≠ truth x ∨ (f x = truth x ∧ ¬ StableAt dist f k x) := by
  constructor
  · rintro ⟨y, hy, hwrong⟩
    by_cases hx : f x = truth x
    · right
      refine ⟨hx, ?_⟩
      intro hstable
      exact hwrong ((hstable y hy).trans hx)
    · exact Or.inl hx
  · rintro (hwrong | ⟨hcorrect, hunstable⟩)
    · exact ⟨x, by simp [hrefl x], hwrong⟩
    · classical
      obtain ⟨y, hy⟩ := not_forall.mp hunstable
      have hdist : dist x y ≤ k := by
        by_contra hnot
        exact hy (fun hle => (hnot hle).elim)
      have hneq : f y ≠ f x := by
        intro heq
        exact hy (fun _ => heq)
      exact ⟨y, hdist, fun h => hneq (h.trans hcorrect.symm)⟩

/-- Every score in the radius-`k` ball remains above a threshold. -/
def RejectStable {X : Type*} (dist : X → X → ℕ) (score : X → ℝ)
    (c : ℝ) (k : ℕ) (x : X) : Prop :=
  ∀ y, dist x y ≤ k → c ≤ score y

/-- Every score in the radius-`k` ball remains below a threshold. -/
def AcceptStable {X : Type*} (dist : X → X → ℕ) (score : X → ℝ)
    (c : ℝ) (k : ℕ) (x : X) : Prop :=
  ∀ y, dist x y ≤ k → score y < c

/-- Raising a threshold can only destroy certified rejections. -/
theorem rejectStable_anti {X : Type*} (dist : X → X → ℕ)
    (score : X → ℝ) {c₁ c₂ : ℝ} (hc : c₁ ≤ c₂) (k : ℕ) (x : X) :
    RejectStable dist score c₂ k x → RejectStable dist score c₁ k x := by
  intro h y hy
  exact hc.trans (h y hy)

/-- Raising a threshold can only create certified acceptances. -/
theorem acceptStable_mono {X : Type*} (dist : X → X → ℕ)
    (score : X → ℝ) {c₁ c₂ : ℝ} (hc : c₁ ≤ c₂) (k : ℕ) (x : X) :
    AcceptStable dist score c₁ k x → AcceptStable dist score c₂ k x := by
  intro h y hy
  exact (h y hy).trans_le hc

/-- `u` is a radius-`k` upper envelope of `p` if it dominates every attacked
value and is pointwise no larger than any other such dominator. -/
def IsUpperRadiusEnvelope {X : Type*} (dist : X → X → ℕ)
    (p u : X → ℝ) (k : ℕ) : Prop :=
  (∀ x y, dist x y ≤ k → p y ≤ u x) ∧
  ∀ v : X → ℝ, (∀ x y, dist x y ≤ k → p y ≤ v x) → ∀ x, u x ≤ v x

theorem upperRadiusEnvelope_dominates_attack {X : Type*}
    (dist : X → X → ℕ) (p u : X → ℝ) (k : ℕ)
    (hu : IsUpperRadiusEnvelope dist p u k) (attack : X → X)
    (hattack : ∀ x, dist x (attack x) ≤ k) (x : X) :
    p (attack x) ≤ u x :=
  hu.1 x (attack x) (hattack x)

theorem upperRadiusEnvelope_minimal {X : Type*}
    (dist : X → X → ℕ) (p u v : X → ℝ) (k : ℕ)
    (hu : IsUpperRadiusEnvelope dist p u k)
    (hv : ∀ x y, dist x y ≤ k → p y ≤ v x) (x : X) :
    u x ≤ v x :=
  hu.2 v hv x

end

end DistanceToInstability
