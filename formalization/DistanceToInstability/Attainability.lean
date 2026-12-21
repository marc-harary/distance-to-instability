import DistanceToInstability.Basic

/-!
# Radius-k edit balls and attainable images

This file records the finite-dataset objects used in the paper and proves the
basic nesting property that underlies distance to instability.
-/

namespace DistanceToInstability

noncomputable section

abbrev Point := ℝ × ℝ
abbrev Dataset (n : ℕ) := Fin n → Point

/-- An axis-aligned feasible rectangle. -/
structure Box where
  lx : ℝ
  ux : ℝ
  ly : ℝ
  uy : ℝ

namespace Box

def Contains (B : Box) (p : Point) : Prop :=
  B.lx ≤ p.1 ∧ p.1 ≤ B.ux ∧ B.ly ≤ p.2 ∧ p.2 ≤ B.uy

end Box

def InBox {n : ℕ} (B : Box) (D : Dataset n) : Prop :=
  ∀ i, B.Contains (D i)

/-- Labeled replacement/Hamming distance between finite datasets. -/
noncomputable def hammingDist {n : ℕ} (D D' : Dataset n) : ℕ := by
  classical
  exact (Finset.univ.filter fun i => D i ≠ D' i).card

/-- Radius-`k` bounded replacement ball. -/
def editBall {n : ℕ} (B : Box) (D : Dataset n) (k : ℕ) : Set (Dataset n) :=
  {D' | InBox B D' ∧ hammingDist D D' ≤ k}

theorem editBall_mono {n k l : ℕ} (B : Box) (D : Dataset n) (hkl : k ≤ l) :
    editBall B D k ⊆ editBall B D l := by
  rintro D' ⟨hB, hk⟩
  exact ⟨hB, hk.trans hkl⟩

/-- Five raw sufficient statistics of a finite dataset. -/
noncomputable def stats {n : ℕ} (D : Dataset n) : RawMoments :=
  { n := n
    sx := ∑ i, (D i).1
    sy := ∑ i, (D i).2
    sxx := ∑ i, (D i).1 ^ 2
    syy := ∑ i, (D i).2 ^ 2
    sxy := ∑ i, (D i).1 * (D i).2 }

/-- Correlations attained in the bounded radius-`k` edit ball. -/
noncomputable def attainable {n : ℕ} (B : Box) (D : Dataset n) (k : ℕ) : Set ℝ :=
  (fun D' => RawMoments.pearson (stats D')) '' editBall B D k

theorem attainable_mono {n k l : ℕ} (B : Box) (D : Dataset n) (hkl : k ≤ l) :
    attainable B D k ⊆ attainable B D l := by
  rintro r ⟨D', hD', rfl⟩
  exact ⟨D', editBall_mono B D hkl hD', rfl⟩

end
end DistanceToInstability
