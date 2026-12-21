import Mathlib

/-!
# Normalized fast stability certificates

This file checks the statistic-independent privacy kernel for the paper's
sorted-score curvature certificate.  The analytic Taylor and support-function
bounds are hypotheses here; the checked conclusion is that sensitivity
normalization, positive part, and maxima preserve a one-Lipschitz safety score.
-/

namespace DistanceToInstability

noncomputable section

/-- Normalize a nonpositive safety certificate by its positive sensitivity
bound and truncate at zero. -/
def normalizedSafety (C : ℝ) (S : ℝ) : ℝ := max 0 (-C / S)

theorem normalizedSafety_nonneg (C S : ℝ) : 0 ≤ normalizedSafety C S := by
  exact le_max_left _ _

theorem normalizedSafety_eq_zero_of_nonneg {C S : ℝ} (hC : 0 ≤ C) (hS : 0 ≤ S) :
    normalizedSafety C S = 0 := by
  unfold normalizedSafety
  rw [max_eq_left]
  exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hC) hS

/-- Dividing an `S`-sensitive certificate by `S` and taking positive part
produces a one-sensitive score. -/
theorem normalizedSafety_diff_le_one {C₁ C₂ S : ℝ}
    (hS : 0 < S) (hC : |C₁ - C₂| ≤ S) :
    |normalizedSafety C₁ S - normalizedSafety C₂ S| ≤ 1 := by
  unfold normalizedSafety
  calc
    |max 0 (-C₁ / S) - max 0 (-C₂ / S)|
        ≤ max |(0 : ℝ) - 0| |(-C₁ / S) - (-C₂ / S)| :=
          abs_max_sub_max_le_max _ _ _ _
    _ = |C₁ - C₂| / S := by
      rw [sub_self, abs_zero, max_eq_right (abs_nonneg _)]
      have hnum : -C₁ - -C₂ = -(C₁ - C₂) := by ring
      rw [← sub_div, hnum, abs_div, abs_neg, abs_of_pos hS]
    _ ≤ 1 := (div_le_one hS).2 hC

/-- The pointwise maximum of two one-sensitive edge scores remains
one-sensitive. -/
theorem max_diff_le_one {a₁ a₂ b₁ b₂ : ℝ}
    (ha : |a₁ - a₂| ≤ 1) (hb : |b₁ - b₂| ≤ 1) :
    |max a₁ b₁ - max a₂ b₂| ≤ 1 := by
  exact (abs_max_sub_max_le_max _ _ _ _).trans (max_le ha hb)

/-- A nonnegative globally one-Lipschitz score that vanishes on every unstable
dataset is bounded by the distance to every unstable witness. -/
theorem safetyScore_le_unstableDistance {X : Type*}
    (dist : X → X → ℕ) (Q : X → ℝ) (D A : X)
    (hQ_nonneg : 0 ≤ Q D) (hA_zero : Q A = 0)
    (hLip : |Q D - Q A| ≤ dist D A) :
    Q D ≤ dist D A := by
  simpa [hA_zero, abs_of_nonneg hQ_nonneg] using hLip

/-- Combining a normalized curvature score with an adjacency-coherent outer
distance by a maximum preserves the common unit sensitivity bound. -/
theorem combinedSafety_diff_le_one {q₁ q₂ d₁ d₂ : ℝ}
    (hq : |q₁ - q₂| ≤ 1) (hd : |d₁ - d₂| ≤ 1) :
    |max q₁ d₁ - max q₂ d₂| ≤ 1 :=
  max_diff_le_one hq hd

end

end DistanceToInstability
