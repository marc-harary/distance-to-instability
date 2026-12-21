import Mathlib

/-!
# Algebraic kernel for the PCC two-support sharpening

After standardizing the final dataset, write the record box as
`[-a,b] × [-c,d]` and the correlation as `ρ`.  The PCC slice-derivative signs
are those of `Dₓ = v - ρu` and `Dᵧ = u - ρv`.

This file checks the nonlinear inequalities used to show that the localized
corner/edge candidates form two mutually exclusive clusters.  It does not
formalize the surrounding analytic step that every record of an endpoint
batch is localized by the slice derivatives.
-/

namespace DistanceToInstability
namespace SupportTwo

/-- Two positive quantities cannot each be strictly smaller than a common
factor `ρ < 1` times the other.  This is the bottom/left and top/right
stationary-edge incompatibility. -/
theorem not_mutual_strict_scale
    {x y ρ : ℝ} (hx : 0 < x) (hρ : 0 < ρ) (hρ1 : ρ < 1) :
    ¬ (x < ρ * y ∧ y < ρ * x) := by
  intro h
  rcases h with ⟨hxy, hyx⟩
  have hchain : x < (ρ * ρ) * x := by
    calc
      x < ρ * y := hxy
      _ < ρ * (ρ * x) := mul_lt_mul_of_pos_left hyx hρ
      _ = (ρ * ρ) * x := by ring
  have hρsq : ρ * ρ < 1 := by
    simpa using (mul_self_lt_mul_self (le_of_lt hρ) hρ1)
  have hback : (ρ * ρ) * x < x := by
    have := mul_lt_mul_of_pos_right hρsq hx
    simpa using this
  exact (not_lt_of_ge (le_of_lt hback)) hchain

/-- Weak mutual scale inequalities are also impossible for positive
quantities when the common factor is strictly below one.  This is the kernel
for excluding the off-diagonal corners under negative correlation. -/
theorem not_mutual_weak_scale
    {x y ρ : ℝ} (hx : 0 < x) (hρ : 0 < ρ) (hρ1 : ρ < 1) :
    ¬ (x ≤ ρ * y ∧ y ≤ ρ * x) := by
  intro h
  rcases h with ⟨hxy, hyx⟩
  have hchain : x ≤ (ρ * ρ) * x := by
    calc
      x ≤ ρ * y := hxy
      _ ≤ ρ * (ρ * x) := mul_le_mul_of_nonneg_left hyx (le_of_lt hρ)
      _ = (ρ * ρ) * x := by ring
  have hρsq : ρ * ρ < 1 := by
    simpa using (mul_self_lt_mul_self (le_of_lt hρ) hρ1)
  have hback : (ρ * ρ) * x < x := by
    have := mul_lt_mul_of_pos_right hρsq hx
    simpa using this
  exact (not_le_of_gt hback) hchain

/-- A bottom-edge stationary point and a left-edge stationary point cannot
both lie in their relative edge interiors when `0 < ρ < 1`. -/
theorem bottom_left_edges_incompatible
    {a c ρ : ℝ} (hc : 0 < c) (hρ : 0 < ρ) (hρ1 : ρ < 1) :
    ¬ (c < ρ * a ∧ a < ρ * c) := by
  exact not_mutual_strict_scale hc hρ hρ1

/-- A top-edge stationary point and a right-edge stationary point cannot both
lie in their relative edge interiors when `0 < ρ < 1`. -/
theorem top_right_edges_incompatible
    {b d ρ : ℝ} (hd : 0 < d) (hρ : 0 < ρ) (hρ1 : ρ < 1) :
    ¬ (d < ρ * b ∧ b < ρ * d) := by
  exact not_mutual_strict_scale hd hρ hρ1

/-- The lower-left corner normal-cone inequalities exclude both incident
relative-interior stationary edge candidates. -/
theorem lowerLeft_excludes_incident_edges
    {a c ρ : ℝ} (hbottom : ρ * a ≤ c) (hleft : ρ * c ≤ a) :
    (¬ c < ρ * a) ∧ (¬ a < ρ * c) := by
  exact ⟨not_lt_of_ge hbottom, not_lt_of_ge hleft⟩

/-- The upper-right corner normal-cone inequalities exclude both incident
relative-interior stationary edge candidates. -/
theorem upperRight_excludes_incident_edges
    {b d ρ : ℝ} (htop : ρ * b ≤ d) (hright : ρ * d ≤ b) :
    (¬ d < ρ * b) ∧ (¬ b < ρ * d) := by
  exact ⟨not_lt_of_ge htop, not_lt_of_ge hright⟩

/-- With `-1 < ρ < 0`, the two normal-cone inequalities needed by the
upper-left corner of a local maximum are contradictory. -/
theorem negativeCorr_upperLeft_incompatible
    {a d ρ : ℝ} (hd : 0 < d) (hρneg : ρ < 0) (hρlower : -1 < ρ) :
    ¬ (d + ρ * a ≤ 0 ∧ 0 ≤ -a - ρ * d) := by
  intro h
  have hs : 0 < -ρ := by linarith
  have hs1 : -ρ < 1 := by linarith
  have hda : d ≤ (-ρ) * a := by linarith [h.1]
  have had : a ≤ (-ρ) * d := by linarith [h.2]
  exact not_mutual_weak_scale hd hs hs1 ⟨hda, had⟩

/-- With `-1 < ρ < 0`, the two normal-cone inequalities needed by the
lower-right corner of a local maximum are contradictory. -/
theorem negativeCorr_lowerRight_incompatible
    {b c ρ : ℝ} (hc : 0 < c) (hρneg : ρ < 0) (hρlower : -1 < ρ) :
    ¬ (0 ≤ -c - ρ * b ∧ b + ρ * c ≤ 0) := by
  intro h
  have hs : 0 < -ρ := by linarith
  have hs1 : -ρ < 1 := by linarith
  have hcb : c ≤ (-ρ) * b := by linarith [h.1]
  have hbc : b ≤ (-ρ) * c := by linarith [h.2]
  exact not_mutual_weak_scale hc hs hs1 ⟨hcb, hbc⟩

/-- For `0 < s < 1`, the normal derivative at a stationary bottom or left
edge under correlation `-s` has the strictly wrong sign for a local maximum.
The other two edges follow by negating this expression. -/
theorem reciprocal_gap_pos
    {c s : ℝ} (hc : 0 < c) (hs : 0 < s) (hs1 : s < 1) :
    0 < c / s - s * c := by
  rw [sub_pos, lt_div_iff₀ hs]
  have hsq : s * s < 1 := by
    simpa using (mul_self_lt_mul_self (le_of_lt hs) hs1)
  have hscaled := mul_lt_mul_of_pos_right hsq hc
  simpa [mul_assoc, mul_left_comm, mul_comm] using hscaled

end SupportTwo
end DistanceToInstability
