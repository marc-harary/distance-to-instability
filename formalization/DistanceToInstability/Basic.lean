import Mathlib

/-!
# Algebraic core for radius-k Pearson-correlation attainability

This file formalizes the five additive raw moments used by the paper.  It proves
the bivariate Welford merge identities and the moment formulas for a batch
supported on two points.  The finite support-reduction consequences and their
exact integer multiplicities are developed in `DistanceToInstability.Extremizer`.
-/

namespace DistanceToInstability

noncomputable section

/-- Raw count, first moments, and second moments of a weighted bivariate sample. -/
structure RawMoments where
  n : ℝ
  sx : ℝ
  sy : ℝ
  sxx : ℝ
  syy : ℝ
  sxy : ℝ

namespace RawMoments

@[ext] theorem ext (a b : RawMoments)
    (hn : a.n = b.n) (hsx : a.sx = b.sx) (hsy : a.sy = b.sy)
    (hsxx : a.sxx = b.sxx) (hsyy : a.syy = b.syy)
    (hsxy : a.sxy = b.sxy) : a = b := by
  cases a
  cases b
  simp_all

instance : Add RawMoments where
  add a b :=
    { n := a.n + b.n
      sx := a.sx + b.sx
      sy := a.sy + b.sy
      sxx := a.sxx + b.sxx
      syy := a.syy + b.syy
      sxy := a.sxy + b.sxy }

@[simp] theorem add_n (a b : RawMoments) : (a + b).n = a.n + b.n := rfl
@[simp] theorem add_sx (a b : RawMoments) : (a + b).sx = a.sx + b.sx := rfl
@[simp] theorem add_sy (a b : RawMoments) : (a + b).sy = a.sy + b.sy := rfl
@[simp] theorem add_sxx (a b : RawMoments) : (a + b).sxx = a.sxx + b.sxx := rfl
@[simp] theorem add_syy (a b : RawMoments) : (a + b).syy = a.syy + b.syy := rfl
@[simp] theorem add_sxy (a b : RawMoments) : (a + b).sxy = a.sxy + b.sxy := rfl

/-- Mean of the first coordinate. -/
def meanX (s : RawMoments) : ℝ := s.sx / s.n

/-- Mean of the second coordinate. -/
def meanY (s : RawMoments) : ℝ := s.sy / s.n

/-- Unnormalized centered sum of squares in the first coordinate. -/
def qx (s : RawMoments) : ℝ := s.sxx - s.sx ^ 2 / s.n

/-- Unnormalized centered sum of squares in the second coordinate. -/
def qy (s : RawMoments) : ℝ := s.syy - s.sy ^ 2 / s.n

/-- Unnormalized centered cross-product. -/
def qxy (s : RawMoments) : ℝ := s.sxy - s.sx * s.sy / s.n

/-- Pearson correlation as a partial algebraic expression.
It is statistically meaningful when `qx s > 0` and `qy s > 0`. -/
noncomputable def pearson (s : RawMoments) : ℝ :=
  qxy s / Real.sqrt (qx s * qy s)

/-- A unit-mass observation. -/
def point (x y : ℝ) : RawMoments :=
  { n := 1, sx := x, sy := y, sxx := x ^ 2, syy := y ^ 2, sxy := x * y }

/-- The raw moments of mass `a` at `u` and mass `q-a` at `v`. -/
def twoAtomic (a q : ℝ) (u v : ℝ × ℝ) : RawMoments :=
  { n := q
    sx := a * u.1 + (q - a) * v.1
    sy := a * u.2 + (q - a) * v.2
    sxx := a * u.1 ^ 2 + (q - a) * v.1 ^ 2
    syy := a * u.2 ^ 2 + (q - a) * v.2 ^ 2
    sxy := a * u.1 * u.2 + (q - a) * v.1 * v.2 }

/-- First-coordinate Welford merge identity. -/
theorem qx_add (a b : RawMoments) (ha : a.n ≠ 0) (hb : b.n ≠ 0)
    (hab : a.n + b.n ≠ 0) :
    qx (a + b) = qx a + qx b +
      (a.n * b.n / (a.n + b.n)) * (meanX b - meanX a) ^ 2 := by
  simp only [qx, meanX, add_n, add_sx, add_sxx]
  field_simp
  ring

/-- Second-coordinate Welford merge identity. -/
theorem qy_add (a b : RawMoments) (ha : a.n ≠ 0) (hb : b.n ≠ 0)
    (hab : a.n + b.n ≠ 0) :
    qy (a + b) = qy a + qy b +
      (a.n * b.n / (a.n + b.n)) * (meanY b - meanY a) ^ 2 := by
  simp only [qy, meanY, add_n, add_sy, add_syy]
  field_simp
  ring

/-- Cross-coordinate Welford merge identity. -/
theorem qxy_add (a b : RawMoments) (ha : a.n ≠ 0) (hb : b.n ≠ 0)
    (hab : a.n + b.n ≠ 0) :
    qxy (a + b) = qxy a + qxy b +
      (a.n * b.n / (a.n + b.n)) *
        (meanX b - meanX a) * (meanY b - meanY a) := by
  simp only [qxy, meanX, meanY, add_n, add_sx, add_sy, add_sxy]
  field_simp
  ring

@[simp] theorem meanX_twoAtomic (a q : ℝ) (u v : ℝ × ℝ) :
    meanX (twoAtomic a q u v) =
      (a * u.1 + (q - a) * v.1) / q := rfl

@[simp] theorem meanY_twoAtomic (a q : ℝ) (u v : ℝ × ℝ) :
    meanY (twoAtomic a q u v) =
      (a * u.2 + (q - a) * v.2) / q := rfl

/-- First-coordinate scatter of a two-atomic batch. -/
theorem qx_twoAtomic (a q : ℝ) (u v : ℝ × ℝ) (hq : q ≠ 0) :
    qx (twoAtomic a q u v) =
      (a * (q - a) / q) * (u.1 - v.1) ^ 2 := by
  simp only [qx, twoAtomic]
  field_simp
  ring

/-- Second-coordinate scatter of a two-atomic batch. -/
theorem qy_twoAtomic (a q : ℝ) (u v : ℝ × ℝ) (hq : q ≠ 0) :
    qy (twoAtomic a q u v) =
      (a * (q - a) / q) * (u.2 - v.2) ^ 2 := by
  simp only [qy, twoAtomic]
  field_simp
  ring

/-- Cross scatter of a two-atomic batch. -/
theorem qxy_twoAtomic (a q : ℝ) (u v : ℝ × ℝ) (hq : q ≠ 0) :
    qxy (twoAtomic a q u v) =
      (a * (q - a) / q) * (u.1 - v.1) * (u.2 - v.2) := by
  simp only [qxy, twoAtomic]
  field_simp
  ring

end RawMoments
end
end DistanceToInstability
