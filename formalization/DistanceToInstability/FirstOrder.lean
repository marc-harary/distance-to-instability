import DistanceToInstability.Localization
import Mathlib.Analysis.Calculus.LocalExtr.Basic

/-!
# First-order localization of a joint batch endpoint

This file proves the scalar derivative identities needed by the shared
finite-candidate lemma.  The slopes are written as the ordinary least-squares
coefficients `C / X` and `C / Y`, avoiding square-root expressions.
-/

namespace DistanceToInstability

noncomputable section

namespace RawMoments

/-- Change the first coordinate of one record from `p.1` to `p.1 + t`. -/
def shiftX (s : RawMoments) (p : Point) (t : ℝ) : RawMoments :=
  { n := s.n
    sx := s.sx + t
    sy := s.sy
    sxx := s.sxx + 2 * p.1 * t + t ^ 2
    syy := s.syy
    sxy := s.sxy + p.2 * t }

/-- Change the second coordinate of one record from `p.2` to `p.2 + t`. -/
def shiftY (s : RawMoments) (p : Point) (t : ℝ) : RawMoments :=
  { n := s.n
    sx := s.sx
    sy := s.sy + t
    sxx := s.sxx
    syy := s.syy + 2 * p.2 * t + t ^ 2
    sxy := s.sxy + p.1 * t }

@[simp] theorem shiftX_n (s : RawMoments) (p : Point) (t : ℝ) :
    (shiftX s p t).n = s.n := rfl

@[simp] theorem shiftY_n (s : RawMoments) (p : Point) (t : ℝ) :
    (shiftY s p t).n = s.n := rfl

theorem qx_shiftX (s : RawMoments) (p : Point) (t : ℝ) (hn : s.n ≠ 0) :
    qx (shiftX s p t) = qx s + 2 * (p.1 - meanX s) * t +
      (1 - 1 / s.n) * t ^ 2 := by
  simp only [qx, meanX, shiftX]
  field_simp
  ring

@[simp] theorem qy_shiftX (s : RawMoments) (p : Point) (t : ℝ) :
    qy (shiftX s p t) = qy s := rfl

theorem qxy_shiftX (s : RawMoments) (p : Point) (t : ℝ) (hn : s.n ≠ 0) :
    qxy (shiftX s p t) = qxy s + (p.2 - meanY s) * t := by
  simp only [qxy, meanY, shiftX]
  field_simp
  ring

@[simp] theorem qx_shiftY (s : RawMoments) (p : Point) (t : ℝ) :
    qx (shiftY s p t) = qx s := rfl

theorem qy_shiftY (s : RawMoments) (p : Point) (t : ℝ) (hn : s.n ≠ 0) :
    qy (shiftY s p t) = qy s + 2 * (p.2 - meanY s) * t +
      (1 - 1 / s.n) * t ^ 2 := by
  simp only [qy, meanY, shiftY]
  field_simp
  ring

theorem qxy_shiftY (s : RawMoments) (p : Point) (t : ℝ) (hn : s.n ≠ 0) :
    qxy (shiftY s p t) = qxy s + (p.1 - meanX s) * t := by
  simp only [qxy, meanX, shiftY]
  field_simp
  ring

end RawMoments

/-- Closed scalar form of an `x`-coordinate slice through a PCC surface. -/
def xSlice (X Y C xi eta k : ℝ) (t : ℝ) : ℝ :=
  (C + eta * t) /
    Real.sqrt ((X + 2 * xi * t + k * t ^ 2) * Y)

/-- Closed scalar form of a `y`-coordinate slice through a PCC surface. -/
def ySlice (X Y C xi eta k : ℝ) (t : ℝ) : ℝ :=
  (C + xi * t) /
    Real.sqrt (X * (Y + 2 * eta * t + k * t ^ 2))

theorem hasDerivAt_xSlice {X Y C xi eta k : ℝ} (hX : 0 < X) (hY : 0 < Y) :
    HasDerivAt (xSlice X Y C xi eta k)
      ((eta * X - C * xi) / (X * Real.sqrt (X * Y))) 0 := by
  have hXY : 0 < X * Y := mul_pos hX hY
  have hs : Real.sqrt (X * Y) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 hXY)
  have hn : HasDerivAt (fun t : ℝ => C + eta * t) eta 0 := by
    have h := (hasDerivAt_const (x := 0) C).add
      ((hasDerivAt_id 0).const_mul eta)
    convert h using 1
    · funext t
      simp
    · ring
  have hq : HasDerivAt (fun t : ℝ => X + 2 * xi * t + k * t ^ 2) (2 * xi) 0 := by
    have h := ((hasDerivAt_const (x := 0) X).add
      ((hasDerivAt_id 0).const_mul (2 * xi))).add
      (((hasDerivAt_id 0).pow 2).const_mul k)
    convert h using 1
    · funext t
      simp
    · norm_num
  have hp : HasDerivAt
      (fun t : ℝ => (X + 2 * xi * t + k * t ^ 2) * Y)
      (2 * xi * Y) 0 := by
    simpa using hq.mul_const Y
  have hd : HasDerivAt
      (fun t : ℝ => Real.sqrt ((X + 2 * xi * t + k * t ^ 2) * Y))
      (xi * Y / Real.sqrt (X * Y)) 0 := by
    convert hp.sqrt (by simpa using hXY.ne') using 1
    ring_nf
  have hden : Real.sqrt ((X + 2 * xi * 0 + k * 0 ^ 2) * Y) ≠ 0 := by
    simpa using hs
  have hdiv := hn.div hd hden
  norm_num at hdiv
  convert hdiv using 1
  · rfl
  · rw [Real.sq_sqrt hXY.le]
    field_simp
    rw [Real.sq_sqrt hXY.le]
    ring

theorem hasDerivAt_ySlice {X Y C xi eta k : ℝ} (hX : 0 < X) (hY : 0 < Y) :
    HasDerivAt (ySlice X Y C xi eta k)
      ((xi * Y - C * eta) / (Y * Real.sqrt (X * Y))) 0 := by
  have h := hasDerivAt_xSlice (X := Y) (Y := X) (C := C)
    (xi := eta) (eta := xi) (k := k) hY hX
  convert h using 1
  · funext t
    simp only [xSlice, ySlice]
    congr 2
    ring
  · rw [mul_comm X Y]

/-- PCC along an `x`-coordinate perturbation is exactly `xSlice`. -/
theorem pearson_shiftX_eq_xSlice (s : RawMoments) (p : Point) (t : ℝ)
    (hn : s.n ≠ 0) :
    RawMoments.pearson (RawMoments.shiftX s p t) =
      xSlice (RawMoments.qx s) (RawMoments.qy s) (RawMoments.qxy s)
        (p.1 - RawMoments.meanX s) (p.2 - RawMoments.meanY s)
        (1 - 1 / s.n) t := by
  simp only [RawMoments.pearson, xSlice]
  rw [RawMoments.qx_shiftX s p t hn, RawMoments.qy_shiftX,
    RawMoments.qxy_shiftX s p t hn]

/-- PCC along a `y`-coordinate perturbation is exactly `ySlice`. -/
theorem pearson_shiftY_eq_ySlice (s : RawMoments) (p : Point) (t : ℝ)
    (hn : s.n ≠ 0) :
    RawMoments.pearson (RawMoments.shiftY s p t) =
      ySlice (RawMoments.qx s) (RawMoments.qy s) (RawMoments.qxy s)
        (p.1 - RawMoments.meanX s) (p.2 - RawMoments.meanY s)
        (1 - 1 / s.n) t := by
  simp only [RawMoments.pearson, ySlice]
  rw [RawMoments.qx_shiftY, RawMoments.qy_shiftY s p t hn,
    RawMoments.qxy_shiftY s p t hn]

/-- A record is a local extremum in both unconstrained coordinate slices.  A
global batch endpoint supplies the relevant component(s) of this condition
whenever the record is not pinned at the corresponding box boundary. -/
def IsSliceExtremum (s : RawMoments) (p : Point) : Prop :=
  IsLocalExtr (fun t => RawMoments.pearson (RawMoments.shiftX s p t)) 0 ∧
  IsLocalExtr (fun t => RawMoments.pearson (RawMoments.shiftY s p t)) 0

theorem horizontal_stationarity_of_slice_extremum
    (s : RawMoments) (p : Point) (hn : s.n ≠ 0)
    (hX : 0 < RawMoments.qx s) (hY : 0 < RawMoments.qy s)
    (hlocal : IsLocalExtr
      (fun t => RawMoments.pearson (RawMoments.shiftX s p t)) 0) :
    p.2 - RawMoments.meanY s =
      (RawMoments.qxy s / RawMoments.qx s) *
        (p.1 - RawMoments.meanX s) := by
  have hderiv := hasDerivAt_xSlice
    (X := RawMoments.qx s) (Y := RawMoments.qy s)
    (C := RawMoments.qxy s)
    (xi := p.1 - RawMoments.meanX s)
    (eta := p.2 - RawMoments.meanY s)
    (k := 1 - 1 / s.n) hX hY
  have heqfun :
      (fun t => RawMoments.pearson (RawMoments.shiftX s p t)) =
      xSlice (RawMoments.qx s) (RawMoments.qy s) (RawMoments.qxy s)
        (p.1 - RawMoments.meanX s) (p.2 - RawMoments.meanY s)
        (1 - 1 / s.n) := by
    funext t
    exact pearson_shiftX_eq_xSlice s p t hn
  rw [heqfun] at hlocal
  have hz := hlocal.deriv_eq_zero
  rw [hderiv.deriv] at hz
  have hsqrt : Real.sqrt (RawMoments.qx s * RawMoments.qy s) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 (mul_pos hX hY))
  field_simp [hX.ne', hsqrt] at hz ⊢
  nlinarith

theorem vertical_stationarity_of_slice_extremum
    (s : RawMoments) (p : Point) (hn : s.n ≠ 0)
    (hX : 0 < RawMoments.qx s) (hY : 0 < RawMoments.qy s)
    (hlocal : IsLocalExtr
      (fun t => RawMoments.pearson (RawMoments.shiftY s p t)) 0) :
    p.1 - RawMoments.meanX s =
      (RawMoments.qxy s / RawMoments.qy s) *
        (p.2 - RawMoments.meanY s) := by
  have hderiv := hasDerivAt_ySlice
    (X := RawMoments.qx s) (Y := RawMoments.qy s)
    (C := RawMoments.qxy s)
    (xi := p.1 - RawMoments.meanX s)
    (eta := p.2 - RawMoments.meanY s)
    (k := 1 - 1 / s.n) hX hY
  have heqfun :
      (fun t => RawMoments.pearson (RawMoments.shiftY s p t)) =
      ySlice (RawMoments.qx s) (RawMoments.qy s) (RawMoments.qxy s)
        (p.1 - RawMoments.meanX s) (p.2 - RawMoments.meanY s)
        (1 - 1 / s.n) := by
    funext t
    exact pearson_shiftY_eq_ySlice s p t hn
  rw [heqfun] at hlocal
  have hz := hlocal.deriv_eq_zero
  rw [hderiv.deriv] at hz
  have hsqrt : Real.sqrt (RawMoments.qx s * RawMoments.qy s) ≠ 0 :=
    ne_of_gt (Real.sqrt_pos.2 (mul_pos hX hY))
  field_simp [hY.ne', hsqrt] at hz ⊢
  nlinarith

/-- Two first-order equations have the unique common solution at the total
mean whenever the total correlation is strictly between `-1` and `1`. -/
theorem center_of_both_stationary
    {X Y C xi eta : ℝ} (hX : 0 < X) (hY : 0 < Y)
    (hstrict : C ^ 2 < X * Y)
    (hx : eta = (C / X) * xi) (hy : xi = (C / Y) * eta) :
    xi = 0 ∧ eta = 0 := by
  field_simp [hX.ne'] at hx
  field_simp [hY.ne'] at hy
  have hgap : 0 < X * Y - C ^ 2 := by linarith
  have heta : eta * (X * Y - C ^ 2) = 0 := by
    calc
      eta * (X * Y - C ^ 2) = (eta * X) * Y - C * (C * eta) := by ring
      _ = (C * xi) * Y - C * (xi * Y) := by rw [hx, hy]
      _ = 0 := by ring
  have heta0 : eta = 0 := (mul_eq_zero.mp heta).resolve_right hgap.ne'
  have hxi0 : xi = 0 := by
    rw [heta0, mul_zero] at hy
    exact (mul_eq_zero.mp hy).resolve_right hY.ne'
  exact ⟨hxi0, heta0⟩

/-- The common candidate geometry determined by the total sufficient
statistics of a dataset. -/
def localizationGeometry (B : Box) (s : RawMoments) : LocalizationGeometry :=
  { box := B
    meanX := RawMoments.meanX s
    meanY := RawMoments.meanY s
    slopeX := RawMoments.qxy s / RawMoments.qx s
    slopeY := RawMoments.qxy s / RawMoments.qy s }

/-- Local extremality is needed only in a coordinate which is not pinned to a
box boundary. -/
def HasFreeSliceExtrema (B : Box) (s : RawMoments) (p : Point) : Prop :=
  (p.1 ≠ B.lx ∧ p.1 ≠ B.ux →
    IsLocalExtr (fun t => RawMoments.pearson (RawMoments.shiftX s p t)) 0) ∧
  (p.2 ≠ B.ly ∧ p.2 ≠ B.uy →
    IsLocalExtr (fun t => RawMoments.pearson (RawMoments.shiftY s p t)) 0)

/-- First-order coordinate-slice optimality places a record in the common
nine-candidate set. -/
theorem isLocalized_of_free_slice_extrema
    (B : Box) (s : RawMoments) (p : Point)
    (hn : s.n ≠ 0) (hX : 0 < RawMoments.qx s) (hY : 0 < RawMoments.qy s)
    (hstrict : RawMoments.qxy s ^ 2 < RawMoments.qx s * RawMoments.qy s)
    (hfree : HasFreeSliceExtrema B s p) :
    (localizationGeometry B s).IsLocalized p := by
  by_cases hx : p.1 = B.lx ∨ p.1 = B.ux
  · by_cases hy : p.2 = B.ly ∨ p.2 = B.uy
    · exact Or.inl ⟨hx, hy⟩
    · right; right; left
      refine ⟨hx, ?_⟩
      exact vertical_stationarity_of_slice_extremum s p hn hX hY
        (hfree.2 ⟨fun h => hy (Or.inl h), fun h => hy (Or.inr h)⟩)
  · by_cases hy : p.2 = B.ly ∨ p.2 = B.uy
    · right; left
      refine ⟨hy, ?_⟩
      exact horizontal_stationarity_of_slice_extremum s p hn hX hY
        (hfree.1 ⟨fun h => hx (Or.inl h), fun h => hx (Or.inr h)⟩)
    · right; right; right
      have hxs := horizontal_stationarity_of_slice_extremum s p hn hX hY
        (hfree.1 ⟨fun h => hx (Or.inl h), fun h => hx (Or.inr h)⟩)
      have hys := vertical_stationarity_of_slice_extremum s p hn hX hY
        (hfree.2 ⟨fun h => hy (Or.inl h), fun h => hy (Or.inr h)⟩)
      obtain ⟨hxi, heta⟩ := center_of_both_stationary hX hY hstrict hxs hys
      apply Prod.ext
      · change p.1 = RawMoments.meanX s
        linarith
      · change p.2 = RawMoments.meanY s
        linarith

/-- Normalized quadratic change at the common interior mean.  The two
diagonal directions have opposite signs whenever the correlation is strict,
which is the algebraic kernel of the paper's mean-saddle exclusion. -/
def meanSaddleForm (r a b : ℝ) : ℝ := 2 * a * b - r * (a ^ 2 + b ^ 2)

theorem meanSaddleForm_pos_diag {r e : ℝ} (hr : r < 1) (he : e ≠ 0) :
    0 < meanSaddleForm r e e := by
  unfold meanSaddleForm
  nlinarith [sq_pos_of_ne_zero he]

theorem meanSaddleForm_neg_antidiag {r e : ℝ} (hr : -1 < r) (he : e ≠ 0) :
    meanSaddleForm r e (-e) < 0 := by
  unfold meanSaddleForm
  nlinarith [sq_pos_of_ne_zero he]

end
end DistanceToInstability
