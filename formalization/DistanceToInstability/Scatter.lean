import DistanceToInstability.Basic

/-!
# Multivariate total-scatter kernels

This module certifies the algebra used by the two-dimensional projected-convex
certificate.  Total scatter is the trace of the centered covariance numerator,
so it is the sum of the two coordinate scatters already present in
`RawMoments`.  The results are dimension-two representatives of the same
coordinatewise identity in arbitrary fixed dimension.
-/

namespace DistanceToInstability

noncomputable section

namespace RawMoments

/-- Trace of the unnormalized centered covariance matrix. -/
def traceScatter (s : RawMoments) : ℝ := qx s + qy s

/-- A batch of total mass `q` concentrated at one bivariate point. -/
def atomicBatch (q x y : ℝ) : RawMoments :=
  { n := q
    sx := q * x
    sy := q * y
    sxx := q * x ^ 2
    syy := q * y ^ 2
    sxy := q * x * y }

@[simp] theorem atomicBatch_n (q x y : ℝ) : (atomicBatch q x y).n = q := rfl

theorem meanX_atomicBatch (q x y : ℝ) (hq : q ≠ 0) :
    meanX (atomicBatch q x y) = x := by
  simp only [meanX, atomicBatch]
  field_simp

theorem meanY_atomicBatch (q x y : ℝ) (hq : q ≠ 0) :
    meanY (atomicBatch q x y) = y := by
  simp only [meanY, atomicBatch]
  field_simp

theorem qx_atomicBatch (q x y : ℝ) (_hq : q ≠ 0) :
    qx (atomicBatch q x y) = 0 := by
  simp only [qx, atomicBatch]
  field_simp
  ring

theorem qy_atomicBatch (q x y : ℝ) (_hq : q ≠ 0) :
    qy (atomicBatch q x y) = 0 := by
  simp only [qy, atomicBatch]
  field_simp
  ring

/-- Coordinatewise Welford merge gives the trace-scatter merge identity. -/
theorem traceScatter_add (a b : RawMoments) (ha : a.n ≠ 0) (hb : b.n ≠ 0)
    (hab : a.n + b.n ≠ 0) :
    traceScatter (a + b) = traceScatter a + traceScatter b +
      (a.n * b.n / (a.n + b.n)) *
        ((meanX b - meanX a) ^ 2 + (meanY b - meanY a) ^ 2) := by
  rw [traceScatter, traceScatter, traceScatter, qx_add a b ha hb hab,
    qy_add a b ha hb hab]
  ring

/-- Adding any positive-mass batch at the retained mean preserves total scatter.
This is the exact lower-endpoint construction used by the certificate. -/
theorem traceScatter_add_atomicBatch_at_mean (a : RawMoments) (q : ℝ)
    (ha : a.n ≠ 0) (hq : q ≠ 0) (hsum : a.n + q ≠ 0) :
    traceScatter
        (a + atomicBatch q (meanX a) (meanY a)) =
      traceScatter a := by
  rw [traceScatter_add a (atomicBatch q (meanX a) (meanY a)) ha hq hsum]
  have htrace : traceScatter (atomicBatch q (meanX a) (meanY a)) = 0 := by
    simp only [traceScatter, qx_atomicBatch _ _ _ hq, qy_atomicBatch _ _ _ hq]
    ring
  rw [htrace]
  rw [meanX_atomicBatch _ _ _ hq, meanY_atomicBatch _ _ _ hq]
  simp

end RawMoments

end

end DistanceToInstability
