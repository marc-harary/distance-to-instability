import DistanceToInstability.FirstOrder

/-!
# Preliminary nine-candidate endpoint localization

This file connects global box-constrained batch extrema to the first-order
localization theorem.  The result retains equal record weights and therefore
gives integer multiplicities summing to the batch size.
-/

namespace DistanceToInstability

noncomputable section

open scoped BigOperators Topology

/-- Shift the first coordinate of record `i` by `t`. -/
def shiftBatchX {q : ℕ} (B : Dataset q) (i : Fin q) (t : ℝ) : Dataset q :=
  Function.update B i ((B i).1 + t, (B i).2)

/-- Shift the second coordinate of record `i` by `t`. -/
def shiftBatchY {q : ℕ} (B : Dataset q) (i : Fin q) (t : ℝ) : Dataset q :=
  Function.update B i ((B i).1, (B i).2 + t)

theorem sum_update_eq {α : Type} [Fintype α] [DecidableEq α]
    (f : α → ℝ) (i : α) (b : ℝ) :
    (∑ j, Function.update f i b j) = (∑ j, f j) - f i + b := by
  rw [Finset.sum_update_of_mem (Finset.mem_univ i)]
  have horig : (∑ j, f j) = f i + ∑ j ∈ Finset.univ \ {i}, f j := by
    have h := Finset.sum_erase_add Finset.univ f (Finset.mem_univ i)
    simpa only [Finset.sdiff_singleton_eq_erase, add_comm] using h.symm
  rw [horig]
  ring

theorem stats_shiftBatchX {q : ℕ} (B : Dataset q) (i : Fin q) (t : ℝ) :
    stats (shiftBatchX B i t) = RawMoments.shiftX (stats B) (B i) t := by
  classical
  simp only [stats, RawMoments.shiftX]
  congr 1
  · have hfun : (fun j => (shiftBatchX B i t j).1) =
        Function.update (fun j => (B j).1) i ((B i).1 + t) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchX, hji]
    rw [hfun, sum_update_eq]
    ring
  · have hfun : (fun j => (shiftBatchX B i t j).2) = (fun j => (B j).2) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchX, hji]
    rw [hfun]
  · have hfun : (fun j => (shiftBatchX B i t j).1 ^ 2) =
        Function.update (fun j => (B j).1 ^ 2) i (((B i).1 + t) ^ 2) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchX, hji]
    rw [hfun, sum_update_eq]
    ring
  · have hfun : (fun j => (shiftBatchX B i t j).2 ^ 2) =
        (fun j => (B j).2 ^ 2) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchX, hji]
    rw [hfun]
  · have hfun : (fun j => (shiftBatchX B i t j).1 * (shiftBatchX B i t j).2) =
        Function.update (fun j => (B j).1 * (B j).2) i
          (((B i).1 + t) * (B i).2) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchX, hji]
    rw [hfun, sum_update_eq]
    ring

theorem stats_shiftBatchY {q : ℕ} (B : Dataset q) (i : Fin q) (t : ℝ) :
    stats (shiftBatchY B i t) = RawMoments.shiftY (stats B) (B i) t := by
  classical
  simp only [stats, RawMoments.shiftY]
  congr 1
  · have hfun : (fun j => (shiftBatchY B i t j).1) = (fun j => (B j).1) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchY, hji]
    rw [hfun]
  · have hfun : (fun j => (shiftBatchY B i t j).2) =
        Function.update (fun j => (B j).2) i ((B i).2 + t) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchY, hji]
    rw [hfun, sum_update_eq]
    ring
  · have hfun : (fun j => (shiftBatchY B i t j).1 ^ 2) =
        (fun j => (B j).1 ^ 2) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchY, hji]
    rw [hfun]
  · have hfun : (fun j => (shiftBatchY B i t j).2 ^ 2) =
        Function.update (fun j => (B j).2 ^ 2) i (((B i).2 + t) ^ 2) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchY, hji]
    rw [hfun, sum_update_eq]
    ring
  · have hfun : (fun j => (shiftBatchY B i t j).1 * (shiftBatchY B i t j).2) =
        Function.update (fun j => (B j).1 * (B j).2) i
          ((B i).1 * ((B i).2 + t)) := by
      funext j
      by_cases hji : j = i <;> simp [shiftBatchY, hji]
    rw [hfun, sum_update_eq]
    ring

theorem totalStats_shiftBatchX (A : RawMoments) {q : ℕ}
    (B : Dataset q) (i : Fin q) (t : ℝ) :
    A + stats (shiftBatchX B i t) =
      RawMoments.shiftX (A + stats B) (B i) t := by
  rw [stats_shiftBatchX]
  apply RawMoments.ext <;>
    simp [RawMoments.shiftX] <;> ring

theorem totalStats_shiftBatchY (A : RawMoments) {q : ℕ}
    (B : Dataset q) (i : Fin q) (t : ℝ) :
    A + stats (shiftBatchY B i t) =
      RawMoments.shiftY (A + stats B) (B i) t := by
  rw [stats_shiftBatchY]
  apply RawMoments.ext <;>
    simp [RawMoments.shiftY] <;> ring

def totalStats (A : RawMoments) {q : ℕ} (B : Dataset q) : RawMoments :=
  A + stats B

theorem totalStats_shiftBatchX_eq (A : RawMoments) {q : ℕ}
    (B : Dataset q) (i : Fin q) (t : ℝ) :
    totalStats A (shiftBatchX B i t) =
      RawMoments.shiftX (totalStats A B) (B i) t := by
  unfold totalStats
  exact totalStats_shiftBatchX A B i t

theorem totalStats_shiftBatchY_eq (A : RawMoments) {q : ℕ}
    (B : Dataset q) (i : Fin q) (t : ℝ) :
    totalStats A (shiftBatchY B i t) =
      RawMoments.shiftY (totalStats A B) (B i) t := by
  unfold totalStats
  exact totalStats_shiftBatchY A B i t

/-- A global upper endpoint of the bounded `q`-record addition problem. -/
def IsUpperAdditionEndpoint (F : Box) (A : RawMoments) {q : ℕ}
    (B : Dataset q) : Prop :=
  InBox F B ∧ ∀ C : Dataset q, InBox F C →
    RawMoments.pearson (totalStats A C) ≤ RawMoments.pearson (totalStats A B)

/-- A global lower endpoint of the bounded `q`-record addition problem. -/
def IsLowerAdditionEndpoint (F : Box) (A : RawMoments) {q : ℕ}
    (B : Dataset q) : Prop :=
  InBox F B ∧ ∀ C : Dataset q, InBox F C →
    RawMoments.pearson (totalStats A B) ≤ RawMoments.pearson (totalStats A C)

def IsAdditionEndpoint (F : Box) (A : RawMoments) {q : ℕ}
    (B : Dataset q) : Prop :=
  IsUpperAdditionEndpoint F A B ∨ IsLowerAdditionEndpoint F A B

theorem inBox_shiftBatchX (F : Box) {q : ℕ} (B : Dataset q) (i : Fin q) (t : ℝ)
    (hB : InBox F B) (hl : F.lx ≤ (B i).1 + t) (hu : (B i).1 + t ≤ F.ux) :
    InBox F (shiftBatchX B i t) := by
  intro j
  by_cases hji : j = i
  · subst j
    have hi := hB i
    simpa only [Box.Contains, shiftBatchX, Function.update_self, Prod.fst, Prod.snd] using
      (show F.lx ≤ (B i).1 + t ∧ (B i).1 + t ≤ F.ux ∧
        F.ly ≤ (B i).2 ∧ (B i).2 ≤ F.uy from
        ⟨hl, hu, hi.2.2.1, hi.2.2.2⟩)
  · simpa [shiftBatchX, hji] using hB j

theorem inBox_shiftBatchY (F : Box) {q : ℕ} (B : Dataset q) (i : Fin q) (t : ℝ)
    (hB : InBox F B) (hl : F.ly ≤ (B i).2 + t) (hu : (B i).2 + t ≤ F.uy) :
    InBox F (shiftBatchY B i t) := by
  intro j
  by_cases hji : j = i
  · subst j
    have hi := hB i
    simpa only [Box.Contains, shiftBatchY, Function.update_self, Prod.fst, Prod.snd] using
      (show F.lx ≤ (B i).1 ∧ (B i).1 ≤ F.ux ∧
        F.ly ≤ (B i).2 + t ∧ (B i).2 + t ≤ F.uy from
        ⟨hi.1, hi.2.1, hl, hu⟩)
  · simpa [shiftBatchY, hji] using hB j

theorem hasFreeSliceExtrema_of_upper
    (F : Box) (A : RawMoments) {q : ℕ} (B : Dataset q)
    (hupper : IsUpperAdditionEndpoint F A B) (i : Fin q) :
    HasFreeSliceExtrema F (totalStats A B) (B i) := by
  constructor
  · intro hx
    right
    have hi := hupper.1 i
    have hxl : F.lx < (B i).1 := lt_of_le_of_ne hi.1 (Ne.symm hx.1)
    have hxu : (B i).1 < F.ux := lt_of_le_of_ne hi.2.1 hx.2
    filter_upwards [Ioo_mem_nhds (show F.lx - (B i).1 < 0 by linarith)
      (show 0 < F.ux - (B i).1 by linarith)] with t ht
    have hBt : InBox F (shiftBatchX B i t) :=
      inBox_shiftBatchX F B i t hupper.1 (by linarith [ht.1]) (by linarith [ht.2])
    have hval := hupper.2 (shiftBatchX B i t) hBt
    rw [totalStats_shiftBatchX_eq] at hval
    have hzero : RawMoments.shiftX (totalStats A B) (B i) 0 = totalStats A B := by
      apply RawMoments.ext <;> simp [RawMoments.shiftX]
    rw [hzero]
    exact hval
  · intro hy
    right
    have hi := hupper.1 i
    have hyl : F.ly < (B i).2 := lt_of_le_of_ne hi.2.2.1 (Ne.symm hy.1)
    have hyu : (B i).2 < F.uy := lt_of_le_of_ne hi.2.2.2 hy.2
    filter_upwards [Ioo_mem_nhds (show F.ly - (B i).2 < 0 by linarith)
      (show 0 < F.uy - (B i).2 by linarith)] with t ht
    have hBt : InBox F (shiftBatchY B i t) :=
      inBox_shiftBatchY F B i t hupper.1 (by linarith [ht.1]) (by linarith [ht.2])
    have hval := hupper.2 (shiftBatchY B i t) hBt
    rw [totalStats_shiftBatchY_eq] at hval
    have hzero : RawMoments.shiftY (totalStats A B) (B i) 0 = totalStats A B := by
      apply RawMoments.ext <;> simp [RawMoments.shiftY]
    rw [hzero]
    exact hval

theorem hasFreeSliceExtrema_of_lower
    (F : Box) (A : RawMoments) {q : ℕ} (B : Dataset q)
    (hlower : IsLowerAdditionEndpoint F A B) (i : Fin q) :
    HasFreeSliceExtrema F (totalStats A B) (B i) := by
  constructor
  · intro hx
    left
    have hi := hlower.1 i
    have hxl : F.lx < (B i).1 := lt_of_le_of_ne hi.1 (Ne.symm hx.1)
    have hxu : (B i).1 < F.ux := lt_of_le_of_ne hi.2.1 hx.2
    filter_upwards [Ioo_mem_nhds (show F.lx - (B i).1 < 0 by linarith)
      (show 0 < F.ux - (B i).1 by linarith)] with t ht
    have hBt : InBox F (shiftBatchX B i t) :=
      inBox_shiftBatchX F B i t hlower.1 (by linarith [ht.1]) (by linarith [ht.2])
    have hval := hlower.2 (shiftBatchX B i t) hBt
    rw [totalStats_shiftBatchX_eq] at hval
    have hzero : RawMoments.shiftX (totalStats A B) (B i) 0 = totalStats A B := by
      apply RawMoments.ext <;> simp [RawMoments.shiftX]
    rw [hzero]
    exact hval
  · intro hy
    left
    have hi := hlower.1 i
    have hyl : F.ly < (B i).2 := lt_of_le_of_ne hi.2.2.1 (Ne.symm hy.1)
    have hyu : (B i).2 < F.uy := lt_of_le_of_ne hi.2.2.2 hy.2
    filter_upwards [Ioo_mem_nhds (show F.ly - (B i).2 < 0 by linarith)
      (show 0 < F.uy - (B i).2 by linarith)] with t ht
    have hBt : InBox F (shiftBatchY B i t) :=
      inBox_shiftBatchY F B i t hlower.1 (by linarith [ht.1]) (by linarith [ht.2])
    have hval := hlower.2 (shiftBatchY B i t) hBt
    rw [totalStats_shiftBatchY_eq] at hval
    have hzero : RawMoments.shiftY (totalStats A B) (B i) 0 = totalStats A B := by
      apply RawMoments.ext <;> simp [RawMoments.shiftY]
    rw [hzero]
    exact hval

theorem hasFreeSliceExtrema_of_endpoint
    (F : Box) (A : RawMoments) {q : ℕ} (B : Dataset q)
    (hend : IsAdditionEndpoint F A B) (i : Fin q) :
    HasFreeSliceExtrema F (totalStats A B) (B i) := by
  rcases hend with hupper | hlower
  · exact hasFreeSliceExtrema_of_upper F A B hupper i
  · exact hasFreeSliceExtrema_of_lower F A B hlower i

/-- Exact finite-support theorem for every non-perfect-correlation addition
endpoint.  The strict-mean hypotheses follow from a nondegenerate original
dataset contained in a nontrivial box; they are displayed explicitly here so
the analytic and finite-counting obligations remain transparent. -/
theorem card_batchSupport_le_nine_of_endpoint
    (F : Box) (A : RawMoments) {q : ℕ} (B : Dataset q)
    (hend : IsAdditionEndpoint F A B)
    (hn : (totalStats A B).n ≠ 0)
    (hX : 0 < RawMoments.qx (totalStats A B))
    (hY : 0 < RawMoments.qy (totalStats A B))
    (hstrict : RawMoments.qxy (totalStats A B) ^ 2 <
      RawMoments.qx (totalStats A B) * RawMoments.qy (totalStats A B))
    (hmx : F.lx < RawMoments.meanX (totalStats A B) ∧
      RawMoments.meanX (totalStats A B) < F.ux)
    (hmy : F.ly < RawMoments.meanY (totalStats A B) ∧
      RawMoments.meanY (totalStats A B) < F.uy) :
    (batchSupport B).card ≤ 9 := by
  let G := localizationGeometry F (totalStats A B)
  apply LocalizationGeometry.card_batchSupport_le_nine_of_localized G B
  · simpa [G, localizationGeometry] using hmx
  · simpa [G, localizationGeometry] using hmy
  · intro i
    apply isLocalized_of_free_slice_extrema F (totalStats A B) (B i)
      hn hX hY hstrict
    exact hasFreeSliceExtrema_of_endpoint F A B hend i

end
end DistanceToInstability
