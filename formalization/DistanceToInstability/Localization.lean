import DistanceToInstability.Extremizer

/-!
# Shared finite-candidate localization

The difficult two-support exchange is not needed for a uniform finite bound.
At a box-constrained endpoint, the first-order equations place every record on
one of two common regression lines, on a corner, or at the common interior
stationary point.  This file proves the exact finite counting step: those
conditions give at most nine distinct records while preserving the original
integer record multiplicities.
-/

namespace DistanceToInstability

noncomputable section

/-- Geometry shared by all coordinate slices of a batch endpoint. -/
structure LocalizationGeometry where
  box : Box
  meanX : ℝ
  meanY : ℝ
  slopeX : ℝ
  slopeY : ℝ

namespace LocalizationGeometry

def lowerLeft (G : LocalizationGeometry) : Point := (G.box.lx, G.box.ly)
def lowerRight (G : LocalizationGeometry) : Point := (G.box.ux, G.box.ly)
def upperLeft (G : LocalizationGeometry) : Point := (G.box.lx, G.box.uy)
def upperRight (G : LocalizationGeometry) : Point := (G.box.ux, G.box.uy)

/-- The unique possible stationary point on a horizontal edge when the slope
is nonzero.  When it is zero, the localization equation has no edge solution
under the strict-mean hypotheses used below. -/
def horizontal (G : LocalizationGeometry) (y : ℝ) : Point :=
  (G.meanX + (y - G.meanY) / G.slopeX, y)

/-- The unique possible stationary point on a vertical edge when the slope is
nonzero. -/
def vertical (G : LocalizationGeometry) (x : ℝ) : Point :=
  (x, G.meanY + (x - G.meanX) / G.slopeY)

def center (G : LocalizationGeometry) : Point := (G.meanX, G.meanY)

/-- Four corners, four edge-stationary candidates, and the unique common
interior stationary point. -/
def candidateList (G : LocalizationGeometry) : List Point :=
  [ G.lowerLeft, G.lowerRight, G.upperLeft, G.upperRight,
    G.horizontal G.box.ly, G.horizontal G.box.uy,
    G.vertical G.box.lx, G.vertical G.box.ux,
    G.center ]

noncomputable def candidateFinset (G : LocalizationGeometry) : Finset Point := by
  classical
  exact G.candidateList.toFinset

theorem card_candidateFinset_le_nine (G : LocalizationGeometry) :
    G.candidateFinset.card ≤ 9 := by
  classical
  calc
    G.candidateFinset.card ≤ G.candidateList.length := List.toFinset_card_le _
    _ = 9 := by rfl

def IsCorner (G : LocalizationGeometry) (p : Point) : Prop :=
  (p.1 = G.box.lx ∨ p.1 = G.box.ux) ∧
  (p.2 = G.box.ly ∨ p.2 = G.box.uy)

def IsHorizontalStationary (G : LocalizationGeometry) (p : Point) : Prop :=
  (p.2 = G.box.ly ∨ p.2 = G.box.uy) ∧
  p.2 - G.meanY = G.slopeX * (p.1 - G.meanX)

def IsVerticalStationary (G : LocalizationGeometry) (p : Point) : Prop :=
  (p.1 = G.box.lx ∨ p.1 = G.box.ux) ∧
  p.1 - G.meanX = G.slopeY * (p.2 - G.meanY)

/-- The first-order alternatives for one record of a joint endpoint. -/
def IsLocalized (G : LocalizationGeometry) (p : Point) : Prop :=
  G.IsCorner p ∨ G.IsHorizontalStationary p ∨
    G.IsVerticalStationary p ∨ p = G.center

theorem horizontal_eq (G : LocalizationGeometry) (p : Point)
    (hmean : G.box.ly < G.meanY ∧ G.meanY < G.box.uy)
    (hedge : p.2 = G.box.ly ∨ p.2 = G.box.uy)
    (hline : p.2 - G.meanY = G.slopeX * (p.1 - G.meanX)) :
    p = G.horizontal G.box.ly ∨ p = G.horizontal G.box.uy := by
  rcases hedge with hy | hy
  · left
    by_cases hs : G.slopeX = 0
    · rw [hs, zero_mul] at hline
      have : p.2 = G.meanY := by linarith
      linarith [hmean.1]
    · apply Prod.ext
      · simp only [horizontal]
        rw [hy] at hline
        field_simp
        nlinarith
      · simpa [horizontal] using hy
  · right
    by_cases hs : G.slopeX = 0
    · rw [hs, zero_mul] at hline
      have : p.2 = G.meanY := by linarith
      linarith [hmean.2]
    · apply Prod.ext
      · simp only [horizontal]
        rw [hy] at hline
        field_simp
        nlinarith
      · simpa [horizontal] using hy

theorem vertical_eq (G : LocalizationGeometry) (p : Point)
    (hmean : G.box.lx < G.meanX ∧ G.meanX < G.box.ux)
    (hedge : p.1 = G.box.lx ∨ p.1 = G.box.ux)
    (hline : p.1 - G.meanX = G.slopeY * (p.2 - G.meanY)) :
    p = G.vertical G.box.lx ∨ p = G.vertical G.box.ux := by
  rcases hedge with hx | hx
  · left
    by_cases hs : G.slopeY = 0
    · rw [hs, zero_mul] at hline
      have : p.1 = G.meanX := by linarith
      linarith [hmean.1]
    · apply Prod.ext
      · simpa [vertical] using hx
      · simp only [vertical]
        rw [hx] at hline
        field_simp
        nlinarith
  · right
    by_cases hs : G.slopeY = 0
    · rw [hs, zero_mul] at hline
      have : p.1 = G.meanX := by linarith
      linarith [hmean.2]
    · apply Prod.ext
      · simpa [vertical] using hx
      · simp only [vertical]
        rw [hx] at hline
        field_simp
        nlinarith

theorem mem_candidateFinset_of_localized (G : LocalizationGeometry) (p : Point)
    (hmx : G.box.lx < G.meanX ∧ G.meanX < G.box.ux)
    (hmy : G.box.ly < G.meanY ∧ G.meanY < G.box.uy)
    (hp : G.IsLocalized p) : p ∈ G.candidateFinset := by
  classical
  rw [candidateFinset, List.mem_toFinset]
  rcases hp with hcorner | hhoriz | hvert | hcenter
  · rcases hcorner with ⟨hx, hy⟩
    rcases hx with hx | hx <;> rcases hy with hy | hy
    · have hp : p = G.lowerLeft := by
        apply Prod.ext <;> simp [lowerLeft, hx, hy]
      simp [candidateList, hp]
    · have hp : p = G.upperLeft := by
        apply Prod.ext <;> simp [upperLeft, hx, hy]
      simp [candidateList, hp]
    · have hp : p = G.lowerRight := by
        apply Prod.ext <;> simp [lowerRight, hx, hy]
      simp [candidateList, hp]
    · have hp : p = G.upperRight := by
        apply Prod.ext <;> simp [upperRight, hx, hy]
      simp [candidateList, hp]
  · obtain hp | hp := G.horizontal_eq p hmy hhoriz.1 hhoriz.2
    · simp [candidateList, hp]
    · simp [candidateList, hp]
  · obtain hp | hp := G.vertical_eq p hmx hvert.1 hvert.2
    · simp [candidateList, hp]
    · simp [candidateList, hp]
  · simp [candidateList, hcenter]

/-- Shared first-order localization bounds the exact equal-weight batch by nine
distinct records.  Multiplicities remain integers because no reweighting is
performed. -/
theorem card_batchSupport_le_nine_of_localized
    (G : LocalizationGeometry) {q : ℕ} (B : Dataset q)
    (hmx : G.box.lx < G.meanX ∧ G.meanX < G.box.ux)
    (hmy : G.box.ly < G.meanY ∧ G.meanY < G.box.uy)
    (hlocal : ∀ i, G.IsLocalized (B i)) :
    (batchSupport B).card ≤ 9 := by
  classical
  apply (Finset.card_le_card (t := G.candidateFinset) ?_).trans
  · exact G.card_candidateFinset_le_nine
  · intro p hp
    rw [mem_batchSupport] at hp
    obtain ⟨i, rfl⟩ := hp
    exact G.mem_candidateFinset_of_localized (B i) hmx hmy (hlocal i)

end LocalizationGeometry
end
end DistanceToInstability
