import DistanceToInstability.Attainability

/-!
# Finite two-atomic batches

This file formalizes the discrete part of the two-atomic addition theorem.  A
batch with multiplicities `a` and `q-a` is represented explicitly, and its
five sufficient statistics are proved to equal `RawMoments.twoAtomic`.  Thus
the integer mixing weight in the paper is a theorem about an actual batch,
not merely a real-valued moment ansatz.
-/

namespace DistanceToInstability

noncomputable section

open scoped BigOperators

/-- A batch containing `a` copies of `u` followed by `q-a` copies of `v`. -/
def twoAtomicBatch (q a : ℕ) (u v : Point) : Dataset q :=
  fun i => if (i : ℕ) < a then u else v

/-- Sum a function which takes one value on the first `a` indices and another
value on the remaining `q-a` indices. -/
theorem sum_twoValues (q a : ℕ) (ha : a ≤ q) (x y : ℝ) :
    (∑ i : Fin q, if (i : ℕ) < a then x else y) =
      (a : ℝ) * x + (q - a : ℕ) * y := by
  trans Finset.sum (Finset.range q) (fun i => if i < a then x else y)
  · exact Fin.sum_univ_eq_sum_range (fun i => if i < a then x else y) q
  rw [Finset.sum_ite]
  simp only [Finset.sum_const, nsmul_eq_mul]
  have h₁ : (Finset.filter (fun i => i < a) (Finset.range q)).card = a := by
    have heq : Finset.filter (fun i => i < a) (Finset.range q) = Finset.range a := by
      ext i
      simp
      omega
    rw [heq]
    simp
  have h₂ : (Finset.filter (fun i => ¬i < a) (Finset.range q)).card = q - a := by
    rw [← Nat.add_left_cancel_iff]
    rw [Finset.card_filter_add_card_filter_not]
    simp [h₁]
    omega
  rw [h₁, h₂]

/-- A function summed over an explicit two-atomic batch is the corresponding
integer-weighted sum of its two values. -/
theorem sum_twoAtomicBatch (q a : ℕ) (ha : a ≤ q) (u v : Point)
    (f : Point → ℝ) :
    (∑ i : Fin q, f (twoAtomicBatch q a u v i)) =
      (a : ℝ) * f u + (q - a : ℕ) * f v := by
  simpa only [twoAtomicBatch, apply_ite] using
    sum_twoValues q a ha (f u) (f v)

/-- The sufficient statistics of the explicit finite batch agree exactly with
the two-atomic raw-moment formula. -/
theorem stats_twoAtomicBatch (q a : ℕ) (ha : a ≤ q) (u v : Point) :
    stats (twoAtomicBatch q a u v) =
      RawMoments.twoAtomic (a : ℝ) (q : ℝ) u v := by
  simp only [stats, RawMoments.twoAtomic]
  congr 1
  · simpa [Nat.cast_sub ha] using sum_twoAtomicBatch q a ha u v (fun p => p.1)
  · simpa [Nat.cast_sub ha] using sum_twoAtomicBatch q a ha u v (fun p => p.2)
  · simpa [Nat.cast_sub ha] using sum_twoAtomicBatch q a ha u v (fun p => p.1 ^ 2)
  · simpa [Nat.cast_sub ha] using sum_twoAtomicBatch q a ha u v (fun p => p.2 ^ 2)
  · simpa [Nat.cast_sub ha, mul_assoc] using
      sum_twoAtomicBatch q a ha u v (fun p => p.1 * p.2)

/-- Adding the explicit batch gives the same PCC as adding its two-atomic
moment representation. -/
theorem pearson_add_twoAtomicBatch (A : RawMoments) (q a : ℕ) (ha : a ≤ q)
    (u v : Point) :
    RawMoments.pearson (A + stats (twoAtomicBatch q a u v)) =
      RawMoments.pearson
        (A + RawMoments.twoAtomic (a : ℝ) (q : ℝ) u v) := by
  rw [stats_twoAtomicBatch q a ha]

/-- The range of an explicit two-atomic batch contains at most two points. -/
theorem range_twoAtomicBatch_subset (q a : ℕ) (u v : Point) :
    Set.range (twoAtomicBatch q a u v) ⊆ ({u, v} : Set Point) := by
  rintro p ⟨i, rfl⟩
  simp only [twoAtomicBatch]
  split <;> simp

/-- The finite support of a labeled batch. -/
noncomputable def batchSupport {q : ℕ} (B : Dataset q) : Finset Point := by
  classical
  exact Finset.univ.image B

@[simp] theorem mem_batchSupport {q : ℕ} (B : Dataset q) (p : Point) :
    p ∈ batchSupport B ↔ ∃ i, B i = p := by
  classical
  simp [batchSupport]

/-- The explicit two-atomic batch really has support cardinality at most two. -/
theorem card_batchSupport_twoAtomicBatch_le_two (q a : ℕ) (u v : Point) :
    (batchSupport (twoAtomicBatch q a u v)).card ≤ 2 := by
  classical
  apply (Finset.card_le_card (t := {u, v}) ?_).trans
  · exact Finset.card_le_two
  · intro p hp
    rw [mem_batchSupport] at hp
    obtain ⟨i, rfl⟩ := hp
    simp only [twoAtomicBatch]
    split <;> simp

/-- Sum over a batch known to use only `u` and `v`, with the multiplicity of
`u` computed by a finite filter. -/
theorem sum_of_two_support {q : ℕ} (B : Dataset q) (u v : Point)
    (hcover : ∀ i, B i = u ∨ B i = v) (f : Point → ℝ) :
    let a := (Finset.univ.filter fun i => B i = u).card
    (∑ i, f (B i)) = (a : ℝ) * f u + (q - a : ℕ) * f v := by
  classical
  dsimp only
  let I := Finset.univ.filter fun i => B i = u
  let J := Finset.univ.filter fun i => B i ≠ u
  have hsum : (∑ i, f (B i)) =
      ∑ i, if B i = u then f u else f v := by
    apply Finset.sum_congr rfl
    intro i hi
    rcases hcover i with hui | hvi
    · simp [hui]
    · by_cases hui : B i = u
      · simp [hui]
      · rw [hvi]
        split
        · rename_i hvu
          exfalso
          apply hui
          rw [hvi, hvu]
        · rfl
  have hJ : J.card = q - I.card := by
    dsimp only [I, J]
    have hparts := Finset.card_filter_add_card_filter_not
      (s := (Finset.univ : Finset (Fin q))) (p := fun i => B i = u)
    have hparts' : I.card + J.card = q := by
      dsimp only [I, J]
      simpa using hparts
    apply Nat.eq_sub_of_add_eq
    simpa [Nat.add_comm] using hparts'
  rw [hsum, Finset.sum_ite]
  simp only [Finset.sum_const, nsmul_eq_mul]
  change (I.card : ℝ) * f u + (J.card : ℝ) * f v = _
  rw [hJ]

/-- Every batch whose values are covered by two points has exactly the raw
moments of a two-atomic batch with an integer multiplicity. -/
theorem stats_eq_twoAtomic_of_two_support {q : ℕ} (B : Dataset q) (u v : Point)
    (hcover : ∀ i, B i = u ∨ B i = v) :
    ∃ a : ℕ, a ≤ q ∧
      stats B = RawMoments.twoAtomic (a : ℝ) (q : ℝ) u v := by
  classical
  let a := (Finset.univ.filter fun i => B i = u).card
  have ha : a ≤ q := by
    dsimp only [a]
    calc
      (Finset.univ.filter fun i => B i = u).card ≤ Finset.univ.card :=
        Finset.card_filter_le _ _
      _ = q := by simp
  refine ⟨a, ha, ?_⟩
  simp only [stats, RawMoments.twoAtomic]
  congr 1
  · simpa [a, Nat.cast_sub ha] using sum_of_two_support B u v hcover (fun p => p.1)
  · simpa [a, Nat.cast_sub ha] using sum_of_two_support B u v hcover (fun p => p.2)
  · simpa [a, Nat.cast_sub ha] using
      sum_of_two_support B u v hcover (fun p => p.1 ^ 2)
  · simpa [a, Nat.cast_sub ha] using
      sum_of_two_support B u v hcover (fun p => p.2 ^ 2)
  · simpa [a, Nat.cast_sub ha, mul_assoc] using
      sum_of_two_support B u v hcover (fun p => p.1 * p.2)

/-- A nonempty finite set of cardinality at most two is contained in a pair
whose first member can be prescribed from the set. -/
theorem finset_subset_pair_of_card_le_two {S : Finset Point} {u : Point}
    (hu : u ∈ S) (hcard : S.card ≤ 2) : ∃ v : Point, S ⊆ {u, v} := by
  classical
  have herase : (S.erase u).card ≤ 1 := by
    rw [Finset.card_erase_of_mem hu]
    omega
  obtain ⟨v, hv⟩ := Finset.card_le_one_iff_subset_singleton.mp herase
  refine ⟨v, ?_⟩
  intro p hp
  by_cases hpu : p = u
  · simp [hpu]
  · have hperase : p ∈ S.erase u := Finset.mem_erase.mpr ⟨hpu, hp⟩
    have hpv : p ∈ ({v} : Finset Point) := hv hperase
    simp only [Finset.mem_singleton] at hpv
    simp [hpv]

/-- Cardinality-at-most-two support is equivalent to an actual integer-weight
two-atomic sufficient-statistic representation. -/
theorem stats_eq_twoAtomic_of_support_card_le_two {q : ℕ} (B : Dataset q)
    (hcard : (batchSupport B).card ≤ 2) :
    ∃ a : ℕ, ∃ u v : Point, a ≤ q ∧
      stats B = RawMoments.twoAtomic (a : ℝ) (q : ℝ) u v := by
  classical
  by_cases hq : q = 0
  · subst q
    refine ⟨0, (0, 0), (0, 0), by omega, ?_⟩
    simp [stats, RawMoments.twoAtomic]
  · have hqpos : 0 < q := Nat.pos_of_ne_zero hq
    let i₀ : Fin q := ⟨0, hqpos⟩
    let u := B i₀
    have hu : u ∈ batchSupport B := by
      rw [mem_batchSupport]
      exact ⟨i₀, rfl⟩
    obtain ⟨v, hsub⟩ := finset_subset_pair_of_card_le_two hu hcard
    have hcover : ∀ i, B i = u ∨ B i = v := by
      intro i
      have hi : B i ∈ batchSupport B := by
        rw [mem_batchSupport]
        exact ⟨i, rfl⟩
      have := hsub hi
      simpa using this
    obtain ⟨a, ha, hm⟩ := stats_eq_twoAtomic_of_two_support B u v hcover
    exact ⟨a, u, v, ha, hm⟩

/-- The exact finite-batch conclusion used by the paper's two-atomic
extremizer theorem: once support reduction supplies cardinality at most two,
the PCC is represented by an integer-weight two-atomic moment vector. -/
theorem pearson_add_eq_twoAtomic_of_support_card_le_two
    (A : RawMoments) {q : ℕ} (B : Dataset q)
    (hcard : (batchSupport B).card ≤ 2) :
    ∃ a : ℕ, ∃ u v : Point, a ≤ q ∧
      RawMoments.pearson (A + stats B) =
        RawMoments.pearson
          (A + RawMoments.twoAtomic (a : ℝ) (q : ℝ) u v) := by
  obtain ⟨a, u, v, ha, hm⟩ :=
    stats_eq_twoAtomic_of_support_card_le_two B hcard
  exact ⟨a, u, v, ha, by rw [hm]⟩

/-- Algebraic contradiction at the heart of chord compression (equation (26)
in the draft).  Under the nondegeneracy and strict-correlation hypotheses, the
displayed KKT/second-variation left side is strictly positive and therefore
cannot be nonpositive. -/
theorem chord_three_support_contradiction
    {r s X Y dx dy : ℝ}
    (hr : |r| < 1) (hs0 : 0 < s) (hs1 : s < 1)
    (hX : 0 < X) (hY : 0 < Y) (hdir : dx ≠ 0 ∨ dy ≠ 0)
    (hcertificate :
      (1 - r ^ 2) * s * (1 - s) *
        (dx ^ 2 / X + dy ^ 2 / Y) ≤ 0) : False := by
  have hrange := abs_lt.mp hr
  have hrpos : 0 < 1 - r ^ 2 := by
    nlinarith [sq_nonneg (r - 1), sq_nonneg (r + 1)]
  have hspos : 0 < 1 - s := sub_pos.mpr hs1
  have hsum : 0 < dx ^ 2 / X + dy ^ 2 / Y := by
    rcases hdir with hdx | hdy
    · have hdx2 : 0 < dx ^ 2 := sq_pos_of_ne_zero hdx
      have hxterm : 0 < dx ^ 2 / X := div_pos hdx2 hX
      have hyterm : 0 ≤ dy ^ 2 / Y := div_nonneg (sq_nonneg dy) hY.le
      linarith
    · have hdy2 : 0 < dy ^ 2 := sq_pos_of_ne_zero hdy
      have hyterm : 0 < dy ^ 2 / Y := div_pos hdy2 hY
      have hxterm : 0 ≤ dx ^ 2 / X := div_nonneg (sq_nonneg dx) hX.le
      linarith
  have hpositive :
      0 < (1 - r ^ 2) * s * (1 - s) *
        (dx ^ 2 / X + dy ^ 2 / Y) := by
    exact mul_pos (mul_pos (mul_pos hrpos hs0) hspos) hsum
  exact (not_lt_of_ge hcertificate) hpositive

end
end DistanceToInstability
