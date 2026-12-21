import Mathlib

/-!
# Bayesian completion of an abstaining decision rule

This file formalizes the finite Bayes-risk comparison used in the paper.  If a
selectively correct private mechanism has pointwise larger release probability,
then completing its abstentions with any fixed action has no larger Bayes risk
than completing a dominated mechanism with that same action.
-/

namespace DistanceToInstability

noncomputable section

open scoped BigOperators

/-- Pointwise release dominance lowers the Bayes loss contributed by
abstentions, for arbitrary nonnegative prior weights and completion losses. -/
theorem bayesCompletion_dominates {X : Type*} [Fintype X]
    (weight loss q qstar : X → ℝ)
    (hweight : ∀ x, 0 ≤ weight x) (hloss : ∀ x, 0 ≤ loss x)
    (hq : ∀ x, q x ≤ qstar x) :
    ∑ x, weight x * (1 - qstar x) * loss x ≤
      ∑ x, weight x * (1 - q x) * loss x := by
  apply Finset.sum_le_sum
  intro x hx
  have hnonneg : 0 ≤ weight x * loss x := mul_nonneg (hweight x) (hloss x)
  have hcomp : 1 - qstar x ≤ 1 - q x := sub_le_sub_left (hq x) 1
  calc
    weight x * (1 - qstar x) * loss x =
        (weight x * loss x) * (1 - qstar x) := by ring
    _ ≤ (weight x * loss x) * (1 - q x) :=
      mul_le_mul_of_nonneg_left hcomp hnonneg
    _ = weight x * (1 - q x) * loss x := by ring

/-- Algebraic certificate for the posterior probability of a hypothesis after
observing abstention. -/
theorem abstention_posterior_identity (prior0 prior1 bot0 bot1 : ℝ)
    (hden : prior0 * bot0 + prior1 * bot1 ≠ 0) :
    (prior0 * bot0 + prior1 * bot1) *
        ((prior1 * bot1) / (prior0 * bot0 + prior1 * bot1)) =
      prior1 * bot1 := by
  field_simp

/-- Exact change in the posterior after replacing exact abstention
likelihoods by likelihoods with additive conservative-certificate inflation.
The sign is controlled by `extra1 * bot0 - bot1 * extra0`, not by the
absolute amount of extra abstention alone. -/
theorem abstention_posterior_shift_identity
    (prior bot0 bot1 extra0 extra1 : ℝ)
    (hexact : prior * bot1 + (1 - prior) * bot0 ≠ 0)
    (hfast : prior * (bot1 + extra1) +
        (1 - prior) * (bot0 + extra0) ≠ 0) :
    (prior * (bot1 + extra1) + (1 - prior) * (bot0 + extra0)) *
        (prior * bot1 + (1 - prior) * bot0) *
        (prior * (bot1 + extra1) /
            (prior * (bot1 + extra1) + (1 - prior) * (bot0 + extra0)) -
          prior * bot1 /
            (prior * bot1 + (1 - prior) * bot0)) =
      prior * (1 - prior) * (extra1 * bot0 - bot1 * extra0) := by
  field_simp
  ring

/-- For bounded completion loss, the Bayes-risk cost of replacing a
pointwise-dominating release rule by a conservative rule is at most the
weighted release-probability deficit times the loss bound. -/
theorem bayesCompletion_regret_bound {X : Type*} [Fintype X]
    (weight loss q qstar : X → ℝ) (lossMax : ℝ)
    (hweight : ∀ x, 0 ≤ weight x)
    (hlossMax : ∀ x, loss x ≤ lossMax)
    (hq : ∀ x, q x ≤ qstar x) :
    (∑ x, weight x * (1 - q x) * loss x) -
        (∑ x, weight x * (1 - qstar x) * loss x) ≤
      lossMax * ∑ x, weight x * (qstar x - q x) := by
  rw [← Finset.sum_sub_distrib]
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro x hx
  have hgap : 0 ≤ qstar x - q x := sub_nonneg.mpr (hq x)
  have hweightedGap : 0 ≤ weight x * (qstar x - q x) :=
    mul_nonneg (hweight x) hgap
  calc
    weight x * (1 - q x) * loss x -
        weight x * (1 - qstar x) * loss x =
      (weight x * (qstar x - q x)) * loss x := by ring
    _ ≤ (weight x * (qstar x - q x)) * lossMax :=
      mul_le_mul_of_nonneg_left (hlossMax x) hweightedGap
    _ = lossMax * (weight x * (qstar x - q x)) := by ring

/-- Randomly completing an abstention interpolates affinely between the two
deterministic completions. -/
theorem completed_rate_bounds (released bot gamma : ℝ)
    (hbot : 0 ≤ bot) (hgamma0 : 0 ≤ gamma) (hgamma1 : gamma ≤ 1) :
    released ≤ released + gamma * bot ∧
      released + gamma * bot ≤ released + bot := by
  constructor
  · exact le_add_of_nonneg_right (mul_nonneg hgamma0 hbot)
  · simpa using add_le_add_right (mul_le_mul_of_nonneg_right hgamma1 hbot) released

/-- The affine completion rule has slope equal to the abstention probability. -/
theorem completed_rate_difference (released bot gamma₁ gamma₂ : ℝ) :
    (released + gamma₂ * bot) - (released + gamma₁ * bot) =
      (gamma₂ - gamma₁) * bot := by
  ring

end

end DistanceToInstability
