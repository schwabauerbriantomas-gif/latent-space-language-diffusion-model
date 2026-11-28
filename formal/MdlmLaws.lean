/-
Laws for masked diffusion language models (MDLM; Sahoo et al., NeurIPS 2024), checked formally.

These are the two identities behind the empirical findings in
docs/mdlm_analysis_2026-11-28.md (§3.1 "the time-conditioning is dead weight", §7 world-model transfer):

A. `posterior_indep`: with the mask-only corruption q(x_t | x_0) = Π_i [α·1{x_t^i = x_0^i} + (1-α)·1{x_t^i = M}],
   the posterior over clean sequences given a corrupted one does NOT depend on α (hence not on t). The Bayes-optimal
   denoiser is the same function for every noise level (Zheng et al., ICLR 2025: "MDMs are secretly time-agnostic MLMs").
   Proof idea: the α-dependence of q is a single constant α^|S|·(1-α)^(n-|S|) that cancels in the posterior.
B. `expected_weight` / `second_moment`: discrete-time ELBO estimator with the linear schedule (step k ~ U{1..T},
   each token masked w.p. k/T, masked CE weighted by T/k): per-token expected weight = 1 (unbiased), second moment
   = harmonic number H_T, so the variance is H_T - 1 and grows like log T (the continuous-time estimator, T → ∞, has
   infinite variance: ∫_0^1 dt/t). This is why t-clipping / the discrete grid (eval_ce.py's ELBO_hat) is not optional.
-/
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.GroupWithZero.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Order.Interval.Finset.Nat
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.GroupWithZero.Units.Basic
import Mathlib.Logic.Equiv.Option
import Mathlib.Basic.Real.Basic
-- (the full `import Mathlib` is 5.7 GB of oleans on this box's cold disk; these 16 modules cover every lemma below)

open scoped BigOperators
open Finset

variable {A : Type*} [Fintype A] [DecidableEq A] {n : ℕ}

/-- A corrupted sequence: `none` marks a masked position. -/
abbrev Corrupt (A : Type*) (n : ℕ) := Fin n → Option A

/-- Unmasked positions of a corrupted sequence. -/
def unmasked (xt : Corrupt A n) : Finset (Fin n) := Finset.univ.filter (fun i => (xt i).isSome)

/-- Masked positions. -/
def maskedSet (xt : Corrupt A n) : Finset (Fin n) := Finset.univ.filter (fun i => ¬ (xt i).isSome)

/-- A clean sequence agrees with a corrupted one when it coincides on every unmasked position. -/
def Agree (x0 : Fin n → A) (xt : Corrupt A n) : Prop := ∀ i ∈ unmasked xt, xt i = some (x0 i)

noncomputable instance agreeDecidable (x0 : Fin n → A) (xt : Corrupt A n) : Decidable (Agree x0 xt) :=
  Classical.dec _

/-- Mask-only corruption kernel with survival probability α:
q(x_t | x_0) = Π_i [α·1{x_t^i = x_0^i} + (1-α)·1{x_t^i = M}]. -/
def qKernel (α : ℝ) (x0 : Fin n → A) (xt : Corrupt A n) : ℝ :=
  ∏ i, (xt i).elim (1 - α) (fun a => if a = x0 i then α else 0)

lemma unmasked_mem {xt : Corrupt A n} {i : Fin n} : i ∈ unmasked xt ↔ (xt i).isSome := by
  simp [unmasked]

lemma masked_mem {xt : Corrupt A n} {i : Fin n} : i ∈ maskedSet xt ↔ ¬ (xt i).isSome := by
  simp [maskedSet]

lemma card_masked (xt : Corrupt A n) : (maskedSet xt).card = n - (unmasked xt).card := by
  have := Finset.card_filter_add_card_filter_not (s := Finset.univ) (fun i => (xt i).isSome)
  rw [Finset.card_univ, Fintype.card_fin] at this
  simp only [unmasked, maskedSet] at this ⊢
  omega

/-- The kernel's α-dependence is one constant that depends only on the mask count. -/
lemma qKernel_eq (α : ℝ) (x0 : Fin n → A) (xt : Corrupt A n) :
    qKernel α x0 xt =
      α ^ (unmasked xt).card * (1 - α) ^ (maskedSet xt).card * (if Agree x0 xt then 1 else 0) := by
  classical
  unfold qKernel
  rw [← Finset.prod_filter_mul_prod_filter_not univ (fun i => (xt i).isSome)
      (fun i => (xt i).elim (1 - α) (fun a => if a = x0 i then α else 0))]
  have hS : Finset.univ.filter (fun i => (xt i).isSome) = unmasked xt := rfl
  have hM : Finset.univ.filter (fun i => ¬ (xt i).isSome) = maskedSet xt := rfl
  rw [hS, hM]
  have hmasked : ∀ i ∈ maskedSet xt, (xt i).elim (1 - α) (fun a => if a = x0 i then α else 0) = 1 - α := by
    intro i hi
    have : xt i = none := Option.not_isSome_iff_eq_none.mp ((masked_mem).mp hi)
    rw [this]
    rfl
  rw [Finset.prod_congr rfl hmasked, Finset.prod_const]
  by_cases hagree : Agree x0 xt
  · have hs : ∀ i ∈ unmasked xt, (xt i).elim (1 - α) (fun a => if a = x0 i then α else 0) = α := by
      intro i hi
      rw [hagree i hi]
      simp
    rw [Finset.prod_congr rfl hs, Finset.prod_const]
    simp [hagree]
  · have hex : ∃ i ∈ unmasked xt, xt i ≠ some (x0 i) := by
      by_contra h
      apply hagree
      intro i hi
      by_contra hne
      exact h ⟨i, hi, hne⟩
    obtain ⟨i, hi, hne⟩ := hex
    simp only [hagree, if_false]
    have hf : (xt i).elim (1 - α) (fun a => if a = x0 i then α else 0) = 0 := by
      obtain ⟨a, ha⟩ := Option.isSome_iff_exists.mp ((unmasked_mem).mp hi)
      rw [ha] at hne ⊢
      simp only [Option.elim]
      rw [if_neg]
      intro heq; exact hne (by rw [heq])
    rw [Finset.prod_eq_zero hi hf, zero_mul, mul_zero]

/-- Posterior over clean sequences given a corrupted observation is independent of α (and thus of t). -/
theorem posterior_indep (p : (Fin n → A) → ℝ) (xt : Corrupt A n) (α β : ℝ)
    (hα0 : 0 < α) (hα1 : α < 1) (hβ0 : 0 < β) (hβ1 : β < 1)
    (x0 : Fin n → A) :
    (p x0 * qKernel α x0 xt) / (∑ x, p x * qKernel α x xt)
      = (p x0 * qKernel β x0 xt) / (∑ x, p x * qKernel β x xt) := by
  have key : ∀ γ : ℝ, 0 < γ → γ < 1 →
      (p x0 * qKernel γ x0 xt) / (∑ x, p x * qKernel γ x xt)
        = (p x0 * (if Agree x0 xt then 1 else 0)) / (∑ x, p x * (if Agree x xt then 1 else 0)) := by
    intro γ h0 h1
    have hc : 0 < γ ^ (unmasked xt).card * (1 - γ) ^ (maskedSet xt).card :=
      mul_pos (pow_pos h0 _) (pow_pos (by linarith) _)
    have hnum : p x0 * qKernel γ x0 xt
        = γ ^ (unmasked xt).card * (1 - γ) ^ (maskedSet xt).card * (p x0 * (if Agree x0 xt then 1 else 0)) := by
      rw [qKernel_eq]; ring
    have hden : ∑ x, p x * qKernel γ x xt
        = γ ^ (unmasked xt).card * (1 - γ) ^ (maskedSet xt).card * ∑ x, p x * (if Agree x xt then 1 else 0) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun x _ => by rw [qKernel_eq]; ring
    rw [hnum, hden, mul_div_mul_left _ _ hc.ne']
  rw [key α hα0 hα1, key β hβ0 hβ1]

/-- Consequently the Bayes-optimal denoiser's marginal at any position is the same for every noise level. -/
theorem posterior_marginal_indep (p : (Fin n → A) → ℝ) (xt : Corrupt A n) (α β : ℝ)
    (hα0 : 0 < α) (hα1 : α < 1) (hβ0 : 0 < β) (hβ1 : β < 1)
    (i : Fin n) (a : A) :
    (∑ x, (if x i = a then (1:ℝ) else 0) * ((p x * qKernel α x xt) / (∑ y, p y * qKernel α y xt)))
      = (∑ x, (if x i = a then (1:ℝ) else 0) * ((p x * qKernel β x xt) / (∑ y, p y * qKernel β y xt))) :=
  Finset.sum_congr rfl fun x _ => by
    rw [posterior_indep p xt α β hα0 hα1 hβ0 hβ1]

/-! ### B. ELBO estimator weights (discrete time, linear schedule) -/

/-- Harmonic number H_T = ∑_{k=1}^T 1/k. -/
noncomputable def harmonic (T : ℕ) : ℝ := ∑ k ∈ Finset.Ico 1 (T + 1), (1 / k : ℝ)

/-- Per-token weight of the discrete-time estimator at step k: the masked-token CE is multiplied by T/k. -/
noncomputable def weight (T k : ℕ) : ℝ := (T : ℝ) / k

/-- Per-token expected weight under k ~ U{1..T} with masking probability k/T is exactly 1 (unbiased). -/
theorem expected_weight (T : ℕ) (hT : 0 < T) :
    ∑ k ∈ Finset.Ico 1 (T + 1), ((1:ℝ) / T) * (weight T k * ((k : ℝ) / T)) = 1 := by
  have hT0 : (T : ℝ) ≠ 0 := by exact_mod_cast Nat.pos_iff_ne_zero.mp hT
  have hterm : ∀ k ∈ Finset.Ico 1 (T + 1), ((1:ℝ) / T) * (weight T k * ((k : ℝ) / T)) = (1:ℝ) / T := by
    intro k hk
    have hk0 : (k : ℝ) ≠ 0 := by
      exact_mod_cast Nat.pos_iff_ne_zero.mp (lt_of_lt_of_le Nat.zero_lt_one (Finset.mem_Ico.mp hk).1)
    unfold weight
    field_simp
  rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, Nat.card_Ico, Nat.add_sub_cancel]
  exact mul_one_div_cancel hT0

/-- Second moment of the per-token weight: the harmonic number H_T (so Var = H_T - 1, ~ log T). -/
theorem second_moment (T : ℕ) (hT : 0 < T) :
    ∑ k ∈ Finset.Ico 1 (T + 1), ((1:ℝ) / T) * (weight T k * weight T k * ((k : ℝ) / T)) = harmonic T := by
  have hT0 : (T : ℝ) ≠ 0 := by exact_mod_cast Nat.pos_iff_ne_zero.mp hT
  have hterm : ∀ k ∈ Finset.Ico 1 (T + 1),
      ((1:ℝ) / T) * (weight T k * weight T k * ((k : ℝ) / T)) = 1 / (k : ℝ) := by
    intro k hk
    have hk0 : (k : ℝ) ≠ 0 := by
      exact_mod_cast Nat.pos_iff_ne_zero.mp (lt_of_lt_of_le Nat.zero_lt_one (Finset.mem_Ico.mp hk).1)
    unfold weight
    field_simp
  exact Finset.sum_congr rfl hterm

/-- H_{2T} ≥ H_T + 1/2: the variance diverges as T → ∞ (the continuous-time estimator has infinite variance). -/
theorem harmonic_double (T : ℕ) (hT : 0 < T) : harmonic T + 1 / 2 ≤ harmonic (2 * T) := by
  unfold harmonic
  rw [← Finset.sum_Ico_consecutive (f := fun k => (1 / k : ℝ)) (m := 1) (n := T + 1) (k := 2 * T + 1)
      (by omega) (by omega)]
  have hcard : (Finset.Ico (T + 1) (2 * T + 1)).card = T := by rw [Nat.card_Ico]; omega
  have hle : (Finset.Ico (T + 1) (2 * T + 1)).card • ((1:ℝ) / (2 * T))
      ≤ ∑ k ∈ Finset.Ico (T + 1) (2 * T + 1), (1 / k : ℝ) := by
    rw [← Finset.sum_const]
    refine Finset.sum_le_sum ?_
    intro k hk
    have hk2 : (k : ℝ) ≤ 2 * T := by exact_mod_cast Nat.lt_succ_iff.mp (Finset.mem_Ico.mp hk).2
    have hk0 : (0:ℝ) < k := by exact_mod_cast Nat.lt_of_lt_of_le (Nat.succ_pos T) (Finset.mem_Ico.mp hk).1
    exact one_div_le_one_div_of_le hk0 hk2
  rw [hcard, nsmul_eq_mul] at hle
  have hconst : ((T : ℕ) : ℝ) * ((1:ℝ) / (2 * T)) = 1 / 2 := by
    field_simp
  rw [hconst] at hle
  linarith
