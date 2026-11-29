/-
Laws for the FourRoom world-model planner (docs/mdlm_analysis_2026-11-28.md §9.4-9.5), checked formally.

C. `greedy_path_optimal` / `greedy_reaches`. Deterministic dynamics with a stay action; `d` = shortest-path distance
   to the goal, given by two axioms: from every state with d > 0 some action decreases d by exactly 1, and no action
   decreases it by more than 1. A chunk of H actions is scored by
        cost = d(final state) + w · Σ_{k=1..H} d(state after k actions),   w > 0.
   Then EVERY minimiser of the cost has a first action that decreases d by exactly 1, for every horizon H ≥ 1, so
   greedy model-predictive control with a path term reaches the goal in exactly d(s₀) steps and not earlier.
   With w = 0 (the original planner: BFS of the final frame only) this fails: "go, come back, go" ties with
   "go, stay, stay", the argmin is decided by list order and the agent oscillates next to the goal — the measured
   44 % with an exact simulator (oracle) and 100 % once the term is added. The level-2 term 0.3·cost(subgoal chunk)
   does not change this: it is minimised by the same first action.
D. `rollout_exact` / `cost_congr`: a world model exact on every transition imagines every trajectory exactly, so its
   imagined costs are the true costs and law C applies to a planner that minimises them. The hypothesis is what the
   dynamics head (64 × 5 transitions, trained to zero error) satisfies and what the token-level decode does not
   (2 % wrong agent cells, concentrated on wall crossings): exact imagination + path term = 100 %, provably.
-/
import Mathlib.Data.List.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.GroupWithZero.Finset
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

variable {S A : Type*}

/-- Deterministic dynamics with a stay action (FourRoom: action token 14). -/
structure Dyn (S A : Type*) where
  step : S → A → S
  stay : A
  stay_step : ∀ s, step s stay = s

/-- State after the first `k` actions of the chunk `as`, starting from `s`. -/
def after (D : Dyn S A) : S → List A → ℕ → S
  | s, _, 0 => s
  | s, [], _ => s
  | s, a :: as, k + 1 => after D (D.step s a) as k

/-- Shortest-path distance to the goal, as axioms. -/
structure SPDist (S A : Type*) (D : Dyn S A) where
  d : S → ℕ
  descend : ∀ s, 0 < d s → ∃ a, d (D.step s a) + 1 = d s
  lip : ∀ s a, d s ≤ d (D.step s a) + 1

/-- No chunk can get closer than one unit of distance per action. -/
theorem lip_path (D : Dyn S A) (h : SPDist S A D) :
    ∀ (as : List A) s k, k ≤ as.length → h.d s - k ≤ h.d (after D s as k) := by
  intro as
  induction as with
  | nil => intro s k hk; have : k = 0 := Nat.le_zero.mp hk; subst this; simp [after]
  | cons a as ih =>
    intro s k hk
    cases k with
    | zero => simp [after]
    | succ k =>
      have hk' : k ≤ as.length := Nat.le_of_succ_le_succ hk
      have h1 := ih (D.step s a) k hk'
      have h2 := h.lip s a
      simp only [after]
      omega

/-- The shortest-path chunk: descend while d > 0, then stay. -/
noncomputable def spChunk (D : Dyn S A) (h : SPDist S A D) : S → ℕ → List A
  | _, 0 => []
  | s, H + 1 =>
    if hd : 0 < h.d s then
      Classical.choose (h.descend s hd) :: spChunk D h (D.step s (Classical.choose (h.descend s hd))) H
    else D.stay :: spChunk D h s H

theorem spChunk_length (D : Dyn S A) (h : SPDist S A D) : ∀ (H : ℕ) s, (spChunk D h s H).length = H := by
  intro H
  induction H with
  | zero => intro s; rfl
  | succ H ih =>
    intro s
    by_cases hd : 0 < h.d s
    · simp only [spChunk, dite_eq_left hd, List.length_cons, ih]
    · simp only [spChunk, dite_eq_right hd, List.length_cons, ih]

/-- Along the shortest-path chunk the distance is exactly d(s) - k after k actions. -/
theorem sp_path (D : Dyn S A) (h : SPDist S A D) :
    ∀ (H : ℕ) s k, k ≤ H → h.d (after D s (spChunk D h s H) k) = h.d s - k := by
  intro H
  induction H with
  | zero => intro s k hk; have : k = 0 := Nat.le_zero.mp hk; subst this; simp [after]
  | succ H ih =>
    intro s k hk
    cases k with
    | zero => simp [after]
    | succ k =>
      by_cases hd : 0 < h.d s
      · have hspec := Classical.choose_spec (h.descend s hd)
        have hk' : k ≤ H := Nat.le_of_succ_le_succ hk
        have := ih (D.step s (Classical.choose (h.descend s hd))) k hk'
        simp only [spChunk, dite_eq_left hd, after]
        omega
      · have hk' : k ≤ H := Nat.le_of_succ_le_succ hk
        have := ih s k hk'
        simp only [spChunk, dite_eq_right hd, after, D.stay_step]
        omega

/-- Chunk cost: distance of the final state plus w times the summed distance along the chunk. -/
noncomputable def cost (D : Dyn S A) (d : S → ℕ) (w : ℚ) (s : S) (as : List A) : ℚ :=
  (d (after D s as as.length) : ℚ) + w * ∑ k ∈ Finset.range as.length, (d (after D s as (k + 1)) : ℚ)

/-- **Law C.** Any cost-minimising chunk starts with an action that decreases the distance by exactly one. -/
theorem greedy_path_optimal (D : Dyn S A) (h : SPDist S A D) {w : ℚ} (hw : 0 < w) {H : ℕ} (hH : 0 < H) (dflt : A)
    (s : S) (as : List A) (hlen : as.length = H)
    (hmin : ∀ as', as'.length = H → cost D h.d w s as ≤ cost D h.d w s as') (hd : 0 < h.d s) :
    h.d (D.step s (as.headD dflt)) + 1 = h.d s := by
  cases as with
  | nil => simp only [List.length_nil] at hlen; omega
  | cons a₁ rest =>
    rw [List.headD_cons]
    by_contra hne
    have hlip := h.lip s a₁
    have hwasted : h.d s ≤ h.d (D.step s a₁) := by omega
    have hlen' : (a₁ :: rest).length = H := hlen
    -- summed distance: the shortest-path chunk is strictly better, already at k = 1
    have hsum : ∑ k ∈ Finset.range H, (h.d (after D s (spChunk D h s H) (k + 1)) : ℚ)
              < ∑ k ∈ Finset.range H, (h.d (after D s (a₁ :: rest) (k + 1)) : ℚ) := by
      apply Finset.sum_lt_sum
      · intro k hk
        have hk1 : k + 1 ≤ H := Nat.succ_le_of_lt (Finset.mem_range.mp hk)
        have e1 := sp_path D h H s (k + 1) hk1
        have e2 := lip_path D h (a₁ :: rest) s (k + 1) (by rw [hlen']; exact hk1)
        rw [e1]; exact_mod_cast e2
      · refine ⟨0, Finset.mem_range.mpr hH, ?_⟩
        have h1 : (1 : ℕ) ≤ H := hH
        have e1 := sp_path D h H s 1 h1
        have e2 := lip_path D h (a₁ :: rest) s 1 (by rw [hlen']; exact h1)
        rw [e1]
        simp only [after]
        have : h.d s - 1 < h.d (D.step s a₁) := by omega
        exact_mod_cast this
    have hfin : (h.d (after D s (spChunk D h s H) H) : ℚ) ≤ (h.d (after D s (a₁ :: rest) H) : ℚ) := by
      have e1 := sp_path D h H s H (Nat.le_refl H)
      have e2 := lip_path D h (a₁ :: rest) s H (by rw [hlen'])
      rw [e1]; exact_mod_cast e2
    have hmul := mul_lt_mul_of_pos_left hsum hw
    have hsp := spChunk_length D h H s
    have hc : cost D h.d w s (spChunk D h s H) < cost D h.d w s (a₁ :: rest) := by
      unfold cost
      rw [hsp, hlen']
      linarith
    exact absurd (hmin _ hsp) (not_le.mpr hc)

/-- Iterating the planner's first action. -/
def iterateStep (D : Dyn S A) (choose : S → A) : S → ℕ → S
  | s, 0 => s
  | s, n + 1 => iterateStep D choose (D.step s (choose s)) n

/-- **Law C (corollary).** A planner whose first action comes from a cost-minimising chunk reaches the goal in
exactly d(s₀) steps and is not there earlier. -/
theorem greedy_reaches (D : Dyn S A) (h : SPDist S A D) {w : ℚ} (hw : 0 < w) {H : ℕ} (hH : 0 < H)
    (choose : S → A)
    (hchoose : ∀ s, 0 < h.d s → ∃ as, as.length = H ∧ (∀ as', as'.length = H → cost D h.d w s as ≤ cost D h.d w s as')
      ∧ as.headD (choose s) = choose s) :
    ∀ n s, h.d s = n → h.d (iterateStep D choose s n) = 0 ∧ ∀ m < n, 0 < h.d (iterateStep D choose s m) := by
  intro n
  induction n with
  | zero => intro s hs; exact ⟨by simpa only [iterateStep] using hs, by intro m hm; omega⟩
  | succ n ih =>
    intro s hs
    obtain ⟨as, hlen, hmin, hhead⟩ := hchoose s (by omega : 0 < h.d s)
    have key := greedy_path_optimal D h hw hH (choose s) s as hlen hmin (by omega)
    rw [hhead] at key
    have hs' : h.d (D.step s (choose s)) = n := by omega
    obtain ⟨h0, hlt⟩ := ih (D.step s (choose s)) hs'
    refine ⟨by simpa [iterateStep] using h0, ?_⟩
    intro m hm
    cases m with
    | zero => simpa [iterateStep] using (by omega : 0 < h.d s)
    | succ m => simpa [iterateStep] using hlt m (by omega)

/-- **Law D.** A world model exact on every transition imagines every trajectory exactly. -/
theorem rollout_exact (D D' : Dyn S A) (hexact : ∀ s a, D'.step s a = D.step s a) :
    ∀ (as : List A) s k, after D' s as k = after D s as k := by
  intro as
  induction as with
  | nil => intro s k; cases k <;> simp [after]
  | cons a as ih =>
    intro s k
    cases k with
    | zero => simp [after]
    | succ k => simp only [after, hexact]; exact ih (D.step s a) k

/-- Consequently its imagined costs are the true costs. -/
theorem cost_congr (D D' : Dyn S A) (d : S → ℕ) (w : ℚ) (hexact : ∀ s a, D'.step s a = D.step s a)
    (s : S) (as : List A) : cost D' d w s as = cost D d w s as := by
  unfold cost
  simp only [rollout_exact D D' hexact]
