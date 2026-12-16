import Std

/-!
QwenEngine::generate_internal, sampled verification with penalties.
apply_penalties_bf16_kernel visits the uploaded unique IDs on every row.
dflash_verify_penalties_kernel then visits positions 0 through row of
d_tok_ids_, including the pending token, with eight threads per row.
All proposal strategies share this second pass.

Assume valid vocabulary IDs, a complete uploaded history, distinct score
storage per row and ID, and the same deterministic penalty operation in
the two kernels and the serial reference. This includes any common
rounding. We prove which cells are updated and how often, independently
of softmax, rejection sampling, the RNG and compiler arithmetic.
-/
namespace Penalty

variable {T A : Type} [DecidableEq T]

-- mark_seen_token appends only on the first encounter. Membership
-- represents a consistent seen_mask_ with space for the full vocabulary.
def mark (seen : List T) (t : T) := if t ∈ seen then seen else seen ++ [t]

theorem contains (seen history : List T) (id : T) :
    id ∈ history.foldl mark seen ↔ id ∈ seen ∨ id ∈ history := by
  induction history generalizing seen with
  | nil => simp
  | cons t ts ih =>
    rw [List.foldl_cons, ih, List.mem_cons]
    unfold mark
    split
    · rename_i h
      by_cases e : id = t
      · simp [e, h]
      · simp [e]
    · simp [or_assoc]

theorem unique (seen history : List T) (h : seen.Nodup) :
    (history.foldl mark seen).Nodup := by
  induction history generalizing seen with
  | nil => exact h
  | cons t ts ih =>
    rw [List.foldl_cons]
    apply ih
    unfold mark
    split
    · exact h
    · rename_i fresh
      apply List.pairwise_append.mpr
      refine ⟨h, by simp, ?_⟩
      rintro x hx y hy
      simp only [List.mem_singleton] at hy
      exact fun eq => fresh ((eq.trans hy) ▸ hx)

-- A thread at position i returns before looking at a later token.
-- Both skip tests are against immutable data, not a racing mask.
def thread (seen inputs : List T) (row i : Nat) : Option T :=
  if i ≤ row then
    match inputs[i]? with
    | none => none
    | some t => if t ∈ inputs.take i ∨ t ∈ seen then none else some t
  else none

theorem first_only (seen inputs : List T) (row i : Nat) (id : T) :
    thread seen inputs row i = some id ↔
      i ≤ row ∧ inputs[i]? = some id ∧ id ∉ inputs.take i ∧ id ∉ seen := by
  unfold thread
  split
  · rename_i hi
    cases h : inputs[i]? with
    | none => simp
    | some t =>
      by_cases eq : t = id
      · simp [eq, hi]
      · simp [hi, eq]
  · rename_i h
    simp [h]

-- A canonical enumeration of kernel writes, with one ID per actual
-- update. Keep the two passes separate until uniqueness is established.
def writes (seen inputs : List T) (row : Nat) (lanes : Nat := 8) :=
  seen ++ (List.range lanes).filterMap (thread seen inputs row)

-- The per-position guards implement the same de-duplication as a serial
-- traversal of the consumed inputs. The proof includes inactive lanes.
theorem scan (seen inputs : List T) (row lanes : Nat) :
    writes seen inputs row lanes =
      (inputs.take (min lanes (row + 1))).foldl mark seen := by
  induction lanes with
  | zero => simp [writes]
  | succ n ih =>
    unfold writes at *
    rw [List.range_succ, List.filterMap_append, ← List.append_assoc, ih]
    by_cases h : n ≤ row
    · rw [Nat.min_eq_left (by omega : n ≤ row + 1),
          Nat.min_eq_left (by omega : n+1 ≤ row+1), List.take_succ, List.foldl_append]
      cases eq : inputs[n]? with
      | none => simp [List.filterMap, thread, h, eq]
      | some t =>
        simp only [List.filterMap, thread, if_pos h, eq, Option.toList_some,
          List.foldl_cons, List.foldl_nil, mark, contains]
        by_cases old : t ∈ inputs.take n ∨ t ∈ seen
        · simp [old, or_comm.mp old]
        · simp [old, show ¬(t ∈ seen ∨ t ∈ inputs.take n) from mt or_comm.mp old]
    · rw [Nat.min_eq_right (by omega : row+1 ≤ n),
          Nat.min_eq_right (by omega : row+1 ≤ n+1)]
      simp [List.filterMap, thread, h]

-- No two threads, even across the pass boundary, write the same cell.
theorem no_duplicates (seen inputs : List T) (row : Nat) (h : seen.Nodup) :
    (writes seen inputs row).Nodup := by
  rw [scan]
  exact unique _ _ h

theorem no_future (seen front left right : List T) (row : Nat) (past : row < front.length) :
    writes seen (front ++ left) row = writes seen (front ++ right) row := by
  have fit : min 8 (row+1) ≤ front.length := by omega
  rw [scan, scan, List.take_append_of_le_length fit, List.take_append_of_le_length fit]

-- The first block starts from the prompt. Following a sampled bonus,
-- mark_seen_token(next_tok) may already have recorded the pending ID.
-- The resulting predicate is identical in either case.
theorem causal (seen history : List T) (pending : T) (drafts : List T)
    (row : Nat) (active : row < 8) (primed : Bool)
    (uploaded : ∀ t, t ∈ seen ↔ t ∈ history ∨ (primed ∧ t = pending)) (id : T) :
    id ∈ writes seen (pending :: drafts) row ↔
      id ∈ history ++ (pending :: drafts.take row) := by
  rw [scan, Nat.min_eq_right active, List.take_succ_cons, contains, uploaded,
      List.mem_append, List.mem_cons]
  by_cases eq : id = pending <;> simp [eq]

def update (penalty : T → A → A) (scores : T → A) (t id : T) :=
  if id = t then penalty id (scores id) else scores id

-- An arbitrary order of unique writes is equivalent to a single
-- membership test. In particular penalty need not be idempotent.
theorem once (penalty : T → A → A) (scores : T → A) (ids : List T)
    (distinct : ids.Nodup) (id : T) :
    ids.foldl (update penalty) scores id =
      if id ∈ ids then penalty id (scores id) else scores id := by
  induction ids generalizing scores with
  | nil => simp
  | cons t ts ih =>
    rw [List.nodup_cons] at distinct
    simp only [List.foldl_cons, ih _ distinct.2, List.mem_cons]
    by_cases eq : id = t
    · simp [eq, distinct.1, update]
    · simp [eq, update]

theorem serial (penalty : T → A → A) (scores : T → A)
    (seen history : List T) (pending : T) (drafts : List T)
    (row : Nat) (active : row < 8) (primed : Bool) (distinct : seen.Nodup)
    (uploaded : ∀ t, t ∈ seen ↔ t ∈ history ∨ (primed ∧ t = pending)) :
    (writes seen (pending :: drafts) row).foldl (update penalty) scores =
      fun id => if id ∈ history ++ (pending :: drafts.take row)
                then penalty id (scores id) else scores id := by
  funext id
  simp only [once _ _ _ (no_duplicates _ _ _ distinct), causal _ _ _ _ _ active primed uploaded]

-- Discharge the upload premises for the host's fold of mark_seen_token,
-- with or without an early insertion of the pending token.
theorem from_history (penalty : T → A → A) (scores : T → A)
    (history : List T) (pending : T) (drafts : List T) (primed : Bool)
    (row : Nat) (valid : row ≤ drafts.length) (fits : drafts.length + 1 ≤ 8) :
    let seen := (history ++ if primed then [pending] else []).foldl mark []
    (writes seen (pending :: drafts) row).foldl (update penalty) scores =
      fun id => if id ∈ history ++ (pending :: drafts.take row)
                then penalty id (scores id) else scores id := by
  apply serial _ _ _ _ _ _ _ (by omega) primed (unique [] _ (by simp))
  intro id
  rw [contains]
  cases primed <;> simp

-- Both kernels address row * 248320 + token. Distinct rows cannot
-- interfere, even when their histories contain the same token.
theorem address (r s : Fin 8) (i j : Fin 248320) :
    r.val * 248320 + i.val < 8 * 248320 ∧
      (r.val * 248320 + i.val = s.val * 248320 + j.val ↔ r = s ∧ i = j) := by
  omega

-- qwen/tests/penalty_history.hpp repeats token 2 and two prefix IDs.
theorem repeated :
    let ids := [2,2,1,4,3,2,5,248319]
    writes [1,4] ids 3 = [1,4,2] ∧
    writes [1,4] ids 7 = [1,4,2,3,5,248319] := by decide

-- Two competing scores, presence penalty 2. The old list omitted the
-- pending token 0. The future draft 1 has not been consumed at row 0.
theorem stale_winner :
    let scores := fun id : Nat => if id = 0 then (5 : Int) else 4
    let penalize := update (fun (_ : Nat) (x : Int) => x - 2)
    let winner := fun f : Nat → Int => if f 0 ≥ f 1 then 0 else 1
    winner ([2].foldl penalize scores) = 0 ∧
    winner ((writes [2] [0,1] 0).foldl penalize scores) = 1 := by decide

end Penalty
