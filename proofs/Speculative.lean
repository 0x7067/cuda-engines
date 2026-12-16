import Std

/-!
A target state includes the pending anchor. Predicting a token consumes
the anchor and leaves that prediction pending. 'advance s t' installs t
as the next anchor. A seeded target can include its RNG and penalty state
in S. The draft must not modify this state.

See Qwen4Model::verify_draft_tokens_impl, Qwen's target_picks scan and
Inkling's DSpark greedy scan. 'rows' specifies the causal target answers
that the batched forward pass must supply. It is an assumption about the
kernels. The proposal function is unrestricted, even at depth zero.
-/

namespace Speculative

variable {T S : Type} [DecidableEq T]

structure Block (T : Type) where
  accepted : List T
  pending : T

def Block.output (b : Block T) : List T := b.accepted ++ [b.pending]

def Block.push (d : T) (b : Block T) : Block T := ⟨d :: b.accepted, b.pending⟩

-- The row following the last draft supplies a bonus token. On a mismatch
-- the current prediction is the correction. Neither consumes another row.
def scan (stop : T → Bool) (p : T) : List T → List T → Block T
  | d :: ds, q :: qs =>
    if stop p || p != d then ⟨[], p⟩ else (scan stop q ds qs).push d
  | _, _ => ⟨[], p⟩

theorem accepted_prefix (stop : T → Bool) (p : T) (ds ps : List T) :
    (scan stop p ds ps).accepted <+: ds := by
  induction ds generalizing p ps with
  | nil => simp [scan]
  | cons d ds ih =>
    cases ps with
    | nil => simp [scan]
    | cons q qs =>
      simp only [scan]
      split
      · simp
      · obtain ⟨rest, h⟩ := ih q qs
        exact ⟨rest, congrArg (List.cons d) h⟩

-- Qwen4 keeps the last prediction pending. The first |output| rows
-- committed from the captured input are exactly anchor :: accepted.
theorem committed_inputs (stop : T → Bool) (anchor p : T) (ds ps : List T) :
    let b := scan stop p ds ps
    (anchor :: ds).take b.output.length = anchor :: b.accepted := by
  obtain ⟨rest, h⟩ := accepted_prefix stop p ds ps
  simp only [Block.output, List.length_append, List.length_singleton, List.take_succ_cons]
  congr 1
  exact (congrArg (List.take (scan stop p ds ps).accepted.length) h.symm).trans
    (List.take_left)

-- Qwen and Inkling count matches first, then clip at the first stop
-- (inclusive) or the request limit. The stop token may already have been
-- consumed in these paths. This statement compares the visible token trace.
def clip (stop : T → Bool) : Nat → List T → List T
  | 0, _ | _, [] => []
  | n+1, t :: ts => if stop t then [t] else t :: clip stop n ts

theorem clip_after_scan (stop : T → Bool) (p : T) (ds ps : List T) (n : Nat) :
    clip stop (n+1) (scan (fun _ => false) p ds ps).output =
      (scan stop p (ds.take n) ps).output := by
  induction ds generalizing p ps n with
  | nil => cases n <;> simp [scan, Block.output, clip]
  | cons d ds ih =>
    cases ps with
    | nil => cases n <;> simp [scan, Block.output, clip]
    | cons q qs =>
      by_cases h : p = d
      · subst d
        cases n with
        | zero => simp [scan, Block.output, Block.push, clip]
        | succ n =>
          cases e : stop p
          · simpa [scan, e, Block.output, Block.push, clip] using ih q qs n
          · simp [scan, e, Block.output, Block.push, clip]
      · cases n <;> simp [scan, h, Block.output, clip]

variable (predict : S → T) (advance : S → T → S) (stop : T → Bool)

-- Extra rows after the prediction for the initial anchor, evaluated on
-- hypothetical prefixes, including ones the serial run would never visit.
def rows (s : S) : List T → List T
  | [] => []
  | d :: ds => predict (advance s d) :: rows (advance s d) ds

def verify (s : S) (ds : List T) : Block T :=
  scan stop (predict s) ds (rows predict advance s ds)

def commit (s : S) (b : Block T) : S :=
  advance (b.accepted.foldl advance s) b.pending

def prepend (ts : List T) (r : List T × S) : List T × S := (ts ++ r.1, r.2)

def serial (s : S) : Nat → List T × S
  | 0 => ([], s)
  | n+1 =>
    let p := predict s
    let next := advance s p
    if stop p then ([p], next)
    else prepend [p] (serial next n)

-- A single speculative block and any remaining serial continuation
-- produce exactly the reference tokens and final state.
theorem block_exact (s : S) (ds : List T) (k : Nat) :
    let b := verify predict advance stop s ds
    let next := commit advance s b
    serial predict advance stop s (k + b.accepted.length + 1) =
      if stop b.pending then (b.output, next)
      else prepend b.output (serial predict advance stop next k) := by
  induction ds generalizing s with
  | nil => simp [verify, scan, rows, Block.output, commit, serial]
  | cons d ds ih =>
    by_cases e : stop (predict s) = true
    · simp [verify, scan, rows, e, Block.output, commit, serial]
    by_cases m : predict s = d
    · subst d
      simp only [verify, rows, scan, e, bne_self_eq_false, Bool.or_self,
        Bool.false_eq_true, if_false, Block.push, List.length_cons, Nat.add_succ]
      rw [serial, if_neg e]
      specialize ih (advance s (predict s))
      unfold verify at ih
      simp only [commit, List.foldl_cons, Block.output, List.cons_append, prepend] at ih ⊢
      rw [ih]
      split <;> rfl
    · simp [verify, scan, rows, e, m, Block.output, commit, serial]

-- Fuel counts invocations, budget counts tokens. A successful call
-- always produces at least one prediction, even on an immediate miss.
def batched (propose : S → Nat → List T) : Nat → Nat → S → List T × S
  | 0, _, s | _, 0, s => ([], s)
  | fuel+1, n+1, s =>
    let b := verify predict advance stop s ((propose s (n+1)).take n)
    let next := commit advance s b
    if stop b.pending then (b.output, next)
    else prepend b.output (batched propose fuel (n - b.accepted.length) next)

theorem decode_exact (propose : S → Nat → List T) (budget fuel : Nat)
    (s : S) (h : budget ≤ fuel) :
    batched predict advance stop propose fuel budget s =
      serial predict advance stop s budget := by
  induction fuel generalizing budget s with
  | zero =>
    have : budget = 0 := by omega
    simp [this, batched, serial]
  | succ fuel ih =>
    cases budget with
    | zero => simp [batched, serial]
    | succ n =>
      let ds := (propose s (n+1)).take n
      let b := verify predict advance stop s ds
      have le : b.accepted.length ≤ n :=
        Nat.le_trans (accepted_prefix stop (predict s) ds (rows predict advance s ds)).length_le
          (List.length_take_le _ _)
      have exactStep := block_exact predict advance stop s ds (n - b.accepted.length)
      change serial predict advance stop s (n - b.accepted.length + b.accepted.length + 1) =
          _ at exactStep
      rw [Nat.sub_add_cancel le] at exactStep
      rw [batched, exactStep]
      rw [ih (n - b.accepted.length) (commit advance s b) (by omega)]

end Speculative
