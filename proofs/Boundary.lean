import Speculative

/-!
Take a verified greedy block and inspect its outputs in order. A decision
to stop or change policy may depend on the entire updated state, including
stream cancellation, remaining context, repetition or a reasoning budget.
No end-of-block check can replace those intermediate checks in general.
-/
namespace Boundary
open Speculative

variable {S T : Type}
variable (step : S → T → S) (cut : S → Bool)

def consume (s : S) : Nat → List T → List T × S
  | 0, _ | _, [] => ([], s)
  | n+1, t::ts =>
    let next := step s t
    if cut next then ([t], next) else prepend [t] (consume next n ts)

theorem bounded (s : S) (n : Nat) (ts : List T) :
    (consume step cut s n ts).1.length ≤ n ∧ (consume step cut s n ts).1 <+: ts := by
  induction n generalizing s ts with
  | zero => simp [consume]
  | succ n ih =>
    cases ts with
    | nil => simp [consume]
    | cons t ts =>
      rw [consume]
      split
      · exact ⟨by simp, ts, rfl⟩
      · obtain ⟨le, suffix, h⟩ := ih (step s t) ts
        exact ⟨by simpa [prepend] using le, suffix, congrArg (t :: ·) h⟩

theorem fold (s : S) (n : Nat) (ts : List T) :
    let r := consume step cut s n ts
    r.2 = r.1.foldl step s := by
  induction n generalizing s ts with
  | zero => simp [consume]
  | succ n ih =>
    cases ts with
    | nil => rfl
    | cons t ts =>
      rw [consume]
      split
      · rfl
      · exact ih (step s t) ts

-- One input is consumed for each visible output, including the one that
-- caused a policy change. The last returned token is the pending anchor.
theorem checkpoint [DecidableEq T] (s : S) (anchor p : T) (ds ps : List T) (n : Nat) :
    let block := scan (fun _ => false) p ds ps
    let visible := (consume step cut s (n+1) block.output).1
    (anchor :: ds).take visible.length = anchor :: visible.dropLast := by
  let b := scan (fun _ => false) p ds ps
  let visible := (consume step cut s (n+1) b.output).1
  have pos : visible ≠ [] := by
    have ne : b.output ≠ [] := by simp [Block.output]
    unfold visible
    cases e : b.output with
    | nil => contradiction
    | cons t ts => simp only [consume]; split <;> simp [prepend]
  have h : visible <+: b.output := (bounded step cut s (n+1) b.output).2
  have sub : visible.dropLast <+: b.accepted := by
    have pre : visible.dropLast <+: b.output :=
      (List.dropLast_prefix visible).trans h
    have le : visible.dropLast.length ≤ b.accepted.length := by
      have len := h.length_le
      simp only [Block.output, List.length_append, List.length_singleton] at len
      rw [List.length_dropLast]
      omega
    obtain ⟨tail, eq⟩ := pre
    have e := congrArg (List.take visible.dropLast.length) eq
    rw [List.take_left, Block.output, List.take_append_of_le_length le] at e
    exact e.symm ▸ List.take_prefix visible.dropLast.length b.accepted
  obtain ⟨suffix, eq⟩ := sub.trans (accepted_prefix (fun _ => false) p ds ps)
  change (anchor :: ds).take visible.length = anchor :: visible.dropLast
  have len : visible.length = visible.dropLast.length + 1 := by
    have : 0 < visible.length := List.length_pos_iff.mpr pos
    rw [List.length_dropLast]
    omega
  rw [len, List.take_succ_cons, ← eq, List.take_left]

variable (pick : S → T)
def serialUntil (s : S) : Nat → List T × S
  | 0 => ([], s)
  | n+1 =>
    let t := pick s
    let next := step s t
    if cut next then ([t], next) else prepend [t] (serialUntil next n)

theorem consume_serial (s : S) (n k : Nat) :
    consume step cut s n (serial pick step (fun _ => false) s k).1 =
      serialUntil step cut pick s (min n k) := by
  induction n generalizing s k with
  | zero => simp [consume, serialUntil]
  | succ n ih =>
    cases k with
    | zero => simp [consume, serial, serialUntil]
    | succ k =>
      simp only [Nat.succ_min_succ, serialUntil, serial, Bool.false_eq_true, if_false,
                 prepend, List.cons_append, List.nil_append, consume]
      rw [ih]

theorem verified [DecidableEq T] (s : S) (ds : List T) (n : Nat) :
    let b := verify pick step (fun _ => false) s ds
    consume step cut s n b.output = serialUntil step cut pick s (min n b.output.length) := by
  let b := verify pick step (fun _ => false) s ds
  have t : (serial pick step (fun _ => false) s b.output.length).1 = b.output := by
    simpa [b, Block.output, serial, prepend] using
      congrArg Prod.fst (block_exact pick step (fun _ => false) s ds 0)
  have run := consume_serial step cut pick s n b.output.length
  rw [t] at run
  exact run

theorem late_stop :
    let s := 47
    let cutoff := fun n : Nat => decide (48 ≤ n)
    let incr := fun (n : Nat) (_ : Unit) => n+1
    (consume incr cutoff s 2 [(), ()]).2 = 48 ∧
    [(), ()].foldl incr s = 49 := by decide

end Boundary
