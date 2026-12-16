import Speculative

/-!
Count target verifications separately from their runtime. One verification
can cost more than one serial step. A step that emits a correction or a
bonus always pays for one token. Matches beyond the first stop do not count.
-/
namespace Work

open Speculative
variable {T S : Type} [DecidableEq T]
variable (predict : S → T) (advance : S → T → S) (stop : T → Bool)
variable (propose : S → Nat → List T)

-- Number of extra tokens actually emitted by each target invocation.
def savings : Nat → Nat → S → List Nat
  | 0, _, _ | _, 0, _ => []
  | fuel+1, n+1, s =>
    let b := verify predict advance stop s ((propose s (n+1)).take n)
    b.accepted.length :: (if stop b.pending then [] else
      savings fuel (n - b.accepted.length) (commit advance s b))

theorem accounting (fuel budget : Nat) (s : S) :
    let extra := savings predict advance stop propose fuel budget s
    (batched predict advance stop propose fuel budget s).1.length =
      extra.length + extra.sum := by
  induction fuel generalizing s budget with
  | zero => simp [batched, savings]
  | succ fuel ih =>
    cases budget with
    | zero => simp [batched, savings]
    | succ n =>
      simp only [batched, savings]
      split
      · simp [Block.output, Nat.add_comm]
      · simp only [prepend, List.length_cons, List.sum_cons, List.length_append,
                   Block.output, List.length_nil, ih]
        omega

theorem fewer_calls (fuel budget : Nat) (s : S) (h : budget ≤ fuel) :
    let extra := savings predict advance stop propose fuel budget s
    let output := serial predict advance stop s budget
    extra.length ≤ output.1.length ∧ (extra.length < output.1.length ↔ 0 < extra.sum) := by
  have eq := accounting predict advance stop propose fuel budget s
  rw [decode_exact predict advance stop propose budget fuel s h] at eq
  dsimp at eq ⊢
  omega

-- Uniform, positive serial cost c. The total added cost includes drafting,
-- wider target calls, rollback, transfers and synchronization. A reduction
-- in calls becomes a time saving exactly under this inequality.
theorem break_even (fuel budget : Nat) (s : S) (h : budget ≤ fuel)
    (c overhead : Nat) :
    let extra := savings predict advance stop propose fuel budget s
    let tokens := (serial predict advance stop s budget).1.length
    extra.length * c + overhead < tokens * c ↔ overhead < extra.sum * c := by
  have eq := accounting predict advance stop propose fuel budget s
  rw [decode_exact predict advance stop propose budget fuel s h] at eq
  dsimp at eq ⊢
  rw [eq, Nat.add_mul]
  omega

-- For arbitrary nonuniform timings, exact integer tests are possible.
-- Token count cancels in the ratio when both measurements decode the same
-- positive number of tokens. Durations can be in any common unit.
theorem matched_throughput (tokens oldTime newTime num den : Nat) (h : 0 < tokens) :
    num * newTime < den * oldTime ↔
      num * (tokens * newTime) < den * (tokens * oldTime) := by
  rw [Nat.mul_left_comm num, Nat.mul_left_comm den]
  exact (Nat.mul_lt_mul_left h).symm

-- Both printed values are rounded to the nearest 0.01 tokens per second.
-- Work in units of 0.001. This certifies the reported median ratio only.
theorem pi_measured (plain mtp : Nat) (a : plain ≤ 48315) (b : 100385 ≤ mtp) :
    207 * plain < 100 * mtp := by omega

-- Same bounding argument for microseconds rounded to three decimals,
-- using picoseconds. These are two kernel measurements, not decode rates.
theorem key_measured (shortOld shortNew fullOld fullNew : Nat)
    (a : 10065500 ≤ shortOld) (b : shortNew ≤ 9508500)
    (c : 13477500 ≤ fullOld) (d : fullNew ≤ 11890500) :
    100 * shortNew < 95 * shortOld ∧ 100 * fullNew < 89 * fullOld := by omega

-- Double the durations before applying the half-unit rounding bound.
-- For sums of multiple printed times allow one half-unit per addend.
-- The Cartesian product covers every measured pair, even after reordering.
def timingCheck (old new : List Nat) (num den : Nat) (count : Nat := 5)
    (addends : Nat := 1) : Bool :=
  old.length == count && new.length == count && 0 < den &&
    old.all fun x => new.all fun y =>
      0 < y && num * (2 * y + addends) < den * (2 * x - addends)

theorem timing_sound {old new : List Nat} {num den count addends : Nat}
    (ok : timingCheck old new num den count addends)
    {x y : Nat} (hx : x ∈ old) (hy : y ∈ new) :
    old.length = count ∧ new.length = count ∧ 0 < den ∧ 0 < y ∧
    num * (2 * y + addends) < den * (2 * x - addends) := by
  simp only [timingCheck, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
             List.all_eq_true] at ok
  exact ⟨ok.1.1.1, ok.1.1.2, ok.1.2, ok.2 x hx y hy⟩

-- k is a positive refinement of one half of the printed unit. This assumes
-- the clock readings, rounding convention and equal positive work.
theorem timed_pair {old new : List Nat} {num den count addends : Nat}
    (ok : timingCheck old new num den count addends)
    {x y : Nat} (hx : x ∈ old) (hy : y ∈ new)
    {a b k tokens : Nat} (hk : 0 < k) (ht : 0 < tokens)
    (ha : (2*x-addends)*k ≤ a) (hb : b ≤ (2*y+addends)*k) :
    num * (tokens * b) < den * (tokens * a) := by
  have bound := (timing_sound ok hx hy).2.2.2.2
  apply (matched_throughput tokens a b num den ht).mp
  calc
    num * b ≤ num * ((2*y+addends)*k) := Nat.mul_le_mul_left _ hb
    _ < den * ((2*x-addends)*k) := by
      rw [← Nat.mul_assoc, ← Nat.mul_assoc den]
      exact (Nat.mul_lt_mul_right hk).mpr bound
    _ ≤ den * a := Nat.mul_le_mul_left _ ha

end Work
