import Std

/-!
A rate printed to one decimal has endpoints 2r−1 and 2r+1 in
twentieths of a token per second. At equal token counts, the total
duration is proportional to the SUM of reciprocals. Round outwards
using integer arithmetic. The input observations are assumptions.
-/
namespace Rates

-- For each prompt, the unknown time t and positive scale k satisfy
-- (2r−1)t ≤ k*unit ≤ (2r+1)t. k absorbs the common work and time unit.
def unit : Nat := 10^12
def low (r : Nat) := unit / (2*r+1)
def high (r : Nat) := unit / (2*r-1) + 1

def possible (k r t : Nat) : Prop :=
  0 < r ∧ (2*r-1)*t ≤ k*unit ∧ k*unit ≤ (2*r+1)*t

theorem interval {k r t : Nat} (h : possible k r t) :
    k * low r ≤ t ∧ t ≤ k * high r := by
  obtain ⟨pos, left, right⟩ := h
  constructor
  · apply (Nat.mul_le_mul_left_iff (by omega : 0 < 2*r+1)).mp
    rw [Nat.mul_left_comm]
    exact Nat.le_trans (Nat.mul_le_mul_left k (Nat.mul_div_le unit (2*r+1))) right
  · apply (Nat.mul_le_mul_left_iff (by omega : 0 < 2*r-1)).mp
    rw [Nat.mul_left_comm]
    refine Nat.le_trans left (Nat.mul_le_mul_left k ?_)
    unfold high
    rw [Nat.mul_comm, Nat.succ_mul]
    have bound := Nat.div_add_mod unit (2*r-1)
    rw [Nat.mul_comm] at bound
    have := Nat.mod_lt unit (by omega : 0 < 2*r-1)
    omega

def group (k : Nat) : List Nat → Nat → Prop
  | [], time => time = 0
  | r::rs, time => ∃ t rest, time = t + rest ∧ possible k r t ∧ group k rs rest

theorem total {k time : Nat} {rs : List Nat} (h : group k rs time) :
    k * (rs.map low).sum ≤ time ∧ time ≤ k * (rs.map high).sum := by
  induction rs generalizing time with
  | nil => rw [group] at h; simp [h]
  | cons r rs ih =>
    obtain ⟨t, remaining, rfl, pt, rest⟩ := h
    have a := interval pt
    have b := ih rest
    simp only [List.map_cons, List.sum_cons, Nat.mul_add]
    omega

def beats (old new : List Nat) (n d : Nat) : Bool :=
  !old.isEmpty && old.length == new.length && old.all (· > 0) && new.all (· > 0) &&
  0 < d && n * (new.map high).sum < d * (old.map low).sum

theorem aggregate {old new : List Nat} {k a b n d : Nat}
    (ok : beats old new n d) (hk : 0 < k)
    (src : group k old a) (dst : group k new b) : n * b < d * a := by
  simp only [beats, Bool.and_eq_true, decide_eq_true_eq] at ok
  calc
    n * b ≤ n * (k * (new.map high).sum) := Nat.mul_le_mul_left _ (total dst).2
    _ < d * (k * (old.map low).sum) := by
      rw [Nat.mul_left_comm, Nat.mul_left_comm d]
      exact (Nat.mul_lt_mul_left hk).mpr ok.2
    _ ≤ d * a := Nat.mul_le_mul_left _ (total src).1

end Rates
