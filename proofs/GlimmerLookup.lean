import Std

/-!
The pinned llama.cpp common_ngram_simple_draft caps its copy by the
remaining history, then rejects fewer than N available tokens. Model the
length gate after a match, before any server-side budget clipping.
-/
namespace GlimmerLookup

def proposal (n m available : Nat) : Nat :=
  if min m available < n then 0 else min m available

theorem active_iff (n m available : Nat) (positive : 0 < n) :
    0 < proposal n m available ↔ n ≤ m ∧ n ≤ available := by
  unfold proposal
  split <;> omega

theorem impossible_short (available : Nat) : proposal 4 3 available = 0 := by
  unfold proposal
  split <;> omega

theorem repeat_size (available : Nat) :
    proposal 16 16 available = if 16 ≤ available then 16 else 0 := by
  unfold proposal
  split <;> split <;> omega

-- Cost in target forward passes, conditional on acceptance. The existing
-- Speculative.decode_exact theorem requires serial-equivalent target rows.
theorem saved_steps (accepted : List Nat) :
    (accepted.map (· + 1)).sum = accepted.length + accepted.sum := by
  induction accepted with
  | nil => rfl
  | cons a as ih => simp only [List.map, List.sum_cons, List.length_cons, ih]; omega

end GlimmerLookup
