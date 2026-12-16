import Std

/-!
Exact one-position law for speculative rejection sampling (Qwen MTP,
DFlash and point proposals such as suffix and Inkling DSpark). Each pair
is a target and proposal mass for one vocabulary ID, expressed in a common
integer unit. This models rational probabilities of arbitrary precision.
It does not assume identical random draws across different samplers.
-/
namespace Sampling

abbrev Mass := Nat × Nat

def accepted (m : Mass) := min m.1 m.2
def rejected (m : Mass) := m.2 - m.1
def residual (m : Mass) := m.1 - m.2

def total (f : Mass → Nat) (row : List Mass) := (row.map f).sum

-- A draw of this ID represents one of q equally likely tickets. Test
-- ticket < p. In particular no zero-probability draft can be drawn.
theorem accept_count (p q : Nat) :
    ((List.range q).filter (fun ticket => decide (ticket < p))).length =
      accepted (p, q) := by
  unfold accepted
  induction q with
  | zero => simp
  | succ q ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases h : q < p <;> simp [h] <;> omega

theorem split_target (m : Mass) : accepted m + residual m = m.1 := by
  unfold accepted residual
  omega

theorem split_draft (m : Mass) : accepted m + rejected m = m.2 := by
  unfold accepted rejected
  omega

theorem conserve (row : List Mass) :
    total Prod.fst row = total accepted row + total residual row ∧
    total Prod.snd row = total accepted row + total rejected row := by
  induction row with
  | nil => simp [total]
  | cons m row ih =>
    have := split_target m
    have := split_draft m
    simp only [total, List.map_cons, List.sum_cons] at *
    omega

theorem balance (row : List Mass) (normalized : total Prod.fst row = total Prod.snd row) :
    total residual row = total rejected row := by
  have := conserve row
  omega

-- If R = total residual is nonzero, pair each draft ticket with one
-- of R independent uniform residual tickets. An accepted token ignores
-- the second ticket. A rejected proposal uses that ticket to choose the
-- correction. Divide both sides by (total target mass * R).
theorem marginal (row : List Mass) (m : Mass)
    (normalized : total Prod.fst row = total Prod.snd row) :
    accepted m * total residual row + total rejected row * residual m =
      m.1 * total residual row := by
  rw [← balance _ normalized, Nat.mul_comm (total residual row), ← Nat.add_mul, split_target]

theorem le_total (f : Mass → Nat) (row : List Mass) (m : Mass) (present : m ∈ row) :
    f m ≤ total f row := by
  induction row with
  | nil => simp at present
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    rcases List.mem_cons.mp present with rfl | h
    · omega
    · have := ih h
      omega

-- The degenerate case never needs to draw from an empty correction row.
theorem no_rejection (row : List Mass) (normalized : total Prod.fst row = total Prod.snd row)
    (empty : total residual row = 0) (m : Mass) (present : m ∈ row) :
    total rejected row = 0 ∧ accepted m = m.1 := by
  refine ⟨(balance _ normalized).symm.trans empty, ?_⟩
  have h : residual m ≤ total residual row := by
    exact le_total _ _ _ present
  have := split_target m
  omega

-- Point proposal at draft ID d. At d all accepted mass is p(d) and the
-- residual is zero. At every other ID the residual is its entire p(i).
theorem point (p mass : Nat) (h : p ≤ mass) :
    accepted (p, mass) = p ∧ residual (p, mass) = 0 ∧
    accepted (p, 0) = 0 ∧ residual (p, 0) = p := by
  simp [accepted, residual, Nat.min_eq_left h, Nat.sub_eq_zero_of_le h]

end Sampling
