import Std

/-!
Rollback of convolution, GDN and captured rows, independently of the
proposal strategy. Values may be raw bits. Index arithmetic is over natural
numbers, assuming valid allocations and no overflow in the CUDA offsets.
-/
namespace Rollback

variable {A R I : Type}

-- One channel in the serial convolution. old is in chronological order.
def shift (old : List A) (x : A) := (old ++ [x]).drop 1

theorem shift_history (old rows : List A) :
    rows.foldl shift old = (old ++ rows).drop rows.length := by
  induction rows generalizing old with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih]
    unfold shift
    rw [← List.drop_append_of_le_length (by simp : 1 ≤ (old ++ [x]).length),
      List.drop_drop, List.append_assoc, Nat.add_comm]
    simp

-- Inkling reads taps keep..keep+2 out of a history of 3 + 8.
-- No rejected input can occur in the restored window.
theorem history_window (old rows : List A) (keep : Nat) (h : keep ≤ rows.length) :
    ((old ++ rows).drop keep).take old.length = (rows.take keep).foldl shift old := by
  rw [shift_history, List.length_take, Nat.min_eq_left h]
  apply List.ext_getElem?
  intro i
  rw [List.getElem?_take, List.getElem?_drop, List.getElem?_drop,
      List.getElem?_append, List.getElem?_append, List.getElem?_take]
  split
  · split <;> first | rfl | rw [if_pos (by omega)]
  · rw [if_neg (by omega), if_neg (by omega)]

-- Qwen4's two sources, including PLE with a longer state. When the
-- input aliases the output, any old cell read is at index >= i. Earlier
-- stores to [0,i) cannot clobber it.
theorem compact_cell (old rows : List A) (keep i : Nat)
    (hk : keep ≤ rows.length) (hi : i < old.length) :
    ((rows.take keep).foldl shift old)[i]? =
      if keep + i < old.length then old[keep+i]? else rows[keep+i-old.length]? := by
  rw [← history_window old rows keep hk, List.getElem?_take_of_lt hi,
    List.getElem?_drop, List.getElem?_append]

def write (mem : Nat → A) (i : Nat) (v : A) (j : Nat) := if j = i then v else mem j

-- Explicitly model the ascending stores in commit_compact_conv_kernel.
def inPlace (old raw : Nat → A) (width keep : Nat) : Nat → Nat → A
  | 0 => old
  | i+1 =>
    let mem := inPlace old raw width keep i
    write mem i (if keep + i < width then mem (keep+i) else raw (keep+i-width))

theorem alias_safe (old raw : Nat → A) (width keep doneCount i : Nat) :
    inPlace old raw width keep doneCount i =
      if i < doneCount then
        if keep + i < width then old (keep+i) else raw (keep+i-width)
      else old i := by
  induction doneCount generalizing i with
  | zero => simp [inPlace]
  | succ n ih =>
    rw [inPlace]
    simp only [write, ih]
    by_cases e : i = n
    · subst i
      simp [show ¬keep + n < n by omega]
    · simp only [if_neg e, show (i < n + 1) = (i < n) by exact propext (by omega)]

-- Parallelize over state cells, keeping the recurrence in temporal order.
-- update can be a rounded multiply followed by FMA. No associativity,
-- distributivity or change in rounding is assumed.
theorem replay_cell (update : I → A → R → A) (start : I → A)
    (rows : List R) (i : I) :
    (rows.foldl (fun state row j => update j (state j) row) start) i =
      rows.foldl (update i) (start i) := by
  induction rows generalizing start with
  | nil => rfl
  | cons r rs ih => exact ih (fun j => update j (start j) r)

theorem compact_replay (update : I → A → R → A) (start : I → A)
    (kept rejected : List R) (i : I) :
    ((kept ++ rejected).take kept.length).foldl (update i) (start i) =
      (kept.foldl (fun state row j => update j (state j) row) start) i := by
  rw [List.take_left, replay_cell]

-- Histories are pitched by capacity, even when few proposals matched.
theorem layer_isolation (layer other capacity keep row : Nat)
    (h : layer < other) (fit : keep ≤ capacity) (live : row < keep) :
    layer * capacity + row < other * capacity := by
  have := Nat.mul_le_mul_right capacity h
  rw [Nat.succ_mul] at this
  omega

-- Qwen4's two K rows per CTA. No two threads write the same row.
theorem two_rows (block lane block' lane' : Nat) (a : lane < 2) (b : lane' < 2) :
    block * 2 + lane = block' * 2 + lane' ↔ block = block' ∧ lane = lane' := by
  omega

-- Qwen4 draft_limit reserves one pending token at generation and
-- thinking boundaries. The outer loop handles a reached limit separately.
def draftLimit (remaining : Nat) := min 7 (remaining - 1)

theorem limit_safe (remaining used budget : Nat) (hr : remaining > 0)
    (hb : used < budget) :
    let depth := draftLimit (min remaining (budget - used))
    depth + 1 ≤ remaining ∧ used + depth + 1 ≤ budget ∧ depth + 1 ≤ 8 := by
  unfold draftLimit
  omega

end Rollback
