import Std

/-!
The two atomic passes in moe_group_tokens_by_expert_kernel can run in
different orders. The list in the second pass is any serialization of
the per-expert atomic increments. Each entry stands for a token-slot
assignment, including repeated uses of the same expert. Only IDs in the
configured range may reach the grouped GEMMs.
-/
namespace Routing

def count (xs : List Nat) (e : Nat) : Nat := (xs.filter (· == e)).length

def offset (xs : List Nat) (e : Nat) : Nat := (xs.filter (· < e)).length

theorem counts (xs ys : List Nat) (h : xs.Perm ys) (e : Nat) :
    count xs e = count ys e ∧ offset xs e = offset ys e :=
  ⟨(h.filter _).length_eq, (h.filter _).length_eq⟩

theorem step (xs : List Nat) (e : Nat) :
    offset xs (e+1) = offset xs e + count xs e := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [offset, count, List.filter_cons, decide_eq_true_eq, beq_iff_eq] at *
    split <;> split <;> split <;> (try simp only [List.length_cons]) <;> omega

theorem ordered (xs : List Nat) (a b : Nat) (le : a ≤ b) :
    offset xs a ≤ offset xs b := by
  induction le with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [step]; omega

theorem sentinel (xs : List Nat) (experts : Nat)
    (valid : ∀ e ∈ xs, e < experts) : offset xs experts = xs.length := by
  have h : xs.filter (· < experts) = xs := by
    apply List.filter_eq_self.mpr
    intro e mem
    exact decide_eq_true (valid e mem)
  simp [offset, h]

theorem publish_last (lane : Fin 256) (pass : Nat) :
    lane.val + 256 * pass = 256 ↔ lane.val = 0 ∧ pass = 1 := by omega

-- The rank returned by atomicAdd is the number of earlier increments
-- in that bucket, regardless of the warp that executes the instruction.
theorem rank_bound (pre post : List Nat) (e : Nat) :
    count pre e < count (pre ++ e :: post) e := by
  simp [count, List.filter_append]

theorem covered (xs : List Nat) (e i : Nat) (h : i < count xs e) :
    ∃ pre post, xs = pre ++ e :: post ∧ count pre e = i := by
  induction xs generalizing i with
  | nil => simp [count] at h
  | cons x xs ih =>
    by_cases hx : x = e
    · subst x
      cases i with
      | zero => exact ⟨[], xs, rfl, rfl⟩
      | succ i =>
        have hi : i < count xs e := by simpa [count] using h
        obtain ⟨pre, post, eq, rank⟩ := ih i hi
        exact ⟨e :: pre, post, by simp [eq], by simp [count] at *; omega⟩
    · have hi : i < count xs e := by simpa [count, hx] using h
      obtain ⟨pre, post, eq, rank⟩ := ih i hi
      exact ⟨x :: pre, post, by simp [eq], by simpa [count, hx] using rank⟩

def slot (xs : List Nat) (e : Nat) (pre : List Nat) := offset xs e + count pre e

theorem in_bucket (xs pre post : List Nat) (e : Nat) (perm : xs.Perm (pre ++ e :: post)) :
    offset xs e ≤ slot xs e pre ∧ slot xs e pre < offset xs (e+1) := by
  rw [step, slot, (counts _ _ perm e).1]
  have := rank_bound pre post e
  omega

theorem no_conflict (xs pre middle post : List Nat) (e f : Nat)
    (perm : xs.Perm (pre ++ e :: (middle ++ f :: post))) :
    slot xs e pre ≠ slot xs f (pre ++ e :: middle) := by
  have a := in_bucket _ _ _ _ perm
  have other : xs.Perm ((pre ++ e :: middle) ++ f :: post) := by simpa using perm
  have b := in_bucket _ _ _ _ other
  by_cases eq : e = f
  · subst f
    have := rank_bound pre middle e
    unfold slot
    omega
  · by_cases le : e < f
    · have := ordered xs (e+1) f le
      omega
    · have := ordered xs (f+1) e (by omega)
      omega

-- Stage 2 writes each partial result using the original token-slot
-- index. Stage 3 reads those slots in k order. No associativity of
-- floating-point addition is needed when the partials are unchanged.
variable {A B : Type}

def scatter (value : Nat → A) (start : Nat → A) : List Nat → Nat → A
  | [] => start
  | i :: rest => scatter value (fun j => if j = i then value i else start j) rest

theorem read (value start : Nat → A) (jobs : List Nat) (j : Nat) :
    scatter value start jobs j = if j ∈ jobs then value j else start j := by
  induction jobs generalizing start with
  | nil => simp [scatter]
  | cons i jobs ih =>
    rw [scatter, ih]
    by_cases eq : j = i <;> simp [eq]

theorem reduce (value start : Nat → A) (jobs order : List Nat)
    (present : ∀ i ∈ order, i ∈ jobs) (add : B → A → B) (seed : B) :
    (order.map (scatter value start jobs)).foldl add seed =
    (order.map value).foldl add seed := by
  have same : order.map (scatter value start jobs) = order.map value := by
    apply List.map_congr_left
    intro i hi
    rw [read, if_pos (present i hi)]
  rw [same]

end Routing
