import Std

/-! Logical KV addresses, resident prefixes and independent worker states.
    Allocation bounds, correct snapshot copies, stream dependencies and
    equality of all input metadata are implementation obligations. -/
namespace Memory

variable {A S : Type}

-- resolve_kv_slot in qwen4/src/kernels.cu. Qwen uses a 16-token page.
def slot (size : Nat) (table : Nat → Nat) (pos : Nat) :=
  table (pos / size) * size + pos % size

theorem flat (size pos : Nat) : slot size id pos = pos := by
  simpa [slot, Nat.mul_comm] using Nat.div_add_mod pos size

theorem address (size : Nat) (pos : Nat) (table : Nat → Nat) (h : size > 0) :
    slot size table pos / size = table (pos / size) ∧
    slot size table pos % size = pos % size := by
  unfold slot
  rw [Nat.mul_comm _ size, Nat.mul_add_div h, Nat.div_eq_of_lt (Nat.mod_lt _ h),
      Nat.mul_add_mod, Nat.mod_eq_of_lt (Nat.mod_lt _ h), Nat.add_zero]
  exact ⟨rfl, rfl⟩

theorem no_alias (size i j : Nat) (table : Nat → Nat) (h : size > 0)
    (unique : table (i / size) = table (j / size) → i / size = j / size)
    (eq : slot size table i = slot size table j) : i = j := by
  obtain ⟨p, o⟩ := address size i table h
  rw [eq, (address size j table h).1] at p
  rw [eq, (address size j table h).2] at o
  have same := unique p.symm
  calc
    i = size * (i / size) + i % size := (Nat.div_add_mod i size).symm
    _ = j := by rw [same, ← o, Nat.div_add_mod]

theorem separate_pools (size i j : Nat) (a b : Nat → Nat) (h : size > 0)
    (apart : a (i / size) ≠ b (j / size)) : slot size a i ≠ slot size b j := by
  intro eq
  apply apart
  rw [← (address size i a h).1, eq, (address size j b h).1]

-- The request handler keeps at least one suffix token for fresh logits.
def boundary (n size : Nat) := (n - 1) / size * size

theorem boundary_safe (n size : Nat) (hn : 0 < n) (hs : 0 < size) :
    boundary n size < n ∧ n ≤ boundary n size + size := by
  have a := Nat.div_mul_le_self (n - 1) size
  have b := Nat.div_add_mod (n - 1) size
  rw [Nat.mul_comm] at b
  have c := Nat.mod_lt (n - 1) hs
  unfold boundary
  omega

-- 'step' may depend on the entire chunk and its shape. This covers
-- non-associative kernels for which a split inside a chunk can change bits.
def prefill (size : Nat) (step : S → List A → S) (state : S) (xs : List A) : S :=
  if _ : size > 0 ∧ xs.length > 0 then
    prefill size step (step state (xs.take size)) (xs.drop size)
  else state
termination_by xs.length
decreasing_by simp; omega

theorem aligned (size : Nat) (hs : size > 0) (step : S → List A → S)
    (n : Nat) (state : S) (xs : List A) (h : n * size ≤ xs.length) :
    prefill size step state xs =
      prefill size step (prefill size step state (xs.take (n * size))) (xs.drop (n * size)) := by
  induction n generalizing state xs with
  | zero =>
    simp only [Nat.zero_mul, List.take_zero, List.drop_zero]
    rw [prefill.eq_1 size step state []]
    simp
  | succ n ih =>
    rw [Nat.succ_mul, Nat.add_comm _ size] at h ⊢
    rw [prefill.eq_1 size step state xs, prefill.eq_1 size step state (xs.take _)]
    rw [dif_pos ⟨hs, by omega⟩, dif_pos ⟨hs, by simp; omega⟩,
        List.take_take, Nat.min_eq_left (by omega), List.drop_take, Nat.add_sub_cancel_left]
    rw [ih (step state (xs.take size)) (xs.drop size) (by simp; omega), List.drop_drop]

-- The old and new suffixes can differ. Only chunk identity and the
-- captured state at that same boundary enter the replay.
theorem changed_suffix (size : Nat) (hs : size > 0) (step : S → List A → S)
    (n : Nat) (state : S) (old fresh : List A) (h : n * size ≤ fresh.length)
    (hit : old.take (n * size) = fresh.take (n * size)) :
    prefill size step (prefill size step state (old.take (n * size))) (fresh.drop (n * size))
      = prefill size step state fresh := by
  rw [hit]
  exact (aligned size hs step n state fresh h).symm

-- Model one update of an indexed state store. Disjoint writes commute
-- and any interleaving projects to the corresponding serial worker log.
def run (step : S → A → S) (initial : Nat → S) (events : List (Nat × A)) : Nat → S :=
  events.foldl (fun mem e k => if e.1 = k then step (mem k) e.2 else mem k) initial

theorem project_worker (step : S → A → S) (initial : Nat → S)
    (events : List (Nat × A)) (worker : Nat) :
    run step initial events worker =
      ((events.filter (fun e => e.1 == worker)).map Prod.snd).foldl step (initial worker) := by
  induction events generalizing initial with
  | nil => rfl
  | cons e es ih =>
    unfold run at *
    rw [List.foldl_cons, ih]
    by_cases eq : e.1 = worker <;> simp [eq]

end Memory
