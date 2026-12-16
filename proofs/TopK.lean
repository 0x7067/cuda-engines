import Selection

/-! The repeated unsigned max / zero-out loop in dflash2_topk16_kernel.
    Positive keys include a unique tie-breaker. Zero padding can repeat.
    The two-stage theorem uses a common order for the sorted scratch
    elements. The final lemmas justify ordering equal ranks by scratch
    index when each slice uses increasing offsets for its ties. -/
namespace TopK
open Selection

def winner (xs : List Nat) := xs.foldr max 0
def clear (w : Nat) (xs : List Nat) := xs.map (fun v => if v = w then 0 else v)
def distinct (xs : List Nat) := ∀ w : Nat, 0 < w → xs.count w ≤ 1

def reduce : Nat → List Nat → List Nat
  | 0, _ => []
  | k+1, xs => winner xs :: reduce k (clear (winner xs) xs)

theorem winner_le {xs : List Nat} {b : Nat} :
    winner xs ≤ b ↔ ∀ x ∈ xs, x ≤ b := by
  induction xs <;> simp_all [winner, Nat.max_le]

theorem member {xs : List Nat} (h : 0 < winner xs) : winner xs ∈ xs := by
  induction xs with
  | nil => simp [winner] at h
  | cons x xs ih =>
    change 0 < max x (winner xs) at h
    change max x (winner xs) ∈ x :: xs
    by_cases le : winner xs ≤ x
    · simp [Nat.max_eq_left le]
    · rw [Nat.max_eq_right (by omega)]
      exact List.mem_cons_of_mem _ (ih (by omega))

theorem count_le (xs : List Nat) (w v : Nat) (hv : 0 < v) :
    (clear w xs).count v ≤ xs.count v := by
  induction xs with
  | nil => simp [clear]
  | cons x xs ih =>
    change ((if x = w then 0 else x) :: clear w xs).count v ≤ _
    by_cases h : x = w <;> simp [List.count_cons, h, Nat.ne_of_lt hv] <;> omega

theorem clear_hits (xs : List Nat) {w t : Nat} (pos : 0 < t) (ge : t ≤ w) :
    hits t (clear w xs) + xs.count w = hits t xs := by
  induction xs with
  | nil => simp [hits, clear]
  | cons x xs ih =>
    change hits t ((if x = w then 0 else x) :: clear w xs) + _ = _
    by_cases eq : x = w
    · simp [hits, List.count_cons, eq, ge, Nat.not_le_of_lt pos] at ih ⊢
      omega
    · by_cases hx : t ≤ x <;> simp [hits, List.count_cons, eq, hx] at ih ⊢ <;> omega

theorem length (xs : List Nat) (k : Nat) : (reduce k xs).length = k := by
  induction k generalizing xs <;> simp_all [reduce]

theorem bounded (xs : List Nat) (k b : Nat) (h : winner xs ≤ b) :
    ∀ x ∈ reduce k xs, x ≤ b := by
  induction k generalizing xs with
  | zero => simp [reduce]
  | succ k ih =>
    rw [reduce, List.forall_mem_cons]
    refine ⟨h, ih _ (winner_le.mpr ?_)⟩
    intro x hx
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
    split
    · omega
    · exact winner_le.mp h _ hv

theorem sorted (xs : List Nat) (k : Nat) : (reduce k xs).Pairwise (· ≥ ·) := by
  induction k generalizing xs with
  | zero => simp [reduce]
  | succ k ih =>
    rw [reduce, List.pairwise_cons]
    refine ⟨?_, ih _⟩
    intro x hx
    exact bounded xs (k+1) (winner xs) (Nat.le_refl _) x (by simp [reduce, hx])

theorem exact_hits (t k : Nat) (xs : List Nat) (pos : 0 < t) (h : distinct xs) :
    hits t (reduce k xs) = min k (hits t xs) := by
  induction k generalizing xs with
  | zero => simp [reduce, hits]
  | succ k ih =>
    have next : distinct (clear (winner xs) xs) :=
      fun v hv => Nat.le_trans (count_le _ _ _ hv) (h v hv)
    specialize ih _ next
    by_cases ge : t ≤ winner xs
    · have cnt := h (winner xs) (by omega)
      have one := List.count_pos_iff.mpr (member (xs := xs) (by omega))
      have removed := clear_hits xs pos ge
      rw [reduce, show hits t (winner xs :: reduce k (clear (winner xs) xs)) =
          hits t (reduce k (clear (winner xs) xs)) + 1 from by simp [hits, ge]]
      omega
    · have empty (ys : List Nat) (le : ∀ x ∈ ys, x ≤ winner xs) : hits t ys = 0 := by
        unfold hits
        rw [List.filter_eq_nil_iff.mpr]
        · rfl
        · intro y hy
          have := le y hy
          simp; omega
      rw [empty _ (bounded xs _ _ (by omega)), empty xs (winner_le.mp (Nat.le_refl _))]
      simp

theorem shortlist (t k : Nat) (chunks : List (List Nat)) (pos : 0 < t)
    (h : ∀ xs ∈ chunks, distinct xs) :
    min k (hits t (chunks.map (reduce k)).flatten) = min k (hits t chunks.flatten) := by
  induction chunks with
  | nil => simp
  | cons xs rest ih =>
    have head := h xs (by simp)
    specialize ih (fun ys hy => h ys (by simp [hy]))
    rw [List.map_cons, List.flatten_cons, List.flatten_cons, hits_append, hits_append,
        exact_hits _ _ _ pos head]
    omega

theorem multiplicity (xs : List Nat) (v : Nat) :
    hits v xs = xs.count v + hits (v+1) xs := by
  induction xs with
  | nil => simp [hits]
  | cons x xs ih =>
    rcases Nat.lt_trichotomy x v with lt | eq | gt
    · simp [hits, List.count_cons, Nat.ne_of_lt lt, Nat.not_le_of_lt lt,
        show ¬v + 1 ≤ x from by omega] at ih ⊢
      exact ih
    · simp [hits, List.count_cons, eq] at ih ⊢
      omega
    · simp [hits, List.count_cons, Nat.ne_of_gt gt, Nat.le_of_lt gt, show v + 1 ≤ x from by omega] at ih ⊢
      omega

theorem kept_count (v k : Nat) (chunks : List (List Nat)) (pos : 0 < v)
    (h : ∀ xs ∈ chunks, distinct xs) :
    (chunks.map (reduce k)).flatten.count v ≤ chunks.flatten.count v := by
  induction chunks with
  | nil => simp
  | cons xs rest ih =>
    have head := h xs (by simp)
    specialize ih (fun ys hy => h ys (by simp [hy]))
    have a := exact_hits v k xs pos head
    have b := exact_hits (v+1) k xs (by omega) head
    have c := multiplicity (reduce k xs) v
    have d := multiplicity xs v
    rw [List.map_cons, List.flatten_cons, List.flatten_cons, List.count_append, List.count_append]
    omega

-- Exact ordered outputs, including any zero padding, for arbitrary k,
-- arbitrary input order and arbitrary slice sizes. The precondition is
-- satisfied by unique nonzero keys in a common global ordering.
theorem two_pass (k : Nat) (chunks : List (List Nat))
    (each : ∀ xs ∈ chunks, distinct xs) (all : distinct chunks.flatten) :
    reduce k (chunks.map (reduce k)).flatten = reduce k chunks.flatten := by
  have kept : distinct (chunks.map (reduce k)).flatten :=
    fun v pos => Nat.le_trans (kept_count v k chunks pos each) (all v pos)
  refine List.ext_getElem (by rw [length, length]) ?_
  intro i hi hj
  have same (t : Nat) (pos : 0 < t) :
      t ≤ (reduce k (chunks.map (reduce k)).flatten)[i] ↔
      t ≤ (reduce k chunks.flatten)[i] := by
    rw [slot _ _ _ (sorted _ _) hi, slot _ _ _ (sorted _ _) hj,
        exact_hits _ _ _ pos kept, exact_hits _ _ _ pos all, shortlist _ _ _ pos each]
  apply Nat.le_antisymm
  · apply Nat.le_of_not_gt
    intro lt
    have := (same _ (Nat.lt_of_le_of_lt (Nat.zero_le _) lt)).mp (Nat.le_refl _)
    omega
  · apply Nat.le_of_not_gt
    intro lt
    have := (same _ (Nat.lt_of_le_of_lt (Nat.zero_le _) lt)).mpr (Nat.le_refl _)
    omega

def start (vocab slice : Nat) := slice * vocab / 64
def token (vocab slotIndex offset : Nat) := start vocab (slotIndex / 16) + offset

theorem slice_bound (vocab slice items : Nat) (h : vocab ≤ 64 * 256 * items) :
    start vocab (slice+1) ≤ start vocab slice + 256 * items := by
  unfold start
  rw [Nat.succ_mul]
  omega

theorem earlier (vocab i j a b : Nat) (order : i < j)
    (fits : token vocab i a < start vocab (i / 16 + 1))
    (ties : i / 16 = j / 16 → a < b) : token vocab i a < token vocab j b := by
  by_cases eq : i / 16 = j / 16
  · unfold token
    rw [eq]
    exact Nat.add_lt_add_left (ties eq) _
  have step : i / 16 + 1 ≤ j / 16 := by omega
  have le : start vocab (i / 16 + 1) ≤ start vocab (j / 16) :=
    by have := Nat.mul_le_mul_right vocab step; unfold start; omega
  unfold token at *
  unfold start at *
  omega

theorem scratch (slice slotIndex : Nat) (hs : slice < 64) (hi : slotIndex < 16) :
    (slice * 16 + slotIndex) / 16 = slice ∧ slice * 16 + slotIndex < 1024 := by omega

end TopK
