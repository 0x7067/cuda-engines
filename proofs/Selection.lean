import Std

/-!
Reduction and shortlist contracts for BF16 argmax, draft top-16 and QSA.
Assume that float scores have been mapped to order-preserving ranks.
In argmax, rank 0 and index 0 are the all-invalid fallback. Out-of-order
block arrivals are modeled by a permutation of the successful reductions.
-/
namespace Selection

abbrev Hit := Nat × Nat

def better (a b : Hit) : Hit :=
  if b.1 > a.1 ∨ (b.1 = a.1 ∧ b.2 < a.2) then b else a

theorem comm (a b : Hit) : better a b = better b a := by
  unfold better
  split <;> split <;> first | rfl | (apply Prod.ext <;> omega)

theorem assoc (a b c : Hit) : better (better a b) c = better a (better b c) := by
  unfold better
  repeat' split
  all_goals first | rfl | (apply Prod.ext <;> omega)

theorem zero (x : Hit) (valid : 0 < x.1 ∨ x = (0, 0)) :
    better (0, 0) x = x := by
  rcases valid with h | rfl
  · exact if_pos (Or.inl h)
  · rfl

theorem blocks (xs ys : List Hit) (acc : Hit) :
    (xs ++ ys).foldr better acc = xs.foldr better (ys.foldr better acc) :=
  List.foldr_append

theorem order (xs ys : List Hit) (h : xs.Perm ys) (acc : Hit) :
    xs.foldr better acc = ys.foldr better acc := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y xs => simp only [List.foldr_cons, ← assoc, comm y x]
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

-- For every threshold t compare the number of hits, capped at the
-- requested k. This characterizes the entire sorted top-k, including
-- multiplicities. A rank may encode a deterministic secondary index.
def hits (t : Nat) (xs : List Nat) := (xs.filter (fun x => decide (t ≤ x))).length

theorem hits_append (t : Nat) (xs ys : List Nat) :
    hits t (xs ++ ys) = hits t xs + hits t ys := by
  simp [hits]

theorem hits_perm (t : Nat) {xs ys : List Nat} (h : xs.Perm ys) :
    hits t xs = hits t ys :=
  (h.filter _).length_eq

theorem local_top (t k : Nat) (xs : List Nat) (sorted : xs.Pairwise (· ≥ ·)) :
    hits t (xs.take k) = min k (hits t xs) := by
  induction xs generalizing k with
  | nil => simp [hits]
  | cons x xs ih =>
    obtain ⟨all, tail⟩ := List.pairwise_cons.mp sorted
    cases k with
    | zero => simp [hits]
    | succ k =>
      by_cases hx : t ≤ x
      · have step := ih k tail
        simp only [hits, List.take_succ_cons, List.filter_cons, decide_eq_true_eq,
          if_pos hx, List.length_cons] at *
        omega
      · have empty : hits t xs = 0 := by
          apply Nat.eq_zero_of_le_zero
          unfold hits
          rw [List.filter_eq_nil_iff.mpr]
          · simp
          · intro y hy
            have := all y hy
            simp; omega
        have step := ih k tail
        simp only [hits, List.take_succ_cons, List.filter_cons, decide_eq_true_eq,
          if_neg hx] at *
        omega

theorem two_stage (t k : Nat) (chunks : List (List Nat))
    (sorted : ∀ xs ∈ chunks, xs.Pairwise (· ≥ ·)) :
    min k (hits t (chunks.map (List.take k)).flatten) = min k (hits t chunks.flatten) := by
  induction chunks with
  | nil => simp
  | cons xs rest ih =>
    have head := sorted xs (by simp)
    have tail := ih (fun ys h => sorted ys (by simp [h]))
    rw [List.map_cons, List.flatten_cons, List.flatten_cons, hits_append, hits_append,
        local_top _ _ _ head]
    omega

-- After final sorting, threshold counts determine every output slot.
theorem slot (t i : Nat) (xs : List Nat) (sorted : xs.Pairwise (· ≥ ·)) (hi : i < xs.length) :
    t ≤ xs[i] ↔ i < hits t xs := by
  have before := local_top t i xs sorted
  have after := local_top t (i+1) xs sorted
  rw [List.take_succ_eq_append_getElem hi, hits_append] at after
  unfold hits
  by_cases h : t ≤ xs[i]
  · simp [hits, h] at after before
    omega
  · simp [hits, h] at after before
    omega

-- A radix pass discards all higher digits from the active set and
-- subtracts their count from the rank. 'bucket' is an order-preserving
-- prefix such as a right shift (scores nonnegative, no NaNs).
def higher (bucket : Nat → Nat) (d : Nat) (xs : List Nat) :=
  (xs.filter (fun x => decide (d < bucket x))).length

def active (bucket : Nat → Nat) (d : Nat) (xs : List Nat) :=
  xs.filter (fun x => decide (bucket x = d))

theorem radix_count (bucket : Nat → Nat)
    (mono : ∀ a b, a ≤ b → bucket a ≤ bucket b) (t : Nat) (xs : List Nat) :
    hits t xs = higher bucket (bucket t) xs + hits t (active bucket (bucket t) xs) := by
  induction xs with
  | nil => simp [hits, higher, active]
  | cons x xs ih =>
    have := mono t x
    have := mono x t
    simp only [hits, higher, active, List.filter_cons, decide_eq_true_eq] at *
    rcases Nat.lt_trichotomy (bucket x) (bucket t) with h | h | h
    · have ht : ¬t ≤ x := by omega
      simp [h, ht, Nat.ne_of_lt h, Nat.not_lt_of_ge (Nat.le_of_lt h), ih]
    · by_cases hx : t ≤ x <;> simp [h, hx, List.filter_cons, ih, Nat.add_assoc]
    · have ht : t ≤ x := by omega
      simp [h, ht, Nat.ne_of_gt h, ih, Nat.add_right_comm]

theorem radix_rank (bucket : Nat → Nat) (mono : ∀ a b, a ≤ b → bucket a ≤ bucket b)
    (t rank : Nat) (xs : List Nat) (h : higher bucket (bucket t) xs < rank) :
    rank ≤ hits t xs ↔
    rank - higher bucket (bucket t) xs ≤ hits t (active bucket (bucket t) xs) := by
  rw [radix_count bucket mono]
  omega

-- Equal scores are emitted after the strictly larger scores. The first
-- tie (in token order) has prior = 0. K and rank are one-based.
theorem stable_tie (k greater rank prior : Nat) (h : greater + rank = k) :
    greater + prior < k ↔ prior < rank := by omega

theorem tail (len k : Nat) (h : k ≤ len / 4) :
    4*k + len % 4 ≤ len ∧ (∀ j < len % 4, 4*k ≤ 4*(len / 4) + j ∧ 4*(len / 4) + j < len) := by
  constructor
  · omega
  · intro j hj; omega

end Selection
