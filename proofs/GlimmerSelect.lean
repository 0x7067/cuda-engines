import Std

/-!
Integer key and reduction invariants for the SM86 greedy readback.
Assume the usual sign-magnitude ordering of finite binary32 encodings.
The proofs model keys and partial maxima, not CUDA execution.
-/
namespace GlimmerSelect

abbrev Word := BitVec 32

def mag (x : Word) := x &&& 0x7fffffff
def key (x : Word) : Word :=
  if mag x ≥ 0x7f800000 then 0xffffffff
  else if mag x = 0 then 0x80000000
  else x ^^^ (if x < 0x80000000 then 0x80000000 else 0xffffffff)

def negative (x : Word) := x ≥ 0x80000000 ∧ mag x ≠ 0

private theorem mag_spec (x : Word) : (mag x).toNat = x.toNat % 2147483648 := by
  rw [mag, BitVec.toNat_and]
  exact Nat.and_two_pow_sub_one_eq_mod x.toNat 31

private theorem low_flip (n : Nat) (hn : n < 2^31) :
    n ^^^ 2^31 = 2^31 + n := by
  have join : 2^31 + n = 2^31 ||| n := by
    simpa using Nat.two_pow_add_eq_or_of_lt (i:=31) hn 1
  rw [join]
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i = 31
  · subst i
    simp [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow, Nat.testBit_lt_two_pow (i:=31) hn]
  · have off : Nat.testBit (2^31) i = false := by
      rw [Nat.testBit_two_pow]
      simp [Ne.symm hi]
    rw [Nat.testBit_xor, Nat.testBit_or, off]
    simp

private theorem key_spec (x : Word) : (key x).toNat =
    if 2139095040 ≤ (mag x).toNat then 4294967295
    else if (mag x).toNat = 0 then 2147483648
    else if x.toNat < 2147483648 then 2147483648 + x.toNat else 4294967295 - x.toNat := by
  unfold key
  simp only [ge_iff_le, BitVec.le_def, BitVec.lt_def, BitVec.toNat_eq,
    show (0x80000000 : Word).toNat = 2147483648 from rfl,
    show (0x7f800000 : Word).toNat = 2139095040 from rfl, show (0 : Word).toNat = 0 from rfl]
  split
  · rfl
  split
  · rfl
  split
  · rw [BitVec.toNat_xor]
    exact low_flip _ (by assumption)
  · change (x ^^^ BitVec.allOnes 32).toNat = _
    rw [BitVec.xor_allOnes, BitVec.toNat_not]

theorem key_range (x : Word) :
    0 < key x ∧ (key x = 0xffffffff ↔ mag x ≥ 0x7f800000) := by
  rw [BitVec.lt_def, BitVec.toNat_eq, ge_iff_le, BitVec.le_def, key_spec, mag_spec]
  have h := x.isLt
  simp only [show (0x7f800000 : Word).toNat = 2139095040 from rfl,
      show (0x80000000 : Word).toNat = 2147483648 from rfl,
      show (0xffffffff : Word).toNat = 4294967295 from rfl, show (0 : Word).toNat = 0 from rfl]
  repeat' first | omega | split

theorem key_order (x y : Word) (hx : mag x < 0x7f800000) (hy : mag y < 0x7f800000) :
    key x < key y ↔
      (negative x ∧ ¬negative y) ∨
      (negative x ∧ negative y ∧ mag y < mag x) ∨
      (¬negative x ∧ ¬negative y ∧ mag x < mag y) := by
  have hx' := x.isLt
  have hy' := y.isLt
  simp only [negative, ne_eq, ge_iff_le, BitVec.le_def, BitVec.lt_def, BitVec.toNat_eq,
      key_spec, mag_spec, show (0 : Word).toNat = 0 from rfl, show (0x7f800000 : Word).toNat = 2139095040 from rfl,
      show (0x80000000 : Word).toNat = 2147483648 from rfl,
      show (0xffffffff : Word).toNat = 4294967295 from rfl] at *
  repeat' first | omega | split

theorem key_equal (x y : Word) (hx : mag x < 0x7f800000) (hy : mag y < 0x7f800000) :
    key x = key y ↔ x = y ∨ (mag x = 0 ∧ mag y = 0) := by
  have hx' := x.isLt
  have hy' := y.isLt
  simp only [BitVec.lt_def, BitVec.toNat_eq,
      key_spec, mag_spec, show (0 : Word).toNat = 0 from rfl, show (0x7f800000 : Word).toNat = 2139095040 from rfl,
      show (0x80000000 : Word).toNat = 2147483648 from rfl,
      show (0xffffffff : Word).toNat = 4294967295 from rfl] at *
  repeat' first | omega | split

-- None is the ambiguous-winner sentinel. A tie may be discarded only
-- when some other partial result strictly dominates its key.
structure Peak where
  score : Nat
  winner : Option Nat

def merge (a b : Peak) : Peak :=
  if a.score < b.score then b else if b.score < a.score then a else ⟨a.score, none⟩

theorem merge_comm (a b : Peak) : merge a b = merge b a := by
  unfold merge
  repeat' first | rfl | split | simp_all | omega

theorem merge_assoc (a b c : Peak) : merge (merge a b) c = merge a (merge b c) := by
  unfold merge
  repeat' first | rfl | split | simp_all | omega

theorem unique (a b : Peak) (id : Nat) :
    (merge a b).winner = some id ↔
    (a.score > b.score ∧ a.winner = some id) ∨ (b.score > a.score ∧ b.winner = some id) := by
  unfold merge
  split
  · rename_i h
    have h' := Nat.not_lt_of_ge (Nat.le_of_lt h)
    simp [GT.gt, h, h']
  · rename_i h
    split <;> rename_i h' <;> simp [GT.gt, h, h']

theorem schedule (i : Nat) (h : i < 202048) :
    let tile := i / 4096
    let thread := i % 256
    let step := i % 4096 / 256
    tile < 50 ∧ 50 ≤ 64 ∧ thread < 256 ∧ step < 16 ∧
    4096 * tile + thread + 256 * step = i := by
  dsimp
  omega

-- An ordered list is sufficient because merge is associative and commutative.
-- The zero key is reserved for empty lanes and suppressed tokens.
def reduce : List Peak → Peak
  | [] => ⟨0, none⟩
  | p :: ps => merge p (reduce ps)

theorem merge_score (x y : Peak) : (merge x y).score = max x.score y.score := by
  unfold merge
  split
  · omega
  · split
    · omega
    · simp
      omega

theorem dominates {p : Peak} {xs : List Peak} (hp : p ∈ xs) :
    p.score ≤ (reduce xs).score := by
  induction xs with
  | nil => simp at hp
  | cons x xs ih =>
    simp only [List.mem_cons] at hp
    rw [reduce, merge_score]
    rcases hp with rfl | hp
    · omega
    · specialize ih hp
      omega

theorem certificate {xs : List Peak} {id : Nat} (h : (reduce xs).winner = some id) :
    reduce xs ∈ xs ∧ ∀ p ∈ xs, p.winner ≠ some id → p.score < (reduce xs).score := by
  induction xs with
  | nil => simp [reduce] at h
  | cons x xs ih =>
    simp only [reduce] at *
    rcases (unique _ _ _).mp h with ⟨gt, hw⟩ | ⟨gt, hw⟩
    · have hx : merge x (reduce xs) = x := by simp [merge, Nat.not_lt_of_ge (Nat.le_of_lt gt), gt]
      rw [hx]
      refine ⟨List.mem_cons_self, fun p hp hn => ?_⟩
      rcases List.mem_cons.mp hp with rfl | hp
      · contradiction
      exact Nat.lt_of_le_of_lt (dominates hp) gt
    · have hx : merge x (reduce xs) = reduce xs := by unfold merge; simp [gt]
      rw [hx]
      obtain ⟨mem, bound⟩ := ih hw
      refine ⟨List.mem_cons_of_mem _ mem, fun p hp hn => ?_⟩
      rcases List.mem_cons.mp hp with rfl | hp
      · exact gt
      exact bound p hp hn

-- If the selected token is allowed, masking competitors can only lower
-- their scores. Rejecting the sentinel key also rejects *every* nonfinite row.
theorem accepted {xs : List Peak} {id : Nat} (h : (reduce xs).winner = some id)
    (finite : (reduce xs).score < 0xffffffff) (blocked : Option Nat → Bool)
    (allow : blocked (some id) = false) :
    let masked (p : Peak) := if blocked p.winner then 0 else p.score
    reduce xs ∈ xs ∧ ∀ p ∈ xs, p.score < 0xffffffff ∧
      (p.winner ≠ some id → masked p < masked (reduce xs)) := by
  obtain ⟨mem, bound⟩ := certificate h
  refine ⟨mem, fun p hp => ⟨Nat.lt_of_le_of_lt (dominates hp) finite, fun hn => ?_⟩⟩
  specialize bound p hp hn
  simp [h, allow]
  split <;> omega
end GlimmerSelect
