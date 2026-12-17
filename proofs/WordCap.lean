import Std

/-!
One natural number encodes a little-endian row of binary32 words.
Clear the sign bits and add a bias in each 32-bit field. The new high
bit is set precisely when that magnitude exceeds the cap. The sum of
two 31-bit values fits in one field, so no carry can affect a neighbor.
-/
namespace WordCap

def word (row i : Nat) := (row >>> (32*i)) % 4294967296

def ones (width : Nat) := ((1 <<< (32*width)) - 1) / 4294967295

def flags (row width cap : Nat) :=
  let lanes := ones width
  let absBits := row &&& (lanes * 0x7fffffff)
  (absBits + lanes * (0x7fffffff - cap)) &&& (lanes * 0x80000000)

def check (row width winner cap : Nat) : Bool :=
  let exempt := 1 <<< (32*winner+31)
  decide (0 < cap ∧ cap < 0x7f800000) && ((flags row width cap ||| exempt) == exempt)

theorem geometric (n : Nat) : 2^(32*n) = 4294967295 * ones n + 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have next : 2^(32*(n+1)) = 4294967295 * (1 + 4294967296 * ones n) + 1 := by
      rw [Nat.mul_succ, Nat.pow_add, ih]
      omega
    unfold ones
    rw [Nat.shiftLeft_eq, Nat.one_mul, next, Nat.add_sub_cancel,
      Nat.mul_div_cancel_left _ (by decide)]

theorem ones_succ (n : Nat) : ones (n+1) = 1 + 4294967296 * ones n := by
  have h := geometric (n+1)
  rw [Nat.mul_succ, Nat.pow_add, geometric n] at h
  omega

theorem word_succ (row i : Nat) : word row (i+1) = word (row >>> 32) i := by
  rw [word, word, Nat.mul_succ, Nat.add_comm, Nat.shiftRight_add]

theorem broadcast {width x i : Nat} (fits : x < 4294967296) (inside : i < width) :
    word (ones width * x) i = x := by
  induction i generalizing width with
  | zero =>
    cases width with
    | zero => omega
    | succ n =>
      rw [ones_succ, Nat.add_mul, Nat.mul_assoc, Nat.one_mul]
      change (x + 4294967296 * (ones n * x)) % 4294967296 = x
      omega
  | succ i ih =>
    cases width with
    | zero => omega
    | succ n =>
      rw [word_succ, ones_succ, Nat.add_mul, Nat.mul_assoc, Nat.one_mul,
        Nat.shiftRight_eq_div_pow,
        show (x + 4294967296 * (ones n * x)) / 2^32 = ones n * x by omega]
      exact ih (by omega)

-- A field depends only on the lower fields and its own two operands.
theorem no_carry (x y i : Nat)
    (fits : ∀ j, j ≤ i → word x j + word y j < 4294967296) :
    word (x+y) i = word x i + word y i := by
  induction i generalizing x y with
  | zero =>
    have h := fits 0 (Nat.le_refl _)
    change x % 4294967296 + y % 4294967296 < 4294967296 at h
    change (x + y) % 4294967296 = x % 4294967296 + y % 4294967296
    omega
  | succ i ih =>
    have h := fits 0 (by omega)
    change x % 4294967296 + y % 4294967296 < 4294967296 at h
    have split : (x+y) >>> 32 = (x >>> 32) + (y >>> 32) := by
      simp only [Nat.shiftRight_eq_div_pow]
      omega
    rw [word_succ, word_succ, word_succ, split]
    apply ih
    intro j hj
    simpa only [word_succ] using fits (j+1) (by omega)

theorem word_and (x y i : Nat) : word (x &&& y) i = word x i &&& word y i := by
  unfold word
  rw [Nat.shiftRight_and_distrib, show 4294967296 = 2^32 by rfl, Nat.and_mod_two_pow]

theorem magnitude (row : Nat) {width i : Nat} (inside : i < width) :
    word (row &&& (ones width * 0x7fffffff)) i = word row i % 2147483648 := by
  rw [word_and, broadcast (by decide) inside]
  exact Nat.and_two_pow_sub_one_eq_mod _ 31

theorem high (row i : Nat) :
    row.testBit (32*i+31) = true ↔ 2147483648 ≤ word row i := by
  rw [Nat.testBit_to_div_mod, decide_eq_true_eq, Nat.pow_add, ← Nat.div_div_eq_div_mul,
    word, Nat.shiftRight_eq_div_pow]
  omega

theorem excess (row width cap i : Nat) (inside : i < width) :
    (flags row width cap).testBit (32*i+31) = true ↔ cap < word row i % 2147483648 := by
  have bias : 0x7fffffff - cap < 4294967296 := by omega
  have fits (j : Nat) (hj : j ≤ i) :
      word (row &&& (ones width * 0x7fffffff)) j +
      word (ones width * (0x7fffffff - cap)) j < 4294967296 := by
    have valid := Nat.lt_of_le_of_lt hj inside
    rw [magnitude _ valid, broadcast bias valid]
    omega
  unfold flags
  rw [Nat.testBit_and, Bool.and_eq_true, high, high, no_carry _ _ i fits,
    magnitude _ inside, broadcast bias inside, broadcast (by decide) inside]
  omega

theorem bounds (row width winner cap : Nat) (h : check row width winner cap = true) :
    0 < cap ∧ cap < 0x7f800000 := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1

theorem sound (row width winner cap : Nat) :
    check row width winner cap = true →
    ∀ i < width, i ≠ winner → word row i % 2147483648 ≤ cap := by
  intro h i inside other
  simp only [check, Bool.and_eq_true, beq_iff_eq] at h
  have bit := congrArg (fun n : Nat => n.testBit (32*i+31)) h.2
  have ne : 32*winner+31 ≠ 32*i+31 := by omega
  simp only [Nat.testBit_or, Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow, ne,
    decide_false, Bool.or_false] at bit
  apply Nat.le_of_not_lt
  intro gt
  rw [(excess _ _ _ _ inside).mpr gt] at bit
  contradiction

-- For a positive cap, every finite negative score is harmless regardless
-- of magnitude. The first flag test excludes infinities and NaNs of
-- either sign, including in the exempt winner field.
def checkSigned (row width winner cap : Nat) : Bool :=
  let signs := row &&& (ones width * 0x80000000)
  let allowed := signs ||| (1 <<< (32*winner+31))
  decide (0 < cap ∧ cap < 0x7f800000) && (flags row width 0x7f7fffff == 0) &&
    ((flags row width cap ||| allowed) == allowed)

theorem signedBounds (row width winner cap : Nat) (h : checkSigned row width winner cap = true) :
    0 < cap ∧ cap < 0x7f800000 := by
  simp only [checkSigned, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1

theorem signedFinite (row width winner cap : Nat) (h : checkSigned row width winner cap = true) :
    ∀ i < width, word row i % 2147483648 < 0x7f800000 := by
  intro i inside
  simp only [checkSigned, Bool.and_eq_true, beq_iff_eq] at h
  have bit := excess row width 0x7f7fffff i inside
  rw [h.1.2, Nat.zero_testBit] at bit
  exact Nat.lt_succ_of_le (Nat.le_of_not_lt fun gt => Bool.false_ne_true (bit.mpr gt))

theorem signedSound (row width winner cap : Nat) :
    checkSigned row width winner cap = true →
    ∀ i < width, i ≠ winner → word row i % 2147483648 < 0x7f800000 ∧
      (word row i < 2147483648 → word row i ≤ cap) := by
  intro h i inside other
  refine ⟨signedFinite _ _ _ _ h i inside, ?_⟩
  intro positive
  simp only [checkSigned, Bool.and_eq_true, beq_iff_eq] at h
  have bit := congrArg (fun n : Nat => n.testBit (32*i+31)) h.2
  have ne : 32*winner+31 ≠ 32*i+31 := by omega
  have clear : row.testBit (32*i+31) = false := by
    simp [← Bool.not_eq_true, high, Nat.not_le.mpr positive]
  simp only [Nat.testBit_or, Nat.testBit_and, clear, Bool.false_and, Nat.shiftLeft_eq,
    Nat.one_mul, Nat.testBit_two_pow, ne, decide_false, Bool.or_false] at bit
  have flag := excess row width cap i inside
  rw [bit, Nat.mod_eq_of_lt positive] at flag
  exact Nat.le_of_not_lt fun gt => Bool.false_ne_true (flag.mpr gt)

end WordCap
