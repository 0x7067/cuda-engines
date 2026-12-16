import Std

/- Lean 4.19.0. Run with lean Qwen4DraftKey.lean.
   key models draft_key at fa42818 (now ReferenceKey in the CUDA test).
   candidate models DraftKey in qwen4/src/dflash2.cu.
   Assumes IEEE BF16 widening (including subnormals), no flush to zero.
   Does not model CUDA execution, the full reduction or timing. -/
namespace Draft

-- BF16 widens by appending 16 zeros. For negative inputs the absolute
-- value must be strictly below abs(-1e30f), whose FP32 bits are 0x7149f2ca.
-- Positive inputs include infinity but exclude NaNs.
def valid (x : BitVec 16) : Bool :=
  if x < 0x8000 then decide (x ≤ 0x7f80)
  else decide (((x.zeroExtend 32) <<< 16 : BitVec 32) < 0xf149f2ca)

def key (x i : BitVec 16) : BitVec 32 :=
  let b : BitVec 32 := x.zeroExtend 32
  let m := b &&& 0x7fff
  let r := if b &&& 0x8000 != 0 then 0x8000 - m else 0x8000 + m
  if valid x then (r <<< 16) ||| (0xffff - i.zeroExtend 32) else 0

-- Independent reference order for eligible BF16 encodings. Within one
-- sign the biased exponent and fraction are already in magnitude order.
def greater (x y : BitVec 16) : Bool :=
  if x < 0x8000 then
    if y < 0x8000 then decide (y < x) else decide (x ≠ 0 ∨ y ≠ 0x8000)
  else decide (0x8000 ≤ y ∧ x < y)

def better (x i y j : BitVec 16) : Prop :=
  valid x ∧ (¬valid y ∨ greater x y ∨ (¬greater y x ∧ i < j))

-- Production rewrite using only raw BF16 bits.
def candidate (x i : BitVec 16) : BitVec 32 :=
  let r := if x < 0x8000 then x ^^^ 0x8000 else -x
  if x ≤ 0x7f80 ∨ (0x8000 ≤ x ∧ x ≤ 0xf149) then
    (r.zeroExtend 32 <<< 16) ||| (~~~i).zeroExtend 32
  else 0

-- Eligible ranks form one interval from the last BF16 above the
-- sentinel through positive infinity. Subtraction wraps at 16 bits.
def bounded (x i : BitVec 16) : BitVec 32 :=
  let r := if x < 0x8000 then x ^^^ 0x8000 else -x
  if r - 0xeb7 ≤ 0xff80 - 0xeb7 then
    (r.zeroExtend 32 <<< 16) ||| (~~~i).zeroExtend 32
  else 0

-- Stage two replaces each local offset by a scratch slot.
def mergeKey (k : BitVec 32) (slot : BitVec 16) : BitVec 32 :=
  let rank := k &&& 0xffff0000
  if rank = 0 then 0 else rank ||| (0xffff - slot.zeroExtend 32)

-- Split each 32-bit key into a rank and a reversed local index. Comparing
-- the high digits first also covers the equality of the two signed zeros.
variable (x y i j : BitVec 16)

abbrev eligible (v : Nat) := v ≤ 0x7f80 ∨ (0x8000 ≤ v ∧ v ≤ 0xf149)
def ord (v : Nat) : Nat := if v < 0x8000 then 0x8000 + v else 0x10000 - v

theorem eligible_iff : valid x ↔ eligible x.toNat := by
  simp [valid, eligible, BitVec.lt_def, BitVec.le_def, BitVec.zeroExtend, Nat.shiftLeft_eq]
  split <;> omega

theorem ord_gt : greater x y ↔ ord y.toNat < ord x.toNat := by
  simp [greater, ord, BitVec.lt_def, BitVec.le_def, BitVec.toNat_eq]
  (repeat' split) <;> omega

theorem sign_bit (n : Nat) (h : 15 ≠ n) : Nat.testBit 32768 n = false := by
  change Nat.testBit (2^15) n = false
  rw [Nat.testBit_two_pow]
  simp [h]

theorem sign (z : Nat) (h : z < 65536) :
    z &&& 32768 = if z < 32768 then 0 else 32768 := by
  change z &&& 2^15 = if z < 2^15 then 0 else 2^15
  apply Nat.eq_of_testBit_eq
  intro n
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases hs : 15 = n
  · subst n
    split <;> simp [Nat.testBit_to_div_mod, Nat.testBit_two_pow] <;> omega
  · split <;> simp [hs, sign_bit n hs]

theorem flip (z : Nat) (low : z < 32768) : z ^^^ 32768 = 32768 + z := by
  change z ^^^ 2^15 = 2^15 + z
  have h : 2^15 + z = 2^15 ||| z := by
    simpa using Nat.two_pow_add_eq_or_of_lt (i:=15) low 1
  rw [h]
  apply Nat.eq_of_testBit_eq
  intro n
  by_cases hs : 15 = n
  · subst n
    simp [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow, Nat.testBit_lt_two_pow (i:=15) low]
  · simp [Nat.testBit_xor, Nat.testBit_or, sign_bit n hs]

theorem mask (z : Nat) : z &&& 32767 = z % 32768 :=
  Nat.and_two_pow_sub_one_eq_mod z 15

theorem low (z : Nat) : z &&& 65535 = z % 65536 :=
  Nat.and_two_pow_sub_one_eq_mod z 16

theorem join (z u : Nat) (h : u < 65536) :
    z * 65536 ||| u = z * 65536 + u := by
  rw [Nat.mul_comm]
  exact (Nat.two_pow_add_eq_or_of_lt (i:=16) h z).symm

theorem bounded_sub (a : BitVec 32) (h : a.toNat ≤ 65535) :
    ((65535 : BitVec 32) - a).toNat = 65535 - a.toNat :=
  BitVec.toNat_sub_of_le (show a ≤ 65535 from (BitVec.le_def).mpr h)

theorem narrow (z : BitVec 16) : (z.zeroExtend 32).toNat = z.toNat := by
  rw [BitVec.zeroExtend, BitVec.toNat_setWidth]
  exact Nat.mod_eq_of_lt (by omega)

theorem index_complement (z : BitVec 16) :
    ((65535 : BitVec 32) - z.zeroExtend 32).toNat = 65535 - z.toNat := by
  rw [bounded_sub, narrow]
  rw [narrow]
  omega

theorem positive (z : BitVec 16) : 0 < ord z.toNat := by
  unfold ord
  split <;> omega

-- Interpret the reference expression using ordinary natural numbers.
-- The key bound and all shift, masking and subtraction identities follow
-- from the widths, even for invalid input and the largest local index.
theorem encode :
    (key x i).toNat = if eligible x.toNat then
      ord x.toNat * 65536 + (65535 - i.toNat) else 0 := by
  unfold key
  dsimp only
  by_cases ok : eligible x.toNat
  · rw [if_pos ((eligible_iff x).mpr ok), if_pos ok]
    rw [BitVec.toNat_or, index_complement]
    have index : 65535 - i.toNat < 65536 := by omega
    rw [← join (ord x.toNat) _ index]
    apply congrArg (fun n => n ||| 65535 - i.toNat)
    have m : (x.zeroExtend 32 &&& 32767).toNat = x.toNat % 32768 := by
      rw [BitVec.toNat_and, narrow, ← mask]
      rfl
    have s : (x.zeroExtend 32 &&& 32768) ≠ 0 ↔ 32768 ≤ x.toNat := by
      rw [← BitVec.toNat_ne_iff_ne, BitVec.toNat_and, narrow]
      change (x.toNat &&& 32768) ≠ 0 ↔ _
      rw [sign _ x.isLt]
      split <;> omega
    have sub : (x.zeroExtend 32 &&& 32767) ≤ 32768 := by
      rw [BitVec.le_def, m]
      change x.toNat % 32768 ≤ 32768
      omega
    simp only [bne_iff_ne, s]
    split
    · rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, BitVec.toNat_sub_of_le sub, m]
      change (32768 - x.toNat % 32768) * 65536 % 4294967296 = _
      unfold ord
      split <;> omega
    · rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, BitVec.toNat_add, m]
      change ((32768 + x.toNat % 32768) % 4294967296) * 65536 % 4294967296 = _
      unfold ord
      split <;> omega
  · rw [if_neg (mt (eligible_iff x).mp ok), if_neg ok]; rfl

theorem ordering (x i y j : BitVec 16) : key y j < key x i ↔ better x i y j := by
  unfold better
  simp only [BitVec.lt_def, encode, eligible_iff, ord_gt]
  by_cases a : eligible x.toNat <;> by_cases b : eligible y.toNat <;>
    simp only [a, b, if_true, if_false, not_true, not_false_eq_true, true_and, false_and,
               true_or, false_or]
  all_goals have pos := positive x
  all_goals (try simp only [iff_true, iff_false]) <;> omega

theorem padding (x i : BitVec 16) : key x i = 0 ↔ ¬valid x := by
  simp only [BitVec.toNat_eq, encode, eligible_iff]
  split
  · unfold ord
    split <;> simp <;> omega
  · simp_all

theorem recover (x i : BitVec 16) (h : valid x) :
    0xffff - (key x i &&& 0xffff) = i.zeroExtend 32 := by
  apply BitVec.eq_of_toNat_eq
  have ok := (eligible_iff x).mp h
  have l : (key x i &&& 65535).toNat = 65535 - i.toNat := by
    rw [BitVec.toNat_and, encode, if_pos ok]
    change (_ &&& 65535) = _
    rw [low]
    omega
  rw [bounded_sub, l, narrow]
  · omega
  · rw [l]; omega

def rawRank (z : BitVec 16) := if z < 0x8000 then z ^^^ 0x8000 else -z

theorem rank_spec : (rawRank x).toNat = ord x.toNat := by
  unfold rawRank ord
  simp only [BitVec.lt_def, show (0x8000 : BitVec 16).toNat = 32768 from rfl]
  split
  · rw [BitVec.toNat_xor]
    apply flip
    assumption
  · rw [BitVec.toNat_neg]
    omega

theorem code_spec :
    ((rawRank x |>.zeroExtend 32) <<< 16 ||| (~~~i).zeroExtend 32).toNat =
      ord x.toNat * 65536 + (65535 - i.toNat) := by
  rw [BitVec.toNat_or, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
      narrow, rank_spec, narrow, BitVec.toNat_not]
  have h : ord x.toNat < 65536 := by rw [← rank_spec]; exact (rawRank x).isLt
  rw [Nat.mod_eq_of_lt (by omega)]
  exact join _ _ (by omega)

theorem rewrite_exact (x i : BitVec 16) : candidate x i = key x i := by
  apply BitVec.eq_of_toNat_eq
  rw [encode]
  unfold candidate
  dsimp only
  have test : (x ≤ 0x7f80 ∨ (0x8000 ≤ x ∧ x ≤ 0xf149)) ↔ eligible x.toNat := by
    simp [eligible, BitVec.le_def]
  simp only [test]
  split
  · exact code_spec x i
  · rfl

-- The interval test need not branch on the sign a second time.
theorem threshold :
    rawRank x - 0xeb7 ≤ 0xff80 - 0xeb7 ↔ eligible x.toNat := by
  rw [BitVec.le_def, BitVec.toNat_sub', rank_spec]
  change (ord x.toNat + (65536 - 3767)) % 65536 ≤ 61641 ↔ _
  unfold ord eligible
  split <;> omega

theorem bounded_exact (x i : BitVec 16) : bounded x i = key x i := by
  apply BitVec.eq_of_toNat_eq
  rw [encode]
  unfold bounded
  dsimp only
  change (if rawRank x - 0xeb7 ≤ 0xff80 - 0xeb7 then
    (rawRank x).zeroExtend 32 <<< 16 ||| (~~~i).zeroExtend 32 else 0).toNat = _
  simp only [threshold]
  split
  · exact code_spec x i
  · rfl

theorem high (w : BitVec 32) :
    (w &&& 0xffff0000).toNat = w.toNat / 65536 * 65536 := by
  rw [BitVec.toNat_and, Nat.mul_comm]
  change w.toNat &&& (2^16 * (2^16-1)) = 2^16 * (w.toNat / 2^16)
  apply Nat.eq_of_testBit_eq
  intro n
  rw [Nat.testBit_and, Nat.testBit_two_pow_mul, Nat.testBit_two_pow_sub_one,
      Nat.testBit_two_pow_mul, Nat.testBit_div_two_pow]
  by_cases h : n < 16
  · simp [Nat.not_le_of_gt h]
  · have ge : 16 ≤ n := by omega
    rw [Nat.sub_add_cancel ge]
    by_cases lt : n - 16 < 16
    · simp [ge, lt]
    · have ge32 : 32 ≤ n := by omega
      have bound : w.toNat < 2^n :=
        Nat.lt_of_lt_of_le w.isLt (Nat.pow_le_pow_right (by decide) ge32)
      simp [Nat.testBit_lt_two_pow bound]

theorem merge_exact (x i slot : BitVec 16) :
    mergeKey (key x i) slot = key x slot := by
  apply BitVec.eq_of_toNat_eq
  unfold mergeKey
  dsimp only
  rw [encode x slot]
  by_cases h : eligible x.toNat
  · have rank : (key x i &&& 0xffff0000).toNat = ord x.toNat * 65536 := by
      rw [high, encode, if_pos h]
      omega
    have nz : key x i &&& 0xffff0000 ≠ 0 := by
      rw [← BitVec.toNat_ne_iff_ne, rank]
      have := positive x
      change _ ≠ 0
      omega
    rw [if_neg nz, if_pos h, BitVec.toNat_or, rank, index_complement, join _ _ (by omega)]
  · have zero := (padding x i).mpr (mt (eligible_iff x).mp h)
    simp [zero, h]
end Draft
