import Std

/-!
The reference is an array of codes and scales **after** quantization.
The Marlin coordinates here are local to an N16 × K64 tile, in units
of words and subword slots. The outer tiles are contiguous.
-/
namespace Packing

def lane (n k : Nat) := 4 * (n % 8) + (k % 8) / 2

def word4 (n k : Nat) := 4 * lane n k + 2 * (n / 8) + k / 32
def nibble (k : Nat) := 4 * (k % 2) + (k / 8) % 4

def unpack4 (word slot : Nat) : Nat × Nat :=
  (word / 16 + (word % 4 / 2) * 8,
   32 * (word % 2) + 8 * (slot % 4) + 2 * (word / 4 % 4) + slot / 4)

set_option maxHeartbeats 2000000 in
theorem marlin4 : ∀ row : Fin 16, ∀ col : Fin 64,
    word4 row col < 128 ∧ nibble col < 8 ∧
    unpack4 (word4 row col) (nibble col) = (row.val, col.val) := by
  decide +kernel

def word8 (n k : Nat) := 4 * (lane n k + 32 * (n / 8)) + k / 16
def byte (k : Nat) := 2 * (k % 16 / 8) + k % 2

def unpack8 (word slot : Nat) : Nat × Nat :=
  ((word / 4 % 32) / 4 + (word / 128) * 8,
   16 * (word % 4) + 8 * (slot / 2) + 2 * (word / 4 % 4) + slot % 2)

set_option maxHeartbeats 2000000 in
theorem marlin8 : ∀ row : Fin 16, ∀ col : Fin 64,
    word8 row col < 256 ∧ byte col < 4 ∧
    unpack8 (word8 row col) (byte col) = (row.val, col.val) := by
  decide +kernel

theorem signed8 (b : BitVec 8) : (b ^^^ 0x80) ^^^ 0x80 = b := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

def scaleIndex (row group : Nat) := 16 * group + row

theorem scale (row group : Nat) (h : row < 16) :
    scaleIndex row group / 16 = group ∧ scaleIndex row group % 16 = row := by
  unfold scaleIndex
  omega

-- A shuffle reads the register of the specified source lane. All 32
-- lanes must participate. The codebook can contain arbitrary bit patterns.
theorem lookup {α : Type} (table : BitVec 32 → α) (q : BitVec 32) :
    (fun lane => table (lane &&& 15)) (q &&& 15) = table (q &&& 15) := by
  apply congrArg table
  rw [BitVec.and_assoc, BitVec.and_self]

-- Each of eight arbitrary 5-bit codes occupies a nibble and a separate
-- high bit in K8V5. This includes code 0, unused by the signed quantizer.
def part (x : BitVec 5) (i : Nat) : BitVec 40 :=
  let q := x.zeroExtend 40
  ((q &&& 15) <<< (4*i)) ||| ((q >>> 4) <<< (32+i))

def packed (a b c d e f g h : BitVec 5) :=
  part a 0 ||| part b 1 ||| part c 2 ||| part d 3 |||
  part e 4 ||| part f 5 ||| part g 6 ||| part h 7

def extract (bits : BitVec 40) (i : BitVec 3) : BitVec 40 :=
  let pos := i.zeroExtend 40
  ((bits >>> (4 * pos)) &&& 15) ||| ((((bits >>> 32) >>> pos) &&& 1) <<< 4)

-- The finite check needs only 8 × 8 × 32 cases. The composition below
-- handles all 2^40 code words without a native checker.
set_option maxHeartbeats 4000000 in
theorem one_field : ∀ i j : BitVec 3, ∀ x : BitVec 5,
    extract (part x i.toNat) j = (if j = i then x.zeroExtend 40 else 0) := by
  decide +kernel


-- The decoder distributes over packed fields, including arbitrary high bits.
private theorem combine (a b c d : Bool) : ((a || b) || (c || d)) = ((a || c) || (b || d)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> rfl

theorem extract_or (x y : BitVec 40) (i : BitVec 3) :
    extract (x ||| y) i = extract x i ||| extract y i := by
  apply BitVec.eq_of_getLsbD_eq
  intro n hn
  simp only [extract, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and,
             BitVec.getLsbD_ushiftRight, BitVec.ushiftRight_eq']
  simp only [Bool.and_or_distrib_right, Bool.and_or_distrib_left]
  apply combine

theorem k8v5 (a b c d e f g h : BitVec 5) (i : BitVec 3) :
    extract (packed a b c d e f g h) i =
      (if i = 0 then a else if i = 1 then b else if i = 2 then c else if i = 3 then d
       else if i = 4 then e else if i = 5 then f else if i = 6 then g else h).zeroExtend 40 := by
  simp only [packed, extract_or]
  rw [show extract (part a 0) i = _ from one_field 0 i a,
      show extract (part b 1) i = _ from one_field 1 i b,
      show extract (part c 2) i = _ from one_field 2 i c,
      show extract (part d 3) i = _ from one_field 3 i d,
      show extract (part e 4) i = _ from one_field 4 i e,
      show extract (part f 5) i = _ from one_field 5 i f,
      show extract (part g 6) i = _ from one_field 6 i g,
      show extract (part h 7) i = _ from one_field 7 i h]
  have slots : ∀ i : BitVec 3, i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by decide +kernel
  rcases slots i with h|h|h|h|h|h|h|h <;> subst i <;> simp

private theorem concat {n m : Nat} (x : BitVec m) (y : BitVec n) :
    (x ++ y).setWidth 32 = y.setWidth 32 ||| (x.setWidth 32 <<< n) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_setWidth, BitVec.getLsbD_shiftLeft,
             BitVec.getLsbD_append, hi, decide_true, Bool.true_and]
  by_cases H : i < n
  · simp [H]
  · simp [H, BitVec.getLsbD_ge y i (by omega), show i - n < 32 by omega]

private theorem low_part : ∀ i : Fin 8, ∀ x : BitVec 4,
    (part (x.zeroExtend 5) i.val).setWidth 32 = (x.setWidth 32 <<< (4*i.val)) := by
  decide +kernel

-- The low word is precisely pack_wht4_8 when fed four-bit codes.
theorem low_word (a b c d e f g h : BitVec 4) :
    (packed (a.zeroExtend 5) (b.zeroExtend 5) (c.zeroExtend 5) (d.zeroExtend 5)
      (e.zeroExtend 5) (f.zeroExtend 5) (g.zeroExtend 5) (h.zeroExtend 5)).truncate 32 =
    h ++ g ++ f ++ e ++ d ++ c ++ b ++ a := by
  unfold packed
  simp only [BitVec.truncate, BitVec.setWidth_or]
  rw [show h ++ g ++ f ++ e ++ d ++ c ++ b ++ a =
      (h ++ g ++ f ++ e ++ d ++ c ++ b ++ a).setWidth 32 by simp]
  simp only [concat, BitVec.shiftLeft_or_distrib, ← BitVec.shiftLeft_add, ← BitVec.or_assoc]
  rw [show (part (a.zeroExtend 5) 0).setWidth 32 = _ from low_part 0 a,
      show (part (b.zeroExtend 5) 1).setWidth 32 = _ from low_part 1 b,
      show (part (c.zeroExtend 5) 2).setWidth 32 = _ from low_part 2 c,
      show (part (d.zeroExtend 5) 3).setWidth 32 = _ from low_part 3 d,
      show (part (e.zeroExtend 5) 4).setWidth 32 = _ from low_part 4 e,
      show (part (f.zeroExtend 5) 5).setWidth 32 = _ from low_part 5 f,
      show (part (g.zeroExtend 5) 6).setWidth 32 = _ from low_part 6 g,
      show (part (h.zeroExtend 5) 7).setWidth 32 = _ from low_part 7 h]
  rw [show 4 * (0 : Fin 8).val = 0 from rfl, BitVec.shiftLeft_zero]
  rfl

end Packing
