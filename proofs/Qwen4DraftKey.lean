import Std.Tactic.BVDecide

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

theorem ordering (x i y j : BitVec 16) : key y j < key x i ↔ better x i y j := by
  unfold better greater key valid
  bv_decide

theorem padding (x i : BitVec 16) : key x i = 0 ↔ ¬valid x := by
  unfold key valid
  bv_decide

theorem recover (x i : BitVec 16) (h : valid x) :
    0xffff - (key x i &&& 0xffff) = i.zeroExtend 32 := by
  unfold key
  unfold valid at *
  bv_decide

-- Production rewrite using only raw BF16 bits.
def candidate (x i : BitVec 16) : BitVec 32 :=
  let r := if x < 0x8000 then x ^^^ 0x8000 else -x
  if x ≤ 0x7f80 ∨ (0x8000 ≤ x ∧ x ≤ 0xf149) then
    (r.zeroExtend 32 <<< 16) ||| (~~~i).zeroExtend 32
  else 0

theorem rewrite_exact (x i : BitVec 16) : candidate x i = key x i := by
  unfold candidate key valid
  bv_decide

-- Eligible ranks form one interval from the last BF16 above the
-- sentinel through positive infinity. Subtraction wraps at 16 bits.
def bounded (x i : BitVec 16) : BitVec 32 :=
  let r := if x < 0x8000 then x ^^^ 0x8000 else -x
  if r - 0xeb7 ≤ 0xff80 - 0xeb7 then
    (r.zeroExtend 32 <<< 16) ||| (~~~i).zeroExtend 32
  else 0

theorem bounded_exact (x i : BitVec 16) : bounded x i = key x i := by
  unfold bounded key valid
  bv_decide

-- Stage two replaces each local offset by a scratch slot.
def mergeKey (k : BitVec 32) (slot : BitVec 16) : BitVec 32 :=
  let rank := k &&& 0xffff0000
  if rank = 0 then 0 else rank ||| (0xffff - slot.zeroExtend 32)

theorem merge_exact (x i slot : BitVec 16) :
    mergeKey (key x i) slot = key x slot := by
  unfold mergeKey key valid
  bv_decide

#print axioms ordering
#print axioms padding
#print axioms recover
#print axioms rewrite_exact
#print axioms bounded_exact
#print axioms merge_exact
end Draft
