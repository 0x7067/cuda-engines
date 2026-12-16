import Binary32

/-!
QwenEngine::rand_uniform01 and spec_accept_decide_kernel.
The upper 53 bits times 2^-53 are exact in binary64. Model conversion
to binary32 by nearest-even rounding, with scores in units of 2^-149.
For positive finite binary32 probabilities the product of two converted
values also fits exactly in binary64. This checks the endpoint and the
strict acceptance comparison, without assuming a uniform PRNG law.
-/
namespace Uniform
open Reference

def step (s : BitVec 64) : BitVec 64 :=
  let x := if s = 0 then 0x9E3779B97F4A7C15 else s
  let x := x ^^^ (x >>> 12)
  let x := x ^^^ (x <<< 25)
  x ^^^ (x >>> 27)

def numerator (s : BitVec 64) : Nat :=
  ((step s * 0x2545F4914F6CDD1D) >>> 11).toNat

theorem width (s : BitVec 64) : numerator s < 2^53 := by
  unfold numerator
  rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have := (step s * 0x2545F4914F6CDD1D).isLt
  omega

def draw (s : BitVec 64) : Int := (numerator s : Int) * 2^96

def cap (word : Nat) :=
  if units word < units 0x3f800000 then word else 0x3f7fffff

set_option maxRecDepth 8192 in
theorem constants :
    units 0 = 0 ∧ units 0x3f800000 = 2^149 ∧
    units 0x3f7fffff = 2^149 - 2^125 := by decide

-- The original conversion can reach one, but cannot overshoot it.
theorem rounded_bounds (s : BitVec 64) (w : Nat) (r : Binary32.rounds (draw s) w) :
    0 ≤ units w ∧ units w ≤ units 0x3f800000 := by
  have a := r.2 0 (by unfold Binary32.finite; decide)
  have b := r.2 0x3f800000 (by unfold Binary32.finite; decide)
  have := width s
  obtain ⟨z, one, _⟩ := constants
  unfold draw at *
  omega

theorem half_open (s : BitVec 64) (w : Nat) (r : Binary32.rounds (draw s) w) :
    0 ≤ units (cap w) ∧ units (cap w) < units 0x3f800000 ∧
    (units w < units 0x3f800000 → cap w = w) := by
  have := rounded_bounds s w r
  obtain ⟨_, one, prev⟩ := constants
  unfold cap
  split <;> omega

-- For equal or larger target mass a positive proposal must be accepted.
theorem accepts (s : BitVec 64) (w : Nat) (r : Binary32.rounds (draw s) w)
    (pd pv : Int) (positive : 0 < pd) (ge : pd ≤ pv) :
    units (cap w) * pd < units 0x3f800000 * pv := by
  have h := (half_open s w r).2.1
  exact Int.lt_of_lt_of_le (Int.mul_lt_mul_of_pos_right h positive)
    (Int.mul_le_mul_of_nonneg_left ge (by decide))

-- One is the even word at the upper midpoint. The final 2^28
-- numerators in the 53-bit range round to it, including the tie.
theorem endpoint (s : BitVec 64) :
    Binary32.rounds (draw s) 0x3f800000 ↔ 2^53 - 2^28 ≤ numerator s := by
  have := width s
  obtain ⟨_, one, prev⟩ := constants
  unfold draw
  constructor
  · intro r
    have := r.2 0x3f7fffff (by unfold Binary32.finite; decide)
    omega
  intro near
  refine ⟨by unfold Binary32.finite; decide, ?_⟩
  intro v _
  have even : 0x3f800000 % 2 ≤ v % 2 := by omega
  by_cases pos : v < 2^31
  · by_cases low : v < 0x3f7fffff
    · have := Binary32.positive_order _ 0x3f7fffff low (by decide)
      omega
    by_cases high : 0x3f800000 < v
    · have := Binary32.positive_order _ _ high pos
      omega
    have : v = 0x3f7fffff ∨ v = 0x3f800000 := by omega
    rcases this with rfl | rfl <;> omega
  · have neg : units v ≤ 0 := by
      unfold units
      rw [if_neg (show ¬ v < 2147483648 from pos)]
      omega
    omega

-- test_batch_retirement.cpp, first acceptance after one target
-- and five proposal draws. The old strict comparison rejects P = Q.
def beforeSeventh : BitVec 64 :=
  step (step (step (step (step (step 6363741353521137)))))

theorem witness :
    numerator beforeSeventh = 2^53 - 1 ∧
    Binary32.rounds (draw beforeSeventh) 0x3f800000 ∧
    ¬ (units 0x3f800000 * units 0x3f000000 < units 0x3f800000 * units 0x3f000000) ∧
    units (cap 0x3f800000) * units 0x3f000000 <
      units 0x3f800000 * units 0x3f000000 := by
  rw [endpoint]
  decide

end Uniform
