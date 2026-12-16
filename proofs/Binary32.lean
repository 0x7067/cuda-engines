import Reference

/-!
Concrete failure of router reassociation. All inputs below are exactly
representable BF16 values. Scores are binary32 in common 2^-149 units.
Only one addition needs to round. We characterize its result by distance
to *all* finite binary32 words, breaking a midpoint tie by the low bit.
-/
namespace Binary32
open Reference
set_option maxRecDepth 8192

def finite (w : Nat) := w < 2^32 ∧ expField w < 255

def rounds (x : Int) (w : Nat) :=
  finite w ∧ ∀ v, finite v →
    (units w - x).natAbs < (units v - x).natAbs ∨
    ((units w - x).natAbs = (units v - x).natAbs ∧ w % 2 ≤ v % 2)

-- Nonnegative finite words can be compared as unsigned integers.
theorem positive_order (w v : Nat) (lt : w < v) (pos : v < 2^31) :
    units w < units v := by
  have hw : w < 2147483648 := by omega
  have hv : v < 2147483648 := by omega
  have ew : expField w = w / 8388608 := by
    unfold expField
    apply Nat.mod_eq_of_lt
    omega
  have ev : expField v = v / 8388608 := by
    unfold expField
    apply Nat.mod_eq_of_lt
    omega
  simp only [units, if_pos hw, if_pos hv, ew, ev, Nat.shiftLeft_eq, Int.ofNat_lt]
  by_cases zero : w / 8388608 = 0
  · rw [if_pos zero]
    split
    · omega
    · have hp := Nat.pow_pos (by decide : 0 < 2) (n := v / 8388608 - 1)
      have := Nat.mul_le_mul_left (8388608 + v % 8388608) hp
      omega
  · have nz : v / 8388608 ≠ 0 := by omega
    rw [if_neg zero, if_neg nz]
    by_cases he : w / 8388608 = v / 8388608
    · rw [he]
      apply (Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2))).mpr
      omega
    · have le : w / 8388608 - 1 + 1 ≤ v / 8388608 - 1 := by omega
      calc
        _ < (8388608 * 2) * 2 ^ (w / 8388608 - 1) := by
          apply (Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2))).mpr
          omega
        _ = 8388608 * 2 ^ (w / 8388608 - 1 + 1) := by
          rw [Nat.pow_succ, Nat.mul_comm _ 2, Nat.mul_assoc, Nat.mul_comm 2, Nat.mul_assoc]
        _ ≤ _ := Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) le)

def one : Int := 2^149
def tiny : Int := 2^125

theorem inputs : units 0x3f800000 = one ∧ units 0xbf800000 = -one ∧
    units 0x33800000 = tiny ∧ units 0x3f800001 = one + 2*tiny ∧
    units 0 = 0 := by decide

theorem midpoint : rounds (one + tiny) 0x3f800000 := by
  have h₁ := inputs.1
  have h₂ := inputs.2.2.2.1
  have positive : tiny > 0 := by decide
  have large : one > tiny := by decide
  refine ⟨by unfold finite; decide, ?_⟩
  intro v _
  rw [h₁]
  have closest : units v ≤ one ∨ one + 2*tiny ≤ units v := by
    by_cases pos : v < 2^31
    · by_cases a : v < 0x3f800000
      · have := positive_order v 0x3f800000 a (by decide)
        omega
      by_cases b : 0x3f800001 < v
      · have := positive_order 0x3f800001 v b pos
        omega
      have : v = 0x3f800000 ∨ v = 0x3f800001 := by omega
      rcases this with rfl | rfl <;> omega
    · left
      unfold units
      rw [if_neg (show ¬ v < 2147483648 from pos)]
      omega
  have even : 0x3f800000 % 2 = 0 := by decide
  omega

theorem midpoint_unique (v : Nat) (h : rounds (one + tiny) v) : v = 0x3f800000 := by
  have best := h.2 0x3f800000 midpoint.1
  have h₁ := inputs.1
  have h₂ := inputs.2.2.2.1
  have positive : tiny > 0 := by decide
  have large : one > tiny := by decide
  have even : 0x3f800000 % 2 = 0 := by decide
  by_cases pos : v < 2^31
  · by_cases a : v < 0x3f800000
    · have := positive_order v 0x3f800000 a (by decide)
      omega
    by_cases b : 0x3f800001 < v
    · have := positive_order 0x3f800001 v b pos
      omega
    by_cases tie : v = 0x3f800001
    · rw [tie] at best
      omega
    omega
  · have neg : units v ≤ 0 := by
      unfold units
      rw [if_neg (show ¬ v < 2147483648 from pos)]
      omega
    omega

theorem exact (x : Int) (word v : Nat) (a : finite word) (b : units word = x)
    (h : rounds x v) : units v = x := by
  have := h.2 word a
  omega

-- 1, 2^-24, -1 occur at feature indices 0, 256, 512. They occupy
-- one lane of a single-warp loop but lanes 0 of warps 0, 1, 2 in
-- the decode kernel. The final XOR reductions pair 0 with 2 before 1.
theorem router :
    rounds (one + tiny) 0x3f800000 ∧
    units 0x3f800000 + units 0xbf800000 = 0 ∧
    units 0x3f800000 + units 0xbf800000 + units 0x33800000 = tiny ∧
    0 < tiny := by
  exact ⟨midpoint, by decide, by decide, by decide⟩

def winner (score8 : Int) := if 0 < score8 then 8 else 0

theorem different_expert (round : Int → Nat)
    (mid : rounds (one + tiny) (round (one + tiny)))
    (zero : rounds 0 (round 0)) (small : rounds tiny (round tiny)) :
    let narrow := units (round (units (round (one + tiny)) - one))
    let wide := units (round (units (round (one - one)) + tiny))
    winner narrow = 0 ∧ winner wide = 8 := by
  have z := exact 0 0 _ (by unfold finite; decide) inputs.2.2.2.2 zero
  have t := exact tiny 0x33800000 _ (by unfold finite; decide) inputs.2.2.1 small
  have p : 0 < tiny := by decide
  simp [midpoint_unique _ mid, inputs.1, z, t, winner, p]

end Binary32
