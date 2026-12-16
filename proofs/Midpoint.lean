import Binary32

/-!
Inkling's Gumbel sampler needs 0 < u < 1. It rounds a hash bucket plus
one half to binary32, scales by 2^-24 and clamps to the predecessor of 1.
Use 2^-149 units and the binary32 nearest-even relation in Binary32.
No randomness assumption, log approximation or distribution claim.
-/
namespace Midpoint
open Reference Binary32
set_option maxRecDepth 8192

def bucket (x : BitVec 64) := (x >>> 40).toNat

def hash (seed : BitVec 64) (row idx : BitVec 32) : BitVec 64 :=
  let x := seed ^^^ (row.zeroExtend 64 * 0x9e3779b97f4a7c15) ^^^
    (idx.zeroExtend 64 * 0xbf58476d1ce4e5b9)
  let x := (x ^^^ (x >>> 30)) * 0xbf58476d1ce4e5b9
  let x := (x ^^^ (x >>> 27)) * 0x94d049bb133111eb
  x ^^^ (x >>> 31)

-- Seeds used by the CUDA test. The last two force exact Gumbel ties.
theorem witnesses :
    bucket (hash 0xaf989bf3a65da049 0 0) = 0xffffff ∧
    bucket (hash 23067805 7 1) = bucket (hash 23067805 7 2) ∧
    bucket (hash 1266262 7 33) = bucket (hash 1266262 7 256) := by decide

theorem bounded (x : BitVec 64) : bucket x < 2^24 := by
  have := x.isLt
  rw [bucket, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  omega

-- All possible 24-bit integer inputs have an exact binary32 representation.
theorem representable (r : Nat) (h : r < 2^24) :
    ∃ w, finite w ∧ units w = (r : Int) * 2^149 := by
  by_cases zero : r = 0
  · subst r
    exact ⟨0, by unfold finite; decide, by decide⟩
  let k := r.log2
  have klt : k < 24 := (Nat.log2_lt zero).mpr h
  let m := r * 2^(23 - k)
  have bounds : 8388608 ≤ m ∧ m < 16777216 := by
    have lo := Nat.mul_le_mul_right (2^(23 - k)) (Nat.log2_self_le zero)
    have hi := (Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2) (n := 23-k))).mpr
      (Nat.lt_log2_self (n := r))
    rw [← Nat.pow_add, show r.log2 + (23-k) = 23 by omega] at lo
    rw [← Nat.pow_add, show r.log2 + 1 + (23-k) = 24 by omega] at hi
    exact ⟨lo, hi⟩
  let w := (k + 127) * 8388608 + (m - 8388608)
  have encoding : expField w = k + 127 := by unfold expField w; omega
  have frac : 8388608 + w % 8388608 = m := by unfold w; omega
  have pos : w < 2147483648 := by unfold w; omega
  refine ⟨w, by unfold finite; omega, ?_⟩
  unfold units
  simp only [if_pos pos, if_neg (show expField w ≠ 0 by omega), frac, Nat.shiftLeft_eq]
  unfold m
  rw [Nat.mul_assoc, ← Nat.pow_add, show 23-k + (expField w - 1) = 149 by omega, Int.ofNat_mul]
  rfl

def center (r : Nat) : Int := (r : Int) * 2^149 + 2^148

-- Exponents for 0.5 through 2^24 are large enough for exact rescaling.
def scale (w : Nat) := w - 24 * 8388608

theorem range {w r : Nat} (h : rounds (center r) w) (b : r < 2^24) :
    0x3f000000 ≤ w ∧ w ≤ 0x4b800000 := by
  have near := h.2 0x3f000000 (by unfold finite; decide)
  have far := h.2 0x4b800000 (by unfold finite; decide)
  have lo : units 0x3f000000 = 2^148 := by decide
  have hi : units 0x4b800000 = 2^173 := by decide
  unfold center at near far
  by_cases pos : w < 2^31
  · by_cases small : w < 0x3f000000
    · have := positive_order w _ small (by decide)
      omega
    by_cases large : 0x4b800000 < w
    · have := positive_order _ w large pos
      omega
    omega
  · have : units w ≤ 0 := by
      unfold units
      rw [if_neg (show ¬ w < 2147483648 from pos)]
      omega
    omega

theorem exact_scale {w : Nat} (h : 0x3f000000 ≤ w ∧ w ≤ 0x4b800000) :
    finite (scale w) ∧ units (scale w) * 2^24 = units w := by
  have bounds : 0x33000000 ≤ scale w ∧ scale w ≤ 0x3f800000 := by
    unfold scale
    omega
  have ex : expField w - 1 = expField (scale w) - 1 + 24 := by
    unfold expField scale
    omega
  have frac : w % 8388608 = scale w % 8388608 := by unfold scale; omega
  have nz : expField w ≠ 0 := by unfold expField; omega
  have ns : expField (scale w) ≠ 0 := by unfold expField; omega
  constructor
  · unfold finite expField; omega
  · unfold units
    simp only [if_pos (show scale w < 2147483648 by omega),
      if_pos (show w < 2147483648 by omega), if_neg nz, if_neg ns,
      Nat.shiftLeft_eq, ex, frac, Nat.pow_add, ← Nat.mul_assoc, Int.ofNat_mul]
    rfl

-- The largest bucket sits exactly halfway between the two words.
theorem endpoint : rounds (center 0xffffff) 0x4b800000 := by
  refine ⟨by unfold finite; decide, ?_⟩
  intro v _
  have u : units 0x4b800000 = 2^173 := by decide
  have l : units 0x4b7fffff = 2^173 - 2^149 := by decide
  unfold center
  by_cases pos : v < 2^31
  · by_cases lt : v < 0x4b7fffff
    · have := positive_order v _ lt (by decide)
      omega
    by_cases gt : 0x4b800000 < v
    · have := positive_order _ v gt pos
      omega
    rcases (show v = 0x4b7fffff ∨ v = 0x4b800000 by omega) with rfl | rfl <;> omega
  · have : units v ≤ 0 := by
      unfold units
      rw [if_neg (show ¬ v < 2147483648 from pos)]
      omega
    omega

theorem old_one {w r : Nat} (h : rounds (center r) w) (b : r < 2^24) :
    scale w = 0x3f800000 ↔ r = 0xffffff := by
  obtain ⟨lo, hi⟩ := range h b
  have lower : units 0x4b7fffff = 2^173 - 2^149 := by decide
  have upper : units 0x4b800000 = 2^173 := by decide
  unfold scale
  constructor
  · intro eq
    have : w = 0x4b800000 := by omega
    subst w
    have := h.2 0x4b7fffff (by unfold finite; decide)
    unfold center at this
    omega
  · intro eq
    subst r
    have near := h.2 0x4b800000 endpoint.1
    unfold center at near
    by_cases lt : w < 0x4b7fffff
    · have := positive_order w _ lt (by decide)
      omega
    rcases (show w = 0x4b7fffff ∨ w = 0x4b800000 by omega) with rfl | rfl <;> omega

-- Compose the cast, addition, power-of-two multiplication and fminf.
-- Only the final bucket changes, for every possible 64-bit hash output.
theorem open_unit (x : BitVec 64) {cast added product : Nat}
    (c : rounds ((bucket x : Int) * 2^149) cast)
    (a : rounds (units cast + 2^148) added)
    (p : rounds (units added / 2^24) product) :
    let clipped := min (units product) (units 0x3f7fffff)
    0 < clipped ∧ clipped < one ∧ (clipped ≠ units product ↔ bucket x = 0xffffff) := by
  have b := bounded x
  obtain ⟨repr, fit, eq⟩ := representable _ b
  rw [Binary32.exact _ _ _ fit eq c] at a
  have limits := range a b
  obtain ⟨finiteScale, scaled⟩ := exact_scale limits
  have scaledEq : units (scale added) = units added / 2^24 := by omega
  have exactProd : units product = units (scale added) :=
    (Binary32.exact _ _ _ finiteScale scaledEq p).trans scaledEq.symm
  have boundedScale : 0 < scale added ∧ scale added ≤ 0x3f800000 := by
    unfold scale
    omega
  have old := old_one a b
  have positive := positive_order 0 _ boundedScale.1 (by omega)
  have zero : units 0 = 0 := by decide
  have clip : 0 < units 0x3f7fffff ∧ units 0x3f7fffff < one := by decide
  dsimp only
  refine ⟨by omega, by omega, ?_⟩
  rw [← old]
  by_cases lt : scale added < 0x3f7fffff
  · have := positive_order _ _ lt (by decide)
    omega
  rcases (show scale added = 0x3f7fffff ∨ scale added = 0x3f800000 by omega) with e | e
  · rw [e] at exactProd
    omega
  · rw [e, inputs.1] at exactProd
    omega

end Midpoint
