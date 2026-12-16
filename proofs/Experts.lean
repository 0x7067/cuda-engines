import Binary32

/-!
Inkling's packed experts (inkling/src/weights.cu and kernels.cu). Compare
to scalar reads of the *stored* checkpoint. Use nonnegative magnitudes in
2^-149 units for FP32/BF16 and track the sign bit separately. Assumptions
are little-endian aligned buffers, index arithmetic without overflow,
completed barriers and the documented scalar conversions without FTZ.
Rounding the scaled weights and changing the dot product order are separate
questions. The MMA accumulation itself is outside these guarantees.
-/
namespace Experts
open Reference
set_option exponentiation.threshold 300

/-! ## Exact binary32 and BF16 representations -/

def signed (neg : Bool) (m : Nat) : Int := if neg then -(m : Int) else m

-- BF16 finite magnitude bits promoted to FP32. The implicit bit appears
-- at fraction bit 7. Subnormals have a spacing of 65536 FP32 units.
def bfMag (b : Nat) :=
  let e := b / 128
  let m := if e = 0 then b % 128 else 128 + b % 128
  m * 2^(e-1) * 65536

def bfWord (neg : Bool) (b : Nat) := ((if neg then 32768 else 0) + b) * 65536

theorem promoted (neg : Bool) {b : Nat} (bound : b < 0x7f80) :
    Binary32.finite (bfWord neg b) ∧ units (bfWord neg b) = signed neg (bfMag b) := by
  have e : expField (bfWord neg b) = b/128 := by
    unfold expField bfWord
    cases neg <;> simp <;> omega
  have m : bfWord neg b % 8388608 = b%128 * 65536 := by
    unfold bfWord
    cases neg <;> simp <;> omega
  refine ⟨⟨by cases neg <;> simp [bfWord] <;> omega, by omega⟩, ?_⟩
  have sign : bfWord neg b < 2147483648 ↔ neg = false := by
    cases neg <;> simp [bfWord] <;> omega
  simp only [units, e, m, sign, Nat.shiftLeft_eq, bfMag]
  by_cases zero : b/128 = 0
  · cases neg <;> simp [signed, zero]
  · have normalized : (8388608 + b%128 * 65536) * 2^(b/128-1) =
        (128 + b%128) * 2^(b/128-1) * 65536 := by
      rw [Nat.mul_right_comm (128 + b%128), Nat.add_mul 128]
    cases neg <;> simp [signed, zero, normalized]

def fits (m : Nat) := ∃ b, b < 0x7f80 ∧ bfMag b = m

theorem limits {m : Nat} (ok : fits m) : m % 65536 = 0 ∧ m < 2^277 := by
  obtain ⟨b, hb, rfl⟩ := ok
  unfold bfMag
  dsimp only
  refine ⟨Nat.mul_mod_left _ _, ?_⟩
  have mant : (if b/128 = 0 then b%128 else 128+b%128) ≤ 255 := by split <;> omega
  have ex := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : b/128-1 ≤ 253)
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 65536 (Nat.mul_le_mul mant ex)) (by decide)

theorem normalize (shift m : Nat) (small : m < 256) (lo : 16 ≤ shift)
    (hi : m * 2^shift < 2^277) : fits (m * 2^shift) := by
  induction shift generalizing m with
  | zero => omega
  | succ k ih =>
    by_cases lead : 128 ≤ m
    · have e : k+1 < 270 := by
        apply Nat.lt_of_not_ge
        intro bad
        have ex := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 270 ≤ k+1)
        have below := Nat.lt_of_le_of_lt (Nat.mul_le_mul lead ex) hi
        exact (by decide : ¬128 * 2^270 < 2^277) below
      let b := (k+1-16) * 128 + m
      have div : b/128 = k+1-16 + 1 := by unfold b; omega
      have frac : 128 + b%128 = m := by unfold b; omega
      refine ⟨b, by unfold b; omega, ?_⟩
      simp only [bfMag, div, Nat.succ_ne_zero, if_false, frac, Nat.add_sub_cancel]
      rw [show (65536 : Nat) = 2^16 by rfl, Nat.mul_assoc, ← Nat.pow_add,
        Nat.sub_add_cancel lo]
    · by_cases last : k+1 = 16
      · refine ⟨m, by omega, ?_⟩
        simp [bfMag, show m / 128 = 0 by omega, Nat.mod_eq_of_lt (by omega : m < 128), last]
      · rw [Nat.pow_succ, Nat.mul_comm _ 2, ← Nat.mul_assoc] at hi ⊢
        exact ih (m*2) (by omega) (by omega) hi

-- Necessary and sufficient when there are at most eight significant bits.
theorem fits_iff (m shift : Nat) (small : m < 256) :
    fits (m * 2^shift) ↔ (m * 2^shift) % 65536 = 0 ∧ m * 2^shift < 2^277 := by
  refine ⟨limits, ?_⟩
  rintro ⟨grid, hi⟩
  by_cases lo : 16 ≤ shift
  · exact normalize _ _ small lo hi
  have ex := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : shift ≤ 15)
  have size := Nat.mul_le_mul (by omega : m ≤ 255) ex
  have tiny : m * 2^shift / 65536 < 128 := by omega
  refine ⟨m * 2^shift / 65536, by omega, ?_⟩
  rw [bfMag, if_pos (Nat.div_eq_of_lt tiny), Nat.mod_eq_of_lt tiny, Nat.div_eq_of_lt tiny]
  simp [Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero grid)]

-- Any nearest rounding suffices on an exactly representable product.
def nearestBF (x : Int) (out : Nat) :=
  (∃ neg b, b < 0x7f80 ∧ out = bfWord neg b) ∧ ∀ neg b, b < 0x7f80 →
    (units out - x).natAbs ≤ (units (bfWord neg b) - x).natAbs

theorem exact_staging {m : Nat} {neg : Bool} {fp bf : Nat}
    (ok : fits m) (mul : Binary32.rounds (signed neg m) fp) (cast : nearestBF (units fp) bf) :
    units fp = signed neg m ∧ units bf = signed neg m := by
  obtain ⟨b, bound, rfl⟩ := ok
  obtain ⟨a, value⟩ := promoted neg bound
  have fpEq := Binary32.exact _ _ _ a value mul
  have close := cast.2 neg b bound
  rw [value, fpEq, Int.sub_self] at close
  exact ⟨fpEq, by omega⟩

-- Exactness is non-vacuous, as the promoted BF16 word itself fulfills
-- both nearest-rounding relations, including the binary32 tie rule.
theorem witness {m : Nat} (neg : Bool) (ok : fits m) :
    ∃ b, b < 0x7f80 ∧ Binary32.rounds (signed neg m) (bfWord neg b) ∧
      nearestBF (signed neg m) (bfWord neg b) := by
  obtain ⟨b, bound, rfl⟩ := ok
  obtain ⟨fin, eq⟩ := promoted neg bound
  refine ⟨b, bound, ⟨fin, ?_⟩, ⟨_, _, bound, rfl⟩, ?_⟩
  · intro v _
    have even : bfWord neg b % 2 = 0 := by unfold bfWord; omega
    rw [eq, Int.sub_self, even]
    omega
  · intro s w _
    rw [eq, Int.sub_self]
    omega

theorem magnitude (u : Nat) :
    units (u%2147483648) = ((units u).natAbs : Int) := by
  have sign : u%2147483648 < 2147483648 := by omega
  have ex : expField (u%2147483648) = expField u := by
    unfold expField
    omega
  have frac : u%2147483648%8388608 = u%8388608 := by omega
  by_cases pos : u < 2147483648 <;> simp [units, sign, ex, frac, pos]

-- Integer comparisons merge the two zeros. Supplying the IEEE sign rule
-- for an exact zero restores bit equality. Nonzero signs need no premise.
theorem same_word {u v : Nat} (a : u < 2^32) (b : v < 2^32) (eq : units u = units v)
    (zero : units u = 0 → (u < 2^31 ↔ v < 2^31)) : u = v := by
  have both : units (u%2147483648) = units (v%2147483648) := by rw [magnitude, magnitude, eq]
  have mag : u%2147483648 = v%2147483648 := by
    by_cases lt : u%2147483648 < v%2147483648
    · have := Binary32.positive_order _ _ lt (by omega)
      omega
    by_cases gt : v%2147483648 < u%2147483648
    · have := Binary32.positive_order _ _ gt (by omega)
      omega
    omega
  by_cases h : units u = 0
  · have := zero h
    omega
  by_cases pu : u < 2147483648 <;> by_cases pv : v < 2147483648 <;>
    simp only [units, pu, pv, if_true, if_false] at eq h <;> omega

theorem exact_bits {m : Nat} {neg : Bool} {fp bf : Nat}
    (ok : fits m) (mul : Binary32.rounds (signed neg m) fp) (cast : nearestBF (units fp) bf)
    (signedZero : m = 0 → (bf < 2^31 ↔ neg = false)) :
    ∃ b, b < 0x7f80 ∧ bfMag b = m ∧ bf = bfWord neg b := by
  have value := (exact_staging ok mul cast).2
  have bound : bf < 2^32 := by
    obtain ⟨sign, bits, h, rfl⟩ := cast.1
    exact (promoted sign h).1.1
  obtain ⟨b, hb, h⟩ := ok
  obtain ⟨finite, eq⟩ := promoted neg hb
  rw [h] at eq
  refine ⟨b, hb, h, same_word bound finite.1 (value.trans eq.symm) ?_⟩
  intro zero
  have hm : m = 0 := by
    unfold signed at value
    split at value <;> omega
  have sign := signedZero hm
  cases neg <;> simp [bfWord] at sign ⊢ <;> omega

/-! ## Tiny formats and BF16 staging -/

-- Independent sign/exponent/fraction interpretation. The smallest
-- increments of E2M1, E4M3 and E8M0 are 2^-1, 2^-9 and 2^-127.
def m21 (w : Nat) := if w/2%4 = 0 then w%2 else 2 + w%2
def e21 (w : Nat) := w/2%4 - 1
def m43 (w : Nat) := if w/8%16 = 0 then w%8 else 8 + w%8
def e43 (w : Nat) := w/8%16 - 1
def valid43 (w : Nat) := w%128 < 127
def valid80 (w : Nat) := w < 255

-- e2m1_to_f32, with the literal binary32 words of all 16 table entries.
def lut (w : Nat) := [
  0x00000000, 0x3f000000, 0x3f800000, 0x3fc00000, 0x40000000, 0x40400000, 0x40800000, 0x40c00000,
  0x80000000, 0xbf000000, 0xbf800000, 0xbfc00000, 0xc0000000, 0xc0400000, 0xc0800000, 0xc0c00000
  ].getD (w &&& 15) 0

theorem lut_exact : ∀ w : Fin 16,
    Binary32.finite (lut w) ∧ (lut w ≥ 2^31 ↔ w.val ≥ 8) ∧
    units (lut w) = signed (w.val ≥ 8) (m21 w * 2^(148 + e21 w)) := by
  unfold Binary32.finite
  decide +kernel

-- e4m3_to_f32 copies the E4M3 bits into binary16, then multiplies by 256.
-- Here halfUnits uses 2^-24, the binary16 subnormal spacing.
def magic (b : Nat) := ((b &&& 0x7f) <<< 7) ||| ((b &&& 0x80) <<< 8)

def halfUnits (h : Nat) :=
  let e := h/1024%32
  let m := if e = 0 then h%1024 else 1024 + h%1024
  signed (h ≥ 32768) (m * 2^(e-1))

def fast43 (b : Nat) := halfUnits (magic b) * 2^125 * 256

set_option maxHeartbeats 2500000 in
theorem magic_exact : ∀ b : Fin 256,
    magic b < 65536 ∧ magic b / 1024 % 32 < 31 ∧
    (magic b ≥ 32768 ↔ b.val ≥ 128) ∧
    halfUnits (magic b) * 2^125 = signed (b.val ≥ 128) (m43 b * 2^(132 + e43 b)) ∧
    fast43 b = signed (b.val ≥ 128) (m43 b * 2^(140 + e43 b)) := by
  decide +kernel

-- The half trick assigns finite values even to the two reserved E4M3FN
-- encodings. They must be excluded when comparing to a finite checkpoint.
theorem reserved43 (b : Fin 256) :
    ¬ valid43 b ↔ b.val = 0x7f ∨ b.val = 0xff := by
  unfold valid43
  omega

theorem magic_reserved : fast43 0x7f = 480 * 2^149 ∧ fast43 0xff = -480 * 2^149 := by
  decide +kernel

-- e8m0_to_f32 returns NAN on 255. Code zero is a *nonzero* FP32 subnormal.
def scaleWord (s : Nat) : Option Nat :=
  if s = 0 then some 0x00400000 else if s = 255 then none else some (s <<< 23)

set_option maxHeartbeats 1500000 in
theorem exponent_exact : ∀ s : Fin 256,
    (scaleWord s = none ↔ s.val = 255) ∧
    (scaleWord s).map units = (if s.val = 255 then none else some ((2^(22+s.val) : Nat) : Int)) ∧
    expField ((scaleWord s).getD 0) < 255 ∧ (scaleWord s).getD 0 < 2^31 := by
  decide +kernel

theorem m43_small (b : Nat) : m43 b ≤ 15 := by
  unfold m43
  split <;> omega

theorem m21_small (b : Nat) : m21 b ≤ 3 := by
  unfold m21
  split <;> omega

theorem safe {m shift : Nat} (mantissa : m ≤ 15) (lo : 16 ≤ shift) (hi : shift ≤ 273) :
    fits (m * 2^shift) := by
  apply normalize _ _ (by omega) lo
  have ex := Nat.pow_le_pow_right (by decide : 0 < 2) hi
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul mantissa ex) (by decide)

-- Both intermediate steps are even representable in BF16, so binary32
-- can perform each exactly. This includes the half subnormal branch.
theorem magic_representable (b : Nat) :
    fits (m43 b * 2^(132 + e43 b)) ∧ fits (m43 b * 2^(140 + e43 b)) := by
  unfold e43
  constructor <;> apply safe (m43_small _) <;> omega

-- The product of two operands in 2^-149 units must be divided by 2^149
-- to have the same units. This is exact for the formats below.
theorem product (a b i j shift : Nat) (sa sb : Bool) (offset : i+j = shift+149) :
    signed sa (a * 2^i) * signed sb (b * 2^j) =
      signed (sa ^^ sb) (a*b * 2^shift) * 2^149 := by
  have mag : a * 2^i * (b * 2^j) = a*b * 2^shift * 2^149 := by
    rw [Nat.mul_assoc (a*b), ← Nat.pow_add, ← offset, Nat.pow_add]
    ac_rfl
  have eq := congrArg (fun x : Nat => (x : Int)) mag
  simp at eq
  cases sa <;> cases sb <;> simp [signed, eq, Int.neg_mul, Int.mul_neg]

def nvMag (w s : Nat) := m21 w * m43 s * 2^(139 + e21 w + e43 s)
def mxMag (w s : Nat) := m43 w * 2^(13 + s + e43 w)

theorem nv_decode (w : Fin 16) (s : Fin 256) :
    units (lut w) * fast43 s =
      signed ((w.val ≥ 8) ^^ (s.val ≥ 128)) (nvMag w s) * 2^149 := by
  rw [(lut_exact w).2.2, (magic_exact s).2.2.2.2]
  apply product
  omega

theorem mx_decode (w s : Fin 256) (valid : valid80 s) :
    (scaleWord s).map (fun bits => fast43 w * units bits) =
      some (signed (w.val ≥ 128) (mxMag w s) * 2^149) := by
  have sc := (exponent_exact s).2.1
  unfold valid80 at valid
  rw [if_neg (by omega : s.val ≠ 255)] at sc
  have eq := product (m43 w) 1 (140 + e43 w) (22 + s.val) (13 + s.val + e43 w)
    (w.val ≥ 128) false (by omega)
  rw [show (fun bits => fast43 w * units bits) = ((fun v => fast43 w * v) ∘ units) by rfl,
    ← Option.map_map]
  rw [sc, (magic_exact w).2.2.2.2]
  simpa [signed, mxMag] using congrArg some eq

theorem nv_exact (w s : Nat) : fits (nvMag w s) := by
  have small := Nat.mul_le_mul (m21_small w) (m43_small s)
  have hi : 139 + e21 w + e43 s ≤ 155 := by unfold e21 e43; omega
  apply normalize _ _ (by omega) (by omega)
  have ex := Nat.pow_le_pow_right (by decide : 0 < 2) hi
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul small ex) (by decide)

theorem mx_exact_iff (w s : Nat) :
    fits (mxMag w s) ↔ mxMag w s % 65536 = 0 ∧ mxMag w s < 2^277 := by
  have := m43_small w
  exact fits_iff _ _ (by omega)

theorem mx_safe (w s : Nat) (lo : 3 ≤ s) (hi : s ≤ 246) : fits (mxMag w s) := by
  unfold mxMag e43
  apply safe (m43_small _) <;> omega

theorem mx_counterexamples :
    valid43 1 ∧ valid80 0 ∧ mxMag 1 0 = 2^13 ∧ ¬ fits (mxMag 1 0) ∧
    valid43 0x7e ∧ valid80 254 ∧ 2^277 ≤ mxMag 0x7e 254 ∧ ¬ fits (mxMag 0x7e 254) := by
  rw [mx_exact_iff, mx_exact_iff]
  unfold valid43 valid80
  decide

-- This interval is sharp for a data-independent MXFP8 scale check.
-- Individual groups outside it may still pass mx_exact_iff.
theorem mx_uniform (s : Fin 256) :
    (∀ w : Fin 256, valid43 w → fits (mxMag w s)) ↔ 3 ≤ s.val ∧ s.val ≤ 246 := by
  refine ⟨fun h => ?_, fun ⟨lo,hi⟩ w _ => mx_safe w s lo hi⟩
  constructor
  · have grid := (limits (h 1 (by unfold valid43; decide))).1
    change (1 * 2^(13 + s.val + 0)) % 65536 = 0 at grid
    apply Nat.le_of_not_gt
    intro low
    have ex := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 13 + s.val + 0 ≤ 15)
    have pos := Nat.pow_pos (by decide : 0 < 2) (n := 13 + s.val + 0)
    omega
  · have cap := (limits (h 0x7e (by unfold valid43; decide))).2
    change 14 * 2^(13 + s.val + 14) < 2^277 at cap
    apply Nat.le_of_not_gt
    intro large
    have ex := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 274 ≤ 13 + s.val + 14)
    omega

/-! ## Packed checkpoint reads -/

abbrev Bytes := Nat → Fin 256

-- Little-endian uint2 in dequant_nvfp4_16_to_smem and the warp
-- kernels. Each 32-bit component is shifted by 8 after consuming a pair.
def word (w : Bytes) (i : Nat) :=
  (w i).val + (w (i+1)).val * 256 + (w (i+2)).val * 65536 + (w (i+3)).val * 16777216

def extract (n side : Nat) : Fin 16 :=
  ⟨(n >>> (4*side)) &&& 15, by
    rw [show (15 : Nat) = 2^4-1 by rfl, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)⟩

theorem nibble_order (b : Fin 256) :
    (extract b 0).val = b.val%16 ∧ (extract b 1).val = b.val/16 := by
  simp only [extract, show (15 : Nat) = 2^4-1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
    Nat.shiftRight_eq_div_pow]
  omega

theorem word_bound (w : Bytes) (i : Nat) : word w i < 2^32 := by
  unfold word
  omega

theorem shifted (w : Bytes) (i u side : Nat) (a : u < 4) (b : side < 2) :
    extract (word w i >>> (8*u)) side = extract (w (i+u)).val side := by
  apply Fin.ext
  simp only [extract, word, show (15 : Nat) = 2^4-1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
    Nat.shiftRight_eq_div_pow]
  rcases (show u = 0 ∨ u = 1 ∨ u = 2 ∨ u = 3 by omega) with rfl|rfl|rfl|rfl <;>
    rcases (show side = 0 ∨ side = 1 by omega) with rfl|rfl <;> simp <;> omega

-- Scalar baseline indexed directly by (global row, column). These are
-- U8 arrays passed through untouched from mlp.experts.{w13,w2}_weight
-- and the corresponding _weight_scale tensors.
def scalarNV (w s : Bytes) (K r k : Nat) :=
  (extract (w (r*(K/2) + k/2)).val (k%2), s (r*(K/16) + k/16))

def scalarMX (w s : Bytes) (K r k : Nat) :=
  (w (r*K + k), s (r*(K/32) + k/32))

-- NVFP4 uses one uint2 per group. MXFP8 uses two uint4 per group.
def vectorNV (w s : Bytes) (K r g j : Nat) :=
  let wp := word w (r*(K/2) + 8*g + 4*(j/8))
  (extract (wp >>> (8*(j%8/2))) (j%2), s (r*(K/16) + g))

def vectorMX (w s : Bytes) (K r g half j : Nat) :=
  (w (r*K + g*32 + half*16 + j), s (r*(K/32) + g))

theorem vector_nv (w s : Bytes) (K r g j : Nat) (bound : j < 16) :
    vectorNV w s K r g j = scalarNV w s K r (16*g+j) := by
  unfold vectorNV scalarNV
  dsimp only
  rw [shifted _ _ _ _ (by omega) (by omega)]
  rw [show r*(K/2) + 8*g + 4*(j/8) + j%8/2 = r*(K/2) + (16*g+j)/2 by omega,
    show (16*g+j)%2 = j%2 by omega, show (16*g+j)/16 = g by omega]

theorem vector_mx (w s : Bytes) (K r g half j : Nat) (h : half < 2) (bound : j < 16) :
    vectorMX w s K r g half j = scalarMX w s K r (32*g+16*half+j) := by
  unfold vectorMX scalarMX
  rw [show r*K + g*32 + half*16 + j = r*K + (32*g+16*half+j) by omega,
      show (32*g + 16*half + j)/32 = g by omega]

-- A scalar reference rejects non-finite encodings. The raw product
-- retains both 2^-149 factors until the final conversion.
def refNV (p : Fin 16 × Fin 256) : Option Int :=
  if p.2.val % 128 = 127 then none else
    some (signed ((p.1.val ≥ 8) ^^ (p.2.val ≥ 128)) (nvMag p.1 p.2))

def refMX (p : Fin 256 × Fin 256) : Option Int :=
  if p.1.val % 128 = 127 ∨ p.2.val = 255 then none else
    some (signed (p.1.val ≥ 128) (mxMag p.1 p.2))

def rawNV (p : Fin 16 × Fin 256) := some (units (lut p.1) * fast43 p.2)
def rawMX (p : Fin 256 × Fin 256) := (scaleWord p.2).map (fun v => fast43 p.1 * units v)

def exactLoad (raw ref : Option Int) :=
  ∃ neg m, ref = some (signed neg m) ∧ raw = some (signed neg m * 2^149) ∧ fits m ∧
    ∀ fp bf, Binary32.rounds (signed neg m) fp → nearestBF (units fp) bf →
      units fp = signed neg m ∧ units bf = signed neg m

-- k0 advances by BK=32. Each thread stages 16 adjacent BF16 values.
-- NVFP4's per-expert global multiplier is applied *after* accumulation.
theorem nv_stage (w s : Bytes) (K r k0 half j : Nat)
    (aligned : k0%32 = 0) (bound : j < 16)
    (valid : valid43 (scalarNV w s K r (k0+16*half+j)).2) :
    exactLoad (rawNV (vectorNV w s K r (k0/16+half) j))
      (refNV (scalarNV w s K r (k0+16*half+j))) := by
  rw [vector_nv _ _ _ _ _ _ bound, show 16*(k0/16+half)+j = k0+16*half+j by omega]
  generalize scalarNV w s K r (k0+16*half+j) = p at *
  unfold valid43 at valid
  exact ⟨_, _, if_neg (by omega), congrArg some (nv_decode p.1 p.2), nv_exact _ _,
    fun _ _ => exact_staging (nv_exact _ _)⟩

theorem mx_stage (w s : Bytes) (K r k0 half j : Nat)
    (aligned : k0%32 = 0) (h : half < 2) (bound : j < 16)
    (valid : valid43 (scalarMX w s K r (k0+16*half+j)).1)
    (finite : valid80 (scalarMX w s K r (k0+16*half+j)).2)
    (grid : let p := scalarMX w s K r (k0+16*half+j)
            mxMag p.1 p.2 % 65536 = 0 ∧ mxMag p.1 p.2 < 2^277) :
    exactLoad (rawMX (vectorMX w s K r (k0/32) half j))
      (refMX (scalarMX w s K r (k0+16*half+j))) := by
  rw [vector_mx _ _ _ _ _ _ _ h bound, show 32*(k0/32)+16*half+j = k0+16*half+j by omega]
  generalize scalarMX w s K r (k0+16*half+j) = p at *
  have ok := (mx_exact_iff p.1 p.2).mpr grid
  have scale : p.2.val < 255 := finite
  unfold valid43 at valid
  exact ⟨_, _, if_neg (by omega), mx_decode p.1 p.2 finite, ok, fun _ _ => exact_staging ok⟩

/-! ## Matrix and shared-memory coordinates -/

-- Both W13 and W2 have 128 experts and 2304 output rows per expert.
-- Only the row widths differ. W13 uses alternating gate/up rows.
def width (K : Nat) := K = 2304 ∨ K = 1152

theorem gate_up (e : Fin 128) (j : Fin 1152) :
    let gate := e.val*2304 + 2*j.val
    gate + 1 < 128*2304 ∧ gate/2304 = e.val ∧ (gate+1)/2304 = e.val ∧
    gate%2304/2 = j.val ∧ (gate+1)%2304/2 = j.val := by
  dsimp
  omega

-- Grouped and single-token warp loads. All uint2/uint4 vector starts
-- are aligned in bytes and the entire load is within the original tensor.
theorem nv_bounds {K r g : Nat} (shape : width K) (row : r < 128*2304) (group : g < K/16) :
    (r*(K/2) + g*8)%8 = 0 ∧ r*(K/2) + g*8 + 7 < 128*2304*(K/2) ∧
    r*(K/16) + g < 128*2304*(K/16) := by
  rcases shape with rfl|rfl <;> omega

theorem mx_bounds {K r g : Nat} (shape : width K) (row : r < 128*2304) (group : g < K/32) :
    (r*K + g*32)%16 = 0 ∧ r*K + g*32 + 31 < 128*2304*K ∧
    r*(K/32) + g < 128*2304*(K/32) := by
  rcases shape with rfl|rfl <;> omega

-- The MMA paths launch (36,128) blocks of 128 threads with BM=32,
-- BN=64, BK=32. Every thread writes two aligned uint4s to a padded
-- BF16 row. The inverse recovers the writer and position, hence uniqueness.
def smB (tid j : Nat) := tid/2 * 40 + tid%2 * 16 + j

theorem b_writer (e : Fin 128) (bn : Fin 36) (tid : Fin 128) (j : Fin 16)
    {K k0 : Nat} (shape : width K) (aligned : k0%32 = 0) (stage : k0 < K) :
    let r := e.val * 2304 + (bn.val * 64 + tid.val/2)
    let k := k0 + 16*(tid.val%2) + j.val
    let a := smB tid j
    r < 128*2304 ∧ k < K ∧ k/16 = k0/16 + tid.val%2 ∧ k/32 = k0/32 ∧
    smB tid 0 % 8 = 0 ∧ a < 64*40 ∧ a%40 < 32 ∧
    2*(a/40) + a%40/16 = tid.val ∧ a%40%16 = j.val := by
  have c : tid.val%2 * 16 + j.val < 40 := by omega
  have div : smB tid j / 40 = tid.val/2 := by
    rw [smB, Nat.add_assoc, Nat.mul_comm (tid.val/2), Nat.mul_add_div (by decide),
      Nat.div_eq_of_lt c, Nat.add_zero]
  have rem : smB tid j % 40 = tid.val%2 * 16 + j.val := by
    rw [smB, Nat.add_assoc, Nat.mul_comm (tid.val/2), Nat.mul_add_mod, Nat.mod_eq_of_lt c]
  simp only [div, rem]
  unfold smB
  rcases shape with rfl|rfl <;> omega

-- B0/B1 consume pairs of BF16s. Every lane read is part of a vector
-- written above, never one of the eight padding elements.
theorem b_fragment (warp : Fin 4) (lane : Fin 32) (nj kk pair side : Fin 2) :
    let r := warp.val*16 + nj.val*8 + lane.val/4
    let c := kk.val*16 + (lane.val%4)*2 + pair.val*8 + side.val
    let tid := 2*r + c/16
    r < 64 ∧ c < 32 ∧ tid < 128 ∧ tid/2 = r ∧ tid%2 = kk.val ∧
    smB tid (c%16) = r*40 + c := by
  simp only [smB]
  omega

-- Producer for each A0..A3 operand including the padded token rows.
-- Only rows below cnt trigger a global load.
theorem a_fragment (lane : Fin 32) (mi part kk side pair : Fin 2) :
    let r := mi.val*16 + lane.val/4 + part.val*8
    let c := kk.val*16 + lane.val%4*2 + pair.val*8 + side.val
    let tid := 4*r + c/8
    r < 32 ∧ c < 32 ∧ tid < 128 ∧ tid/4 = r ∧
    tid/4*40 + tid%4*8 + c%8 = r*40 + c := by
  dsimp
  omega

-- The two neighboring accumulators belong to one SiTU pair (or a
-- single W2 bfloat162 store). Recover all output indices and vice versa.
theorem epilogue (bn : Fin 36) (warp : Fin 4) (lane : Fin 32) (mi nj part : Fin 2) :
    let r := mi.val*16 + lane.val/4 + part.val*8
    let c := bn.val*64 + warp.val*16 + nj.val*8 + lane.val%4*2
    r < 32 ∧ c + 1 < 2304 ∧ c/2 < 1152 ∧ 2*(c/2) = c ∧
    c/64 = bn.val ∧ c%64/16 = warp.val ∧ c%16/8 = nj.val ∧
    r/16 = mi.val ∧ r%16/8 = part.val ∧ 4*(r%8)+c%8/2 = lane.val := by
  dsimp
  omega

theorem epilogue_covers (r : Fin 32) (j : Fin 1152) :
    let c := j.val*2
    let lane := 4*(r.val%8)+c%8/2
    c/64 < 36 ∧ c%64/16 < 4 ∧ c%16/8 < 2 ∧ lane < 32 ∧
    r.val/16*16 + lane/4 + r.val%16/8*8 = r.val ∧
    c/64*64 + c%64/16*16 + c%16/8*8 + lane%4*2 = c := by
  dsimp
  omega

-- Single-token MXFP8 loops over half, q, u. Grouped paths flatten
-- half and q, with the same ascending pair order and activation index.
theorem mx_pair (half q side : Fin 2) (u : Fin 4) :
    let x8 := half.val*2 + q.val
    let idx := x8*8 + 2*u.val + side.val
    x8 < 4 ∧ idx < 32 ∧ idx/16 = half.val ∧
    idx%16 = q.val*8 + 2*u.val + side.val ∧
    idx/8 = x8 ∧ idx%8/2 = u.val ∧ idx%2 = side.val := by
  dsimp
  omega

theorem slot_bounds {T ts : Nat} (slot : ts < T*8) (j : Fin 1152) (d : Fin 2304) :
    ts/8 < T ∧ ts/8*2304 + d.val < T*2304 ∧
    ts*1152 + j.val < T*8*1152 ∧ ts*2304 + d.val < T*8*2304 := by
  omega

/-! ## Reusing decoded weights and splitting the W2 combine -/

-- Grouped warp kernels (2 ≤ T < 16) vs the single-token path. Assume
-- exp_sorted_ts lists the assigned token-slots once for the chosen
-- expert. Its order is arbitrary. Entries beyond cnt are inactive.
def groups (count : Nat) (lane : Fin 32) :=
  (List.range ((count + 31 - lane.val)/32)).map (fun p => lane.val + 32*p)

theorem lane_groups (count : Nat) (lane : Fin 32) (g : Nat) :
    g ∈ groups count lane ↔ g < count ∧ g%32 = lane.val := by
  simp only [groups, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨p, lt, eq⟩
    omega
  · intro h
    exact ⟨g/32, by omega, by omega⟩

theorem batch_owner (s0 s1 t : Nat) (lo : s0 ≤ t) (hi : t < s1) :
    let base := s0 + 8*((t-s0)/8)
    let b := (t-s0)%8
    base < s1 ∧ b < min 8 (s1-base) ∧ base+b = t ∧
    ∀ i j, j < 8 → s0+8*i+j = t → s0+8*i = base ∧ j = b := by
  dsimp
  refine ⟨by omega, by omega, by omega, ?_⟩
  intros
  omega

-- Per expert row and group, before considering any hardware caching.
-- One decode of each weight per block of ≤8 assignments. No runtime
-- or bandwidth conclusion follows solely from this count.
theorem decode_batches (assignments : Nat) :
    let batches := (assignments+7)/8
    (∀ i, 8*i < assignments ↔ i < batches) ∧ batches ≤ assignments ∧
    assignments ≤ 8*batches ∧ (batches < assignments ↔ 2 ≤ assignments) := by
  dsimp
  exact ⟨fun _ => by omega, by omega, by omega, by omega⟩

structure Row (n : Nat) (Q : Type) where
  scalar : Nat → Q × Fin 256
  load : Nat → Fin n → Q × Fin 256
  reads : ∀ g j, load g j = scalar (n*g+j.val)
  nonempty : 0 < n

def nvRow (w s : Bytes) (K r : Nat) : Row 16 (Fin 16) where
  scalar := scalarNV w s K r
  load g j := vectorNV w s K r g j
  reads g j := vector_nv _ _ _ _ _ _ j.isLt
  nonempty := by decide

def mxRow (w s : Bytes) (K r : Nat) : Row 32 (Fin 256) where
  scalar := scalarMX w s K r
  load g j := vectorMX w s K r g (j.val/16) (j.val%16)
  reads g j := by
    rw [vector_mx _ _ _ _ _ _ _ (by omega) (by omega)]
    rw [show 32*g + 16*(j.val/16) + j.val%16 = 32*g + j.val by omega]
  nonempty := by decide

-- All floating operations are deterministic functions of raw words.
-- Even FMA rounding and exceptional values may be arbitrary if the
-- scalar and grouped paths use the same functions in the same order.
abbrev F32 := BitVec 32
abbrev BF16 := BitVec 16

structure Ops (Q : Type) where
  weight : Q → F32
  scale : Fin 256 → F32
  expand : BF16 → F32
  fma : F32 → F32 → F32 → F32

variable {Q : Type} {n : Nat}

def dot (op : Ops Q) (x : Nat → BF16) (g : Nat) (w : Fin n → F32) (sc acc : F32) :=
  let d := (List.finRange n).foldl
    (fun v j => op.fma (op.expand (x (n*g+j.val))) (w j) v) 0
  op.fma d sc acc

def scalarStep (row : Row n Q) (op : Ops Q) (x : Nat → BF16) (acc : F32) (g : Nat) :=
  dot op x g (fun j : Fin n => op.weight (row.scalar (n*g+j.val)).1)
    (op.scale (row.scalar (n*g)).2) acc

-- Materialize the table before the loop over the eight accumulators.
def sharedStep (row : Row n Q) (op : Ops Q) (xs : Fin 8 → Nat → BF16) (cnt : Nat)
    (acc : Fin 8 → F32) (g : Nat) :=
  let table := Vector.ofFn (fun j : Fin n => op.weight (row.load g j).1)
  let sc := op.scale (row.load g ⟨0, row.nonempty⟩).2
  fun b : Fin 8 => if b.val < cnt then
    dot op (xs b) g (fun j : Fin n => table[j]) sc (acc b)
  else acc b

theorem grouped_step (row : Row n Q) (op : Ops Q) (xs : Fin 8 → Nat → BF16)
    (cnt : Nat) (acc : Fin 8 → F32) (g : Nat) (b : Fin 8) (active : b.val < cnt) :
    sharedStep row op xs cnt acc g b = scalarStep row op (xs b) (acc b) g := by
  simp [sharedStep, scalarStep, active, row.reads]

theorem grouped_lane (row : Row n Q) (op : Ops Q) (xs : Fin 8 → Nat → BF16)
    (cnt : Nat) (b : Fin 8) (active : b.val < cnt) (gs : List Nat) (acc : Fin 8 → F32) :
    gs.foldl (sharedStep row op xs cnt) acc b =
      gs.foldl (scalarStep row op (xs b)) (acc b) := by
  induction gs generalizing acc with
  | nil => rfl
  | cons g gs ih =>
    rw [List.foldl_cons, List.foldl_cons, ih, grouped_step _ _ _ _ _ _ _ active]

-- Instantiate row with nvRow (K/16 groups) or mxRow (K/32 groups).
-- finish includes warp_reduce_sum, the NVFP4 per-expert multiplier,
-- and BF16 rounding. xs selects X[ts/8] for W13 and inter[ts] for W2.
theorem grouped_warp {A : Type} (row : Row n Q) (op : Ops Q) (xs : Fin 8 → Nat → BF16)
    (K cnt : Nat) (b : Fin 8) (active : b.val < cnt) (finish : (Fin 32 → F32) → A) :
    finish (fun lane => (groups (K/n) lane).foldl
      (sharedStep row op xs cnt) (fun _ => 0) b) =
    finish (fun lane => (groups (K/n) lane).foldl (scalarStep row op (xs b)) 0) := by
  apply congrArg finish
  funext lane
  exact grouped_lane _ _ _ _ _ active _ _

def combine (add : F32 → F32 → F32) (expand : BF16 → F32) (cast : F32 → BF16)
    (slots : Fin 8 → BF16) :=
  cast ((List.finRange 8).foldl (fun v i => add v (expand (slots i))) 0)

-- The direct W2 path already rounds *each* slot before adding. Writing
-- BF16 to a scratch array and reading in slot order preserves that fold.
theorem split_combine (add : F32 → F32 → F32) (expand : BF16 → F32) (cast : F32 → BF16)
    (t : Nat) (d : Fin 2304) (slotValue : Fin 8 → F32) (mem : Nat → BF16)
    (written : ∀ s : Fin 8, mem ((t*8+s.val)*2304+d.val) = cast (slotValue s)) :
    combine add expand cast (fun s => mem ((t*8+s.val)*2304+d.val)) =
      cast ((List.finRange 8).foldl (fun v i => add v (expand (cast (slotValue i)))) 0) := by
  simp only [combine, written]

/-! ## A limit of the staging guarantee -/

-- Moving the scale inside a rounded dot product can change its result
-- even when every scaled weight fits exactly. Keep the scalar FMA order
-- fixed here to isolate this effect from the MMA reduction order.
def fma32 (a b c out : Nat) := ∃ x,
  units a * units b + units c * 2^149 = x * 2^149 ∧ Binary32.rounds x out

theorem exact_fma {a b c out : Nat} (finite : Binary32.finite out) (even : out%2 = 0)
    (eq : units a * units b + units c * 2^149 = units out * 2^149) : fma32 a b c out := by
  refine ⟨_, eq, finite, ?_⟩
  intro v _
  rw [Int.sub_self, even]
  omega

-- 1.5 + 1.5 * 2^-24 is 3/4 of an ULP above 1.5.
theorem scaled_second :
    Binary32.rounds (units 0x3fc00000 + 3*2^124) 0x3fc00001 := by
  refine ⟨by unfold Binary32.finite; decide, ?_⟩
  intro v _
  by_cases eq : v = 0x3fc00001
  · subst v
    exact Or.inr ⟨rfl, Nat.le_refl _⟩
  left
  have u : units 0x3fc00001 = units 0x3fc00000 + 4*2^124 := by decide +kernel
  have positive : 0 < units 0x3fc00000 := by decide +kernel
  by_cases pos : v < 2^31
  · by_cases above : 0x3fc00001 < v
    · have := Binary32.positive_order _ _ above pos
      omega
    by_cases same : v = 0x3fc00000
    · subst v
      omega
    have := Binary32.positive_order v 0x3fc00000 (by omega) (by decide)
    omega
  · have neg : units v ≤ 0 := by
      simp only [units, if_neg (show ¬ v < 2147483648 from pos)]
      omega
    omega

-- The first three activations in a 16-element group are BF16 1, 2^-24,
-- -1. Set the others to zero. E2M1 code 2 is 1, E4M3 0x3c is 1.5.
-- Scaling last produces zero. Scaling each weight first gives 2^-23.
theorem scale_order :
    lut 2 = 0x3f800000 ∧ fast43 0x3c = units 0x3fc00000 ∧
    fma32 0x3f800000 0x3f800000 0 0x3f800000 ∧
    fma32 0x33800000 0x3f800000 0x3f800000 0x3f800000 ∧
    fma32 0xbf800000 0x3f800000 0x3f800000 0 ∧
    fma32 0 0x3fc00000 0 0 ∧
    fma32 0x3f800000 0x3fc00000 0 0x3fc00000 ∧
    fma32 0x33800000 0x3fc00000 0x3fc00000 0x3fc00001 ∧
    fma32 0xbf800000 0x3fc00000 0x3fc00001 0x34000000 ∧
    units 0 = 0 ∧ units 0x34000000 = 2^126 := by
  refine ⟨by decide +kernel, by decide +kernel, ?_, ⟨_, ?_, Binary32.midpoint⟩, ?_, ?_, ?_,
    ⟨_, ?_, scaled_second⟩, ?_, by decide +kernel, by decide +kernel⟩
  all_goals first
    | exact exact_fma (by unfold Binary32.finite; decide) (by decide) (by decide +kernel)
    | decide +kernel
end Experts
