import Std

/-!
An exact scalar reference, with a common integer unit for an input and its
stored scale. Nearest with half cases away from zero is the QBN4 policy.
The FP32 reciprocal and multiplication must separately be shown to choose
the same bin for this error bound to apply. The negative W4 side has one
extra code, so the limit is an argument.
-/
namespace Quantization

def nearest (x scale : Nat) := (2*x + scale) / (2*scale)

def code (x scale limit : Nat) := min limit (nearest x scale)

theorem half_step (x scale : Nat) (hs : 0 < scale) :
    let y := nearest x scale * scale
    2*y ≤ 2*x + scale ∧ 2*x ≤ 2*y + scale := by
  have h := Nat.div_mul_le_self (2*x + scale) (2*scale)
  have g := Nat.mod_lt (2*x + scale) (show 2*scale > 0 by omega)
  have e := Nat.div_add_mod (2*x + scale) (2*scale)
  rw [Nat.mul_comm (2*scale)] at e
  rw [Nat.mul_left_comm _ 2 scale] at h e
  unfold nearest
  omega

theorem unsaturated (x scale limit : Nat) (hs : 0 < scale) (inRange : x ≤ limit * scale) :
    nearest x scale ≤ limit := by
  apply Nat.lt_succ_iff.mp
  rw [nearest, Nat.div_lt_iff_lt_mul (by omega), Nat.succ_mul limit, Nat.mul_left_comm limit]
  omega

theorem bounded (x scale limit : Nat) (hs : 0 < scale) :
    let y := code x scale limit * scale
    let excess := x - limit * scale
    2 * (y - x + (x - y)) ≤ max scale (2 * excess) := by
  have h := half_step x scale hs
  dsimp only [code]
  by_cases hq : nearest x scale ≤ limit
  · rw [Nat.min_eq_right hq]
    dsimp at h
    omega
  · have over : limit * scale < x := Nat.lt_of_not_ge (fun le => hq (unsaturated _ _ _ hs le))
    rw [Nat.min_eq_left (by omega)]
    omega

-- A strict top-1 can reverse without saturation or a tie. Consider a
-- two-feature dot with input (1,1) and scale 10, and rows (14,14) and
-- (16,6). Additional zero-input channels can set each group's maximum.
theorem w4_changes_winner :
    14+14 > 16+6 ∧
    (code 14 10 7 + code 14 10 7) * 10 < (code 16 10 7 + code 6 10 7) * 10 := by decide

-- Any two inputs mapped to the same stored representation cannot both
-- be recovered by a deterministic decoder.
theorem no_inverse {X Y : Type} (encode : X → Y) (decode : Y → X)
    (a b : X) (distinct : a ≠ b) (collision : encode a = encode b) :
    ¬(∀ x, decode (encode x) = x) := by
  intro h
  exact distinct ((h a).symm.trans ((congrArg decode collision).trans (h b)))

theorem lossy_w4 (decode : Nat → Nat) :
    ¬(∀ x, decode (code x 10 7) = x) :=
  no_inverse (fun x => code x 10 7) decode 10 11 (by decide) (by decide)

end Quantization
