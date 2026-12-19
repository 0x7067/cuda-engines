import Std

/-!
The single-column vector kernel launches one x tile per query.
For a fixed padded KV length and occupancy, split selection is a deterministic
function of the tile count. Show that scoring only one x tile preserves the
serial block count and the exact sequence of KV tiles read by each block.
This does not cover a change in padding, CUDA arithmetic or draft acceptance.
-/
namespace GlimmerRows

def tiles (width groups heads sequences : Nat) : Nat :=
  width * groups * heads * sequences

theorem one_query (w g h s : Nat) (hw : 0 < w) :
    tiles w g h s / w = tiles 1 g h s := by
  simp only [tiles, Nat.one_mul, Nat.mul_assoc]
  exact Nat.mul_div_cancel_left _ hw

-- The vector kernel starts at blockIdx.y and strides by gridDim.y.
def visits (count block splits : Nat) : List Nat :=
  (List.range count).map (fun i => block + i * splits)

theorem same_schedule (w g h s count block : Nat) (hw : 0 < w)
    (choose : Nat → Nat) :
    visits count block (choose (tiles w g h s / w)) =
      visits count block (choose (tiles 1 g h s)) := by
  rw [one_query w g h s hw]

-- Each verifier row may have up to seven masked leading entries.
-- The shifted load stays in the 256-padded list and lands on the same
-- absolute position as a serial window beginning at base + shift.
theorem window_lane (base shift lane : Nat) (hs : shift ≤ 7) (hl : lane < 2048) :
    shift + lane < 2304 ∧ base + (shift + lane) = (base + shift) + lane := by
  omega

theorem visible_preserved (shift : Nat) (visible : Nat → Prop)
    (left : ∀ i, i < shift → ¬ visible i)
    (right : ∀ i, shift + 2048 ≤ i → ¬ visible i)
    (i : Nat) (hi : visible i) :
    ∃ lane, lane < 2048 ∧ shift + lane = i := by
  have lo : shift ≤ i := by
    exact Nat.le_of_not_lt (fun h => left i h hi)
  have up : i < shift + 2048 := by
    exact Nat.lt_of_not_ge (fun h => right i h hi)
  exact ⟨i - shift, by omega, by omega⟩

end GlimmerRows
