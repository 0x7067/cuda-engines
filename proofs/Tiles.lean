import Std

/-!
Tile ownership and accumulation order for common/qwen_vision_linear.cuh
and Inkling vision_bidir_attn_kernel. Coordinates count individual BF16
elements, including both halves of each packed store. A proof of a schedule
assumes the stated instruction semantics and does not certify the compiler.
-/
namespace Tiles

-- One 64 × 64 projection block, four warps. The output selected by
-- a thread also depends on its two fragment loops and accumulator element.
@[ext] structure Writer where
  warp : Fin 4
  lane : Fin 32
  mt : Fin 2
  nt : Fin 4
  part : Fin 4

def row (w : Writer) :=
  w.warp.val / 2 * 32 + w.mt.val * 16 + w.lane.val / 4 + w.part.val / 2 * 8

def col (w : Writer) :=
  w.warp.val % 2 * 32 + w.nt.val * 8 + w.lane.val % 4 * 2 + w.part.val % 2

theorem in_tile (w : Writer) : row w < 64 ∧ col w < 64 := by
  unfold row col
  omega

def writer (r c : Fin 64) : Writer where
  warp := ⟨r.val / 32 * 2 + c.val / 32, by omega⟩
  lane := ⟨r.val % 8 * 4 + c.val % 8 / 2, by omega⟩
  mt := ⟨r.val % 32 / 16, by omega⟩
  nt := ⟨c.val % 32 / 8, by omega⟩
  part := ⟨r.val % 16 / 8 * 2 + c.val % 2, by omega⟩

theorem covers_tile (r c : Fin 64) :
    row (writer r c) = r.val ∧ col (writer r c) = c.val := by
  simp only [row, col, writer]
  omega

theorem inverse (w : Writer) :
    writer ⟨row w, (in_tile w).1⟩ ⟨col w, (in_tile w).2⟩ = w := by
  have h₁ : row w / 32 = w.warp.val / 2 := by unfold row; omega
  have h₂ : col w / 32 = w.warp.val % 2 := by unfold col; omega
  have h₃ : row w % 16 / 8 = w.part.val / 2 := by unfold row; omega
  have h₄ : col w % 2 = w.part.val % 2 := by unfold col; omega
  apply Writer.ext <;> apply Fin.ext <;> simp only [writer, h₁, h₂, h₃, h₄] <;>
    simp only [row, col] at * <;> omega

theorem unique_writer (a b : Writer) (hr : row a = row b) (hc : col a = col b) : a = b := by
  calc
    a = _ := (inverse a).symm
    _ = writer ⟨row b, (in_tile b).1⟩ ⟨col b, (in_tile b).2⟩ := by
      congr 1
      · exact Fin.ext hr
      · exact Fin.ext hc
    _ = b := inverse b

-- A vector starts at an 8-element boundary. With inner and cols divisible
-- by 16, checking the first element suffices for a uint4 load or BF16 pair.
theorem vector_load (tile : Nat) (t : Fin 128) (i : Fin 2) (j : Fin 8)
    {k : Nat} (aligned : k % 16 = 0) :
    let idx := t.val + i.val * 128
    let c8 := idx % 4 * 8
    idx / 4 < 64 ∧ c8 + j.val < 32 ∧
      (tile * 32 + c8 < k ↔ tile * 32 + c8 + j.val < k) := by
  dsimp
  omega

theorem paired_store (tile : Nat) (w : Writer) {n : Nat} (aligned : n % 16 = 0) :
    let start := tile * 64 + (col w - w.part.val % 2)
    start < n ↔ tile * 64 + col w < n := by
  dsimp [col]
  omega

-- Inverse for the cooperative load. Each element of the A and B tiles
-- has one owner even when the owner is responsible for zero padding.
theorem load_owner (r : Fin 64) (k : Fin 32) :
    let idx := 4 * r.val + k.val / 8
    let tid := idx % 128
    let i := idx / 128
    let linear := tid + i * 128
    i < 2 ∧ linear / 4 = r.val ∧ linear % 4 * 8 + k.val % 8 = k.val := by
  dsimp
  omega

-- Compare the old 16-wide WMMA loop to two ordered 16-wide steps
-- per 32-wide tile. An operation is allowed to round after every step.
-- Only the padded half-tile (e.g. K=4304) must preserve the accumulator.
variable {A : Type} (step : Nat → A → A) (init : A)

def steps : Nat → A
  | 0 => init
  | n+1 => step n (steps n)

def pairs : Nat → A
  | 0 => init
  | n+1 => step (2*n+1) (step (2*n) (pairs n))

theorem same_order (n : Nat) :
    pairs step init n = steps step init (2*n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, pairs, ih, steps, steps]

theorem same_projection (k : Nat) (aligned : k % 16 = 0)
    (pad : k % 32 = 16 → ∀ a, step (k / 16) a = a) :
    pairs step init ((k + 31) / 32) = steps step init (k / 16) := by
  rw [same_order]
  by_cases full : k % 32 = 0
  · rw [show 2 * ((k + 31) / 32) = k / 16 by omega]
  · rw [show 2 * ((k + 31) / 32) = k / 16 + 1 by omega, steps, pad (by omega)]

-- Inkling uses the same MMA fragment layout with one 16×64 output
-- per warp. This proves coverage of Q and V coordinates. The online
-- softmax changes the probability precision and reduction order.
theorem attention_owner (r d : Fin 64) :
    let warp := r.val / 16
    let lane := r.val % 8 * 4 + d.val % 8 / 2
    let nt := d.val / 8
    let part := r.val % 16 / 8 * 2 + d.val % 2
    warp < 4 ∧ lane < 32 ∧ nt < 8 ∧ part < 4 ∧
    warp * 16 + lane / 4 + part / 2 * 8 = r.val ∧
    nt * 8 + lane % 4 * 2 + part % 2 = d.val := by
  dsimp
  omega

-- Every key is present once. All lanes beyond S in the last 32-key block
-- are masked. S includes the class token, hence even 1024 patches have a tail.
theorem attention_mask (s k : Nat) :
    (∃ tile : Nat, tile < (s + 31) / 32 ∧
      ∃ nt tp : Fin 4, ∃ bit : Fin 2,
        tile * 32 + nt.val * 8 + tp.val * 2 + bit.val = k ∧ k < s) ↔ k < s := by
  constructor
  · rintro ⟨_, _, _, _, _, _, h⟩
    exact h
  · intro h
    exact ⟨k / 32, by omega, ⟨k % 32 / 8, by omega⟩, ⟨k % 8 / 2, by omega⟩,
      ⟨k % 2, by omega⟩, by dsimp; omega, h⟩

theorem key_owner (tile : Nat) (nt tp : Fin 4) (bit : Fin 2) :
    let k := tile * 32 + nt.val * 8 + tp.val * 2 + bit.val
    k / 32 = tile ∧ k % 32 / 8 = nt.val ∧ k % 8 / 2 = tp.val ∧ k % 2 = bit.val := by
  dsimp
  omega

end Tiles
