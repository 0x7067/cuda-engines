import Std

/-!
Scratch-space bounds for the 1,048,576-position Strata trial on one SM86.
In this layout global KV stays packed. The prefill fallback and sliding
window kernels each pass at most 128 rows to attention. This proof assumes
those call-site limits and models the indices, not the CUDA implementation.
-/
namespace StrataBounds

def chunk (capacity : Nat) : Nat :=
  if capacity ≤ 262144 then 256 else if capacity ≤ 524288 then 512 else 1024

def splits (limit width : Nat) : Nat := (limit + width - 1) / width

-- Graphs can use a smaller bucket than the request's upper bound.
theorem globalParts (capacity bucket : Nat)
    (hc : capacity ≤ 1048576) (hb : bucket ≤ capacity) :
    splits bucket (chunk capacity) ≤ 1024 := by
  unfold chunk splits
  split
  · omega
  · split <;> omega

-- The local ring has 2,048 window entries and room for 128 new rows.
theorem localParts (capacity limit : Nat)
    (hl : limit ≤ 2176 - 1 + chunk capacity - 1) :
    splits limit (chunk capacity) ≤ 1024 := by
  have widths : chunk capacity = 256 ∨ chunk capacity = 512 ∨ chunk capacity = 1024 := by
    unfold chunk
    split
    · exact Or.inl rfl
    · split <;> simp
  rcases widths with h | h | h <;> rw [h] at hl ⊢ <;> unfold splits <;> omega

theorem partialIndex (row head part parts : Nat)
    (hr : row < 128) (hh : head < 32) (hp : part < parts) (hs : parts ≤ 1024) :
    (row * 32 + head) * parts + part < 128 * 32 * 1024 := by
  have h := Nat.mul_le_mul_right parts (show row * 32 + head ≤ 4095 by omega)
  omega

-- Two KV heads, four groups of 32 elements per head, 20 bytes per group.
theorem packedOffset (pos head group byte : Nat)
    (ht : pos < 1048576) (hh : head < 2) (hg : group < 4) (hb : byte < 20) :
    ((pos * 2 + head) * 4 + group) * 20 + byte < 1048576 * 160 := by
  omega

-- The production pool allocates eight 16-row decode buffers. A single
-- 128-row prefill buffer is reused after the previous prefill synchronizes.
-- These bounds assume the resident scheduler's launch sizes and 256-wide
-- attention chunks. They do not prove CUDA stream ordering.
theorem residentIndex (rows row head part parts limit : Nat)
    (hr : row < rows) (hh : head < 32) (hp : part < parts)
    (hs : parts = splits limit 256) (hl : limit ≤ 65536) :
    (row * 32 + head) * parts + part < rows * 32 * 256 := by
  unfold splits at hs
  have h := Nat.mul_le_mul_left (row * 32 + head) (show parts ≤ 256 by omega)
  omega

theorem residentVerify (prompt limit generated : Nat)
    (budget : prompt + limit + 16 ≤ 65536)
    (active : 0 < generated ∧ generated < limit) :
    prompt + generated - 1 + 16 ≤ 65536 := by
  omega

theorem residentKV (pos head group byte : Nat)
    (ht : pos < 65536) (hh : head < 2) (hg : group < 4) (hb : byte < 20) :
    ((pos * 2 + head) * 4 + group) * 20 + byte < 65536 * 160 := by
  omega

end StrataBounds
