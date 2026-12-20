import Std

/-!
Scratch-space bounds for Strata on one SM86, including the wide resident lane.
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

-- The short pool allocates eight 16-row decode buffers. A single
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

-- The exclusive wide lane has its own 128-row prefill and 16-row decode
-- buffers. The packedOffset bound above applies to its full KV allocation.
theorem wideResidentIndex (rows row head part parts limit : Nat)
    (hr : row < rows) (hh : head < 32) (hp : part < parts)
    (hs : parts = splits limit 1024) (hl : limit ≤ 1048576) :
    (row * 32 + head) * parts + part < rows * 32 * 1024 := by
  have bound := globalParts 1048576 limit (by decide) hl
  change splits limit 1024 ≤ 1024 at bound
  have h := Nat.mul_le_mul_left (row * 32 + head) (show parts ≤ 1024 by omega)
  omega

-- Reuse the prefill scratch for four successive 32-row attention passes.
-- Byte counts use 130 floats per Partial and two BF16 KV heads per token.
-- All offsets are relative to the same 16-byte aligned CUDA allocation.
theorem widePrefillLayout (bucket : Nat)
    (positive : 0 < bucket) (whole : bucket % 1024 = 0) (cap : bucket ≤ 1048576) :
    let n := bucket / 1024
    let keys := 32 * 32 * n * 520
    let bytes := bucket * 2 * 128 * 2
    let values := keys + bytes
    let allocation := 96 * 32 * n * 520
    splits bucket 1024 = n ∧ 0 < n ∧ n ≤ 1024 ∧
    keys % 16 = 0 ∧ values % 16 = 0 ∧
    values + bytes ≤ allocation ∧ allocation < 2^32 := by
  unfold splits
  omega

theorem widePrefillPartial (row head part n : Nat)
    (hr : row < 32) (hh : head < 32) (hp : part < n) :
    ((row * 32 + head) * n + part + 1) * 520 ≤ 32 * 32 * n * 520 := by
  have h := Nat.mul_le_mul_right n (show row * 32 + head ≤ 1023 by omega)
  omega

-- A uint4 load or store covers eight consecutive BF16 elements.
theorem widePrefillVector (bucket pos head block : Nat)
    (ht : pos < bucket) (hh : head < 2) (hb : block < 16) :
    let offset := ((pos * 2 + head) * 16 + block) * 16
    offset % 16 = 0 ∧ offset + 16 ≤ bucket * 2 * 128 * 2 := by
  omega

-- Each doubling of the CUDA graph bucket also advances its array index.
def graphSlot (need width : Nat) : Nat → Nat
  | 0 => 0
  | fuel + 1 =>
      if need ≤ width then 0 else 1 + graphSlot need (width * 2) fuel

theorem graphCover (need width fuel : Nat) (fits : need ≤ width * 2 ^ fuel) :
    graphSlot need width fuel ≤ fuel ∧
    need ≤ width * 2 ^ graphSlot need width fuel ∧
    width * 2 ^ graphSlot need width fuel ≤ width * 2 ^ fuel := by
  induction fuel generalizing width with
  | zero => simpa [graphSlot] using fits
  | succ fuel ih =>
    rw [graphSlot]
    split
    · simp only [Nat.pow_zero, Nat.mul_one]
      have h := Nat.mul_le_mul_left width (show 1 ≤ 2 ^ (fuel + 1) from Nat.two_pow_pos _)
      omega
    · rw [Nat.pow_succ', ← Nat.mul_assoc] at fits
      have h := ih (width * 2) fits
      rw [Nat.add_comm 1, Nat.pow_succ', ← Nat.mul_assoc, Nat.pow_succ', ← Nat.mul_assoc]
      omega

-- live_bucket may promote a request to at least 32769 to preserve dispatch.
theorem wideResidentVerify (prompt limit generated need : Nat)
    (budget : prompt + limit + 16 ≤ 1048576)
    (active : 0 < generated ∧ generated < limit)
    (requested : need = prompt + generated - 1 + 16 ∨
      need = max (prompt + generated - 1 + 16) 32769) :
    graphSlot need 512 11 < 12 ∧
    prompt + generated - 1 + 16 ≤ 512 * 2 ^ graphSlot need 512 11 ∧
    512 * 2 ^ graphSlot need 512 11 ≤ 1048576 := by
  have h := graphCover need 512 11 (by omega)
  omega

-- A hit also requires equality of the skipped input IDs. Here we check
-- the scheduler: every skipped block was non-final in both requests and
-- either wrote the draft ring on both passes or on neither.
def earlyCut (n : Nat) := (n - 2048) / 128 * 128
def lateCut (n : Nat) := (n - 1) / 128 * 128

theorem prefixSchedule (old new cut block : Nat)
    (ho : 2176 ≤ old) (hn : 2176 ≤ new)
    (selected : (cut = earlyCut old ∧ cut ≤ earlyCut new) ∨
      (cut = lateCut old ∧ cut = lateCut new ∧ earlyCut old = earlyCut new))
    (skipped : 128 * block ≤ cut) :
    cut % 128 = 0 ∧ cut < old ∧ cut < new ∧
    (128 * block > old - 2048 ↔ 128 * block > new - 2048) := by
  unfold earlyCut lateCut at selected
  omega

end StrataBounds
