import Std

/-!
Qwen4's indexer ranks *complete* groups of four. The last zero to three
tokens always follow them. While the entire prefix fits, the two GPU
selectors write the same ordered indices independent of Q, scores, layer
and cache layout. Compression of K continues even in this interval.

Positions are nonnegative, host and device positions agree on replay,
the selection scratch is not aliased, and the projections use group-128
W8 with 2048 columns. Row evaluation and compression are uninterpreted
deterministic functions. No floating-point reassociation is required.
-/
namespace DensePrefix

abbrev budget := 512
abbrev capacity := 2051

theorem cutoff (length : Nat) : length / 4 ≤ budget ↔ length ≤ capacity := by
  unfold budget capacity
  omega

theorem last_dense (p : Nat) : (p + 1) / 4 ≤ budget ↔ p < capacity := by
  rw [cutoff]
  omega

theorem boundary :
    (2050 + 1) / 4 = budget ∧ (2051 + 1) / 4 = budget + 1 := by decide

-- A consumer sees only the written prefix of each row. The dense branch
-- of either selector stores index i at i and records the prefix length.
def select (ranked : Nat → List Nat) (length : Nat) : List Nat :=
  if length / 4 ≤ budget then List.range length else ranked length

theorem reuse {pos rows : Nat} (fits : pos + rows ≤ capacity)
    (first current : Nat → List Nat) (t : Fin rows) :
    select first (pos + t.val + 1) = select current (pos + t.val + 1) ∧
    select current (pos + t.val + 1) = List.range (pos + t.val + 1) := by
  have h := (cutoff (pos+t.val+1)).mpr (by omega)
  simp [select, h]

-- The device-position graph limits the grid's upper bound only when
-- every valid block is within the budget. There is then no score launch.
theorem clipped_grid {pos maxBlocks : Nat} (fits : pos < capacity)
    (allocated : (pos+1)/4 ≤ maxBlocks) :
    (pos+1)/4 ≤ min maxBlocks budget ∧ min maxBlocks budget ≤ budget :=
  ⟨Nat.le_min.mpr ⟨allocated, (last_dense _).mpr fits⟩, Nat.min_le_right _ _⟩

-- The input addresses of a W8 row are expressed in packed u32 and
-- half-precision scale elements. Output is still at its original offset.
structure Row where
  word : Nat
  scale : Nat
  dst : Nat

def project (skip row : Nat) : Row :=
  ⟨skip * (2048 / 4) + row * (2048 / 4),
   skip * (2048 / 128) + row * (2048 / 128),
   skip + row⟩

theorem key_row (i : Fin 128) :
    project 512 i = project 0 (512+i.val) ∧ (project 512 i).dst < 640 := by
  constructor
  · simp [project, Nat.add_mul]
  · simp only [project]
    omega

theorem compression {A S : Type} (row : Row → A) (update : S → (Fin 128 → A) → S)
    (state : S) :
    update state (fun i => row (project 512 i)) =
    update state (fun i => row (project 0 (512+i.val))) := by
  apply congrArg (update state)
  funext i
  rw [(key_row i).1]

-- Picking the graph afresh is important for both arbitrary position
-- jumps (prefix restore) and sequential crossings of the dense boundary.
def replay (first current : Nat → List Nat) (pos : Nat) :=
  if pos < capacity then select first (pos+1) else select current (pos+1)

theorem replays (positions : List Nat) (first current : Nat → List Nat) :
    positions.map (replay first current) = positions.map (fun p => select current (p+1)) := by
  apply List.map_congr_left
  intro p _
  unfold replay
  split
  · rename_i h
    simp [select, (last_dense _).mpr h]
  · rfl

-- Ten layers with enough context for a score launch each. Count just
-- Q-normalization, scoring and selection, and the requested W8 data.
theorem work :
    10 * (1 + 1 + 1) - 1 = 29 ∧
    10 * (640 - 128) * 2048 = 10485760 ∧
    10 * (640 - 128) * (2048 / 128) * 2 = 163840 := by decide

end DensePrefix
