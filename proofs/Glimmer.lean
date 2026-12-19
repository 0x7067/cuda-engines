import Std

/-!
Glimmer post-writer projection and RMS normalization.

The reference writes the projected row to FP32 memory. The fused schedule
keeps one projected value per channel in registers. Both use the same two
ordered reductions. Scalars may be bit patterns, with rounding included in
each operation. No law about reassociation or NaNs is needed.

This verifies a schedule transformation. CUDA must implement the same
arithmetic, barriers and indexing, and the temporary must preserve all bits.
-/
namespace Glimmer

abbrev Row (α : Type) (n : Nat) := Fin n → α

/-- The reductions include their lane-local accumulation and shuffle trees.
    The projection coefficient has unit strength. The inverse RMS operation
    includes division by width, epsilon and reciprocal square root. -/
structure Ops (α : Type) (n : Nat) where
  dot : Row α n → Row α n → α
  subProduct : α → α → α → α
  sumSquares : Row α n → α
  invRms : α → α
  mul : α → α → α

variable {α : Type} {n : Nat} (op : Ops α n) (x v gain : Row α n)

def staged : Row α n :=
  let dot := op.dot x v
  let buffer := List.ofFn (fun i => op.subProduct (x i) (v i) dot)
  let read : Row α n := fun i => buffer[i.val]'(by simp [buffer])
  let scale := op.invRms (op.sumSquares read)
  fun i => op.mul (op.mul (read i) scale) (gain i)

def fused : Row α n :=
  let dot := op.dot x v
  let reg := fun i => op.subProduct (x i) (v i) dot
  let scale := op.invRms (op.sumSquares reg)
  fun i => op.mul (op.mul (reg i) scale) (gain i)

theorem same_output : fused op x v gain = staged op x v gain := by
  simp [staged, fused]

-- One extra launch per writer for a separate projection pass. The number of
-- rows changes intermediate traffic, while the kernels batch rows together.
def writers := 52 * 2
def width := 6656

-- Lane t keeps columns t, t+256, ..., t+25*256. Every column belongs
-- to exactly one register slot and is written once.
abbrev Slot := Fin 256 × Fin 26

def column (s : Slot) : Fin width :=
  ⟨s.1.val + 256 * s.2.val, by unfold width; omega⟩

def owner (i : Fin width) : Slot :=
  (⟨i.val % 256, by omega⟩, ⟨i.val / 256, by have h : i.val < 6656 := i.isLt; omega⟩)

theorem cover (i : Fin width) : column (owner i) = i := by
  apply Fin.ext
  simp [column, owner, Nat.mod_add_div]

theorem unique (s : Slot) : owner (column s) = s := by
  apply Prod.ext <;> apply Fin.ext <;> simp [owner, column] <;> omega

/-- Evaluate the reduction over the distributed register file, then apply
    the normalization and gain at the original register owner. -/
def block (ops : Ops α width) (input dir weight : Row α width) : Slot → α :=
  let dot := ops.dot input dir
  let localReg := fun s => ops.subProduct (input (column s)) (dir (column s)) dot
  let scale := ops.invRms (ops.sumSquares (fun i => localReg (owner i)))
  fun s => ops.mul (ops.mul (localReg s) scale) (weight (column s))

theorem block_exact (ops : Ops α width) (input dir weight : Row α width)
    (s : Slot) :
    block ops input dir weight s = staged ops input dir weight (column s) := by
  rw [← same_output]
  simp [block, fused, cover]

-- Uniform row count across the 104 writers. A last-layer gather can
-- instead be costed separately at 53,248 bytes per projected row.
def intermediateBytes (rows : Nat) :=
  writers * rows * width * (4 + 4)

theorem one_forward (rows : Nat) :
    writers * 2 = writers + 104 ∧
    intermediateBytes rows = 5537792 * rows := by
  simp [intermediateBytes, writers, width, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

end Glimmer
