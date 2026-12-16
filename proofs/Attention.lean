import Std

/-!
Inkling rel_attention_splitk_kernel, including the 1024-key local window.
Intervals are inclusive as in the kernel. This proves the grouping of causal
keys and the scratch bounds. It does not assume floating-point associativity.
-/
namespace Attention

def first (swa : Bool) (pos : Nat) := if swa then pos - 1023 else 0
def width (swa : Bool) (pos splits : Nat) :=
  (pos - first swa pos + 1 + splits - 1) / splits

def bounds (swa : Bool) (pos splits i : Nat) : Nat × Nat :=
  let w := width swa pos splits
  let lo := first swa pos + i * w
  (lo, min pos (lo + w - 1))

def contains (b : Nat × Nat) (k : Nat) := b.1 ≤ k ∧ k ≤ b.2

theorem width_pos (swa : Bool) (pos : Nat) : 0 < width swa pos 16 := by
  unfold width
  omega

theorem owner (swa : Bool) (pos i k : Nat) :
    contains (bounds swa pos 16 i) k ↔
      first swa pos ≤ k ∧ k ≤ pos ∧ (k - first swa pos) / width swa pos 16 = i := by
  have hw := width_pos swa pos
  have h : ∀ a : Nat, a / width swa pos 16 = i ↔
      i * width swa pos 16 ≤ a ∧ a < i * width swa pos 16 + width swa pos 16 := by
    intro a
    rw [← Nat.succ_mul, ← Nat.div_lt_iff_lt_mul hw, ← Nat.le_div_iff_mul_le hw]
    omega
  simp only [contains, bounds, h]
  omega

-- Every eligible key is in exactly one launched split, including for a
-- short prefix with empty tail splits. Earlier and future keys are excluded.
theorem partition (swa : Bool) (pos k : Nat) :
    (∃ i : Fin 16, contains (bounds swa pos 16 i) k ∧
      ∀ j : Fin 16, contains (bounds swa pos 16 j) k → i = j) ↔
    first swa pos ≤ k ∧ k ≤ pos := by
  constructor
  · rintro ⟨i, hi, _⟩
    exact ⟨((owner ..).mp hi).1, ((owner ..).mp hi).2.1⟩
  · rintro ⟨hlo, hhi⟩
    have h : (k - first swa pos) / width swa pos 16 < 16 := by
      rw [Nat.div_lt_iff_lt_mul (width_pos ..)]
      unfold width
      omega
    refine ⟨⟨_, h⟩, (owner ..).mpr ⟨hlo, hhi, rfl⟩, ?_⟩
    intro j hj
    exact Fin.ext ((owner ..).mp hj).2.2

-- The kernel derives row and KV head by division and remainder on blockIdx.y.
theorem same_tree (swa : Bool) (start : Nat) (t kv : Fin 8) (i : Fin 16) :
    let y := t.val * 8 + kv.val
    y < 8 * 8 ∧ y % 8 = kv.val ∧
    bounds swa (start + y / 8) 16 i = bounds swa (start + t.val) 16 i := by
  have he : (t.val * 8 + kv.val) / 8 = t.val := by omega
  dsimp only
  exact ⟨by omega, by omega, by rw [he]⟩

theorem scratch (t kv : Fin 8) (g : Fin 3) (i : Fin 16) (lane : Fin 32) (v : Fin 4) :
    let head := t.val * 24 + kv.val * 3 + g.val
    let slot := head * 16 + i.val
    slot < 8 * 24 * 32 ∧ slot * 128 + lane.val * 4 + v.val < 8 * 24 * 32 * 128 := by
  dsimp
  omega

-- The failing GPU regression at position 21. The old verifier put key
-- 2 into split zero, while the serial path put it into split one.
theorem old_tree_differs :
    bounds true 21 8 0 = (0, 2) ∧ bounds true 21 16 0 = (0, 1) ∧
    bounds true 21 16 1 = (2, 3) := by decide

-- launch_rel_attention, where scratch means both split buffers exist.
-- The host's max_pos estimate only affects immediate-position launches.
def splitCount (swa device scratch : Bool) (rows start : Nat) : Option Nat :=
  let len := start + rows
  let effective := if swa then min len 1024 else len
  if 0 < rows ∧ rows ≤ 8 ∧ scratch ∧ (device ∨ 257 ≤ len) then
    some (if device then 16 else min 32 (max 2 ((effective + 63) / 64)))
  else none

theorem device_launch (swa : Bool) (rows start : Nat) (p : 0 < rows) (h : rows ≤ 8) :
    splitCount swa true true rows start = some 16 := by
  simp [splitCount, p, h]

-- It matters which entry point the test exercises.
theorem immediate_difference :
    splitCount true false true 1 21 = none ∧
    splitCount true false true 1 256 = some 5 ∧
    splitCount false false true 1 4095 = some 32 := by decide

-- Local K/V is a circular buffer. The whole chunk is stored before the
-- earliest query reads the window. Keeping only 1024 positions would alias
-- future writes with older visible keys. The actual ring has 1536 slots.
theorem local_ring (start rows t k j : Nat)
    (len : rows ≤ 512) (row : t < rows)
    (lo : first true (start + t) ≤ k) (hi : k ≤ start + t)
    (stored : first true start ≤ j) (last : j < start + rows) :
    k % 1536 = j % 1536 ↔ k = j := by
  simp only [first, ↓reduceIte] at lo stored
  omega

theorem short_ring_overwrite :
    contains (bounds true 1023 16 0) 0 ∧
      0 % 1024 = 1024 % 1024 ∧ 0 % 1536 ≠ 1024 % 1536 := by
  unfold contains
  decide

-- Keys are visited in increasing order in each nonempty split. An empty
-- tail contributes no steps, even when its lower bound is past the end.
def keys (swa : Bool) (pos split : Nat) : List Nat :=
  let b := bounds swa pos 16 split
  (List.range (b.2 + 1 - b.1)).map (b.1 + ·)

theorem key_bounds (swa : Bool) (pos split key : Nat) (h : key ∈ keys swa pos split) :
    first swa pos ≤ key ∧ key ≤ pos := by
  simp only [keys, List.mem_map, List.mem_range] at h
  obtain ⟨j, hj, rfl⟩ := h
  unfold bounds at *
  dsimp at *
  omega

-- Model one whole 128-component head as a value. The reader supplies
-- all per-key inputs (query, decoded KV and relative bias). The update
-- and summary may use rounded, non-associative operations. The reduction
-- receives the complete ordered list of split summaries, including empty
-- slots. It can therefore compute its maximum before its weighted sum.
variable {I A B C : Type}
abbrev Read (I : Type) := Nat → Nat → Nat → Nat → I
variable (seed : A) (update : A → I → A) (summary : A → B)

def worker (swa : Bool) (start y g split : Nat) (read : Read I) : B :=
  let row := y / 8
  let kv := y % 8
  let input := read row kv g
  let visits := keys swa (start + row) split
  summary ((visits.map input).foldl update seed)

-- Decode the producer for a linear split_lse index (or the same
-- split_out base divided by 128). One group owns one query head.
def producer (slot : Nat) : Nat × Nat × Nat :=
  let th := slot / 16
  (th / 24 * 8 + th % 24 / 3, th % 3, slot % 16)

def slot (t kv g split : Nat) := (t * 24 + kv * 3 + g) * 16 + split

theorem scratch_owner (t : Nat) (kv : Fin 8) (g : Fin 3) (i : Nat) (hi : i < 16) :
    producer (slot t kv g i) = (t * 8 + kv.val, g.val, i) := by
  simp only [producer, slot, Prod.mk.injEq]
  omega

def orderedRow (swa : Bool) (start t kv g : Nat) (read : Read I) : List B :=
  (List.range 16).map fun i =>
    let (y, group, s) := producer (slot t kv g i)
    worker seed update summary swa start y group s read

-- Only the visible portion of this head must agree, independently of
-- the hypothetical future keys in the eight-row verification buffer.
theorem same_row (swa : Bool) (start : Nat) (t kv : Fin 8) (g : Fin 3)
    (batch single : Read I) (reduce : List B → C)
    (ok : ∀ k, first swa (start + t.val) ≤ k → k ≤ start + t.val →
      batch t kv g k = single 0 kv g k) :
    reduce (orderedRow seed update summary swa start t kv g batch) =
    reduce (orderedRow seed update summary swa (start + t) 0 kv g single) := by
  congr 1
  apply List.map_congr_left
  intro i hi
  have h := List.mem_range.mp hi
  rw [scratch_owner _ kv g i h, scratch_owner _ kv g i h]
  have qt : (t.val * 8 + kv.val) / 8 = t.val := by omega
  have rt : (t.val * 8 + kv.val) % 8 = kv.val := by omega
  have q0 : (0 * 8 + kv.val) / 8 = 0 := by omega
  have r0 : (0 * 8 + kv.val) % 8 = kv.val := by omega
  simp only [worker, qt, rt, q0, r0, Nat.add_zero]
  have same : (keys swa (start + t) i).map (batch t kv g) =
      (keys swa (start + t) i).map (single 0 kv g) := by
    apply List.map_congr_left
    intro k hk
    obtain ⟨a, b⟩ := key_bounds _ _ _ _ hk
    exact ok k a b
  rw [same]

end Attention
