import Std

/-!
W8A16 Marlin decode, M = 1..8, one K partition. Coordinates count BF16
elements. The model assumes aligned disjoint buffers, no index overflow,
cp.async zero fill and completion before the CTA barrier, and a second
barrier before tile reuse. The MMA, scaling and BF16 output conversion are
unchanged deterministic operations on the same ordered fragments.
-/
namespace MarlinW8

-- The original 128 threads each populate two eight-element vectors. When
-- M ≤ 8 only the first 64 threads' vectors can be read. Redistribute those
-- vectors to the full CTA, one per thread.
def oldRow (t : Nat) := t / 8
def oldCol (t part : Nat) := t % 8 * 16 + part * 8
def row (t : Nat) := t / 16
def col (t : Nat) := t % 16 * 8

theorem schedule (t : Fin 128) :
    t.val / 2 < 64 ∧ oldRow (t.val / 2) = row t ∧ oldCol (t.val / 2) (t.val % 2) = col t := by
  unfold oldRow oldCol row col
  omega

theorem owner (r : Fin 8) (c : Fin 128) :
    let t := r.val * 16 + c.val / 8
    t < 128 ∧ row t = r.val ∧ col t + c.val % 8 = c.val ∧
    (∀ j : Fin 128, ∀ e : Fin 8, row j = r.val → col j + e.val = c.val →
      j.val = t ∧ e.val = c.val % 8) := by
  dsimp [row, col]
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro j e a b
  omega

theorem shared_bounds (t : Fin 128) :
    row t < 8 ∧ col t + 8 ≤ 128 ∧ (row t * 136 + col t) % 8 = 0 ∧
    row t * 136 + col t + 8 ≤ 8 * 136 := by
  unfold row col
  omega

theorem disjoint (i j : Fin 128) (a b : Fin 8)
    (same : row i * 136 + col i + a.val = row j * 136 + col j + b.val) :
    i = j ∧ a = b := by
  unfold row col at same
  constructor <;> apply Fin.ext <;> omega

-- A suppressed copy still receives an address in row zero.
def srcRow (M t : Nat) := if row t < M then row t else 0

theorem global_bounds (M K g : Nat) (t : Fin 128) (positive : 0 < M)
    (aligned : K % 128 = 0) (valid : g < K / 128) :
    let start := srcRow M t * K + g * 128 + col t
    start % 8 = 0 ∧ start + 8 ≤ M * K := by
  have bound : srcRow M t + 1 ≤ M := by unfold srcRow; split <;> omega
  have last := Nat.mul_le_mul_right K bound
  rw [Nat.succ_mul] at last
  have multiple : srcRow M t * K % 8 = 0 := by
    rw [Nat.mul_mod, show K % 8 = 0 by omega, Nat.mul_zero]
  dsimp [col]
  omega

variable {A B : Type}

def original (x : Nat → A) (zero : A) (M K g t part e : Nat) :=
  if oldRow t < M then x (oldRow t * K + g * 128 + oldCol t part + e) else zero

def staged (x : Nat → A) (zero : A) (M K g t e : Nat) :=
  if row t < M then x (srcRow M t * K + g * 128 + col t + e) else zero

theorem copied (x : Nat → A) (zero : A) (M K g : Nat) (t : Fin 128) (e : Fin 8) :
    staged x zero M K g t e =
    original x zero M K g (t.val / 2) (t.val % 2) e := by
  unfold staged srcRow original
  rw [(schedule t).2.1, (schedule t).2.2]
  split <;> simp_all

-- lane/4 is an MMA row. Each instruction consumes two BF16 pairs
-- eight columns apart, from one of four 16-column slices per 64-column half.
def column (lane : Fin 32) (half : Fin 2) (q : Fin 4) (part elem : Fin 2) :=
  half.val * 64 + q.val * 16 + part.val * 8 + lane.val % 4 * 2 + elem.val

theorem fragment_bounds (lane : Fin 32) (half : Fin 2) (q : Fin 4) (part elem : Fin 2) :
    lane.val / 4 < 8 ∧ column lane half q part elem < 128 := by
  unfold column
  omega

def fragments (atCell : Nat → Nat → A) :=
  fun (lane : Fin 32) (half : Fin 2) (q : Fin 4) (part elem : Fin 2) =>
    atCell (lane.val / 4) (column lane half q part elem)

theorem recurrence (x : Nat → A) (zero : A) (M K : Nat) (groups : List Nat)
    (initial : B) (step : B → Nat → (Fin 32 → Fin 2 → Fin 4 → Fin 2 → Fin 2 → A) → B) :
    groups.foldl (fun acc g => step acc g (fragments fun r c =>
      staged x zero M K g (r*16+c/8) (c%8))) initial =
    groups.foldl (fun acc g => step acc g (fragments fun r c =>
      original x zero M K g (r*8+c/16) (c/8%2) (c%8))) initial := by
  suffices same : ∀ g,
      (fragments fun r c => staged x zero M K g (r*16+c/8) (c%8)) =
      (fragments fun r c => original x zero M K g (r*8+c/16) (c/8%2) (c%8)) by
    simp only [same]
  intro g
  funext lane half q part elem
  obtain ⟨rowBound, colBound⟩ := fragment_bounds lane half q part elem
  generalize h : column lane half q part elem = c at colBound
  let r := lane.val / 4
  have t : r*16+c/8 < 128 := by unfold r; omega
  dsimp [fragments]
  rw [h, copied x zero M K g ⟨_, t⟩ ⟨c%8, by omega⟩]
  dsimp
  rw [show (r*16+c/8)/2 = r*8+c/16 by omega, show (r*16+c/8)%2 = c/8%2 by omega]

-- Scheduled 16-byte shared writes, including zero fills. The number of
-- valid global bytes read is unchanged. Neither count predicts wall time.
theorem store_count (groups : Nat) (positive : 0 < groups) :
    128 * groups < 2 * 128 * groups ∧ 8 * 136 * 2 = 2176 ∧ 16 * 136 * 2 = 4352 := by
  omega

end MarlinW8
