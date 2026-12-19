import Std

/-!
Index and resource checks for the four-stream verifier. Model launch sizes
with natural numbers. The bounds assume one unbranched draft per active
sequence, and the minimum remaining length across the batch. GPU arithmetic
and timing are tested separately.
-/
namespace GlimmerFour

def policy (budget score longest lowest : Nat) : Nat :=
  if score < 72 then 1
  else if budget = 24 ∧ longest < 8192 ∧ 184 ≤ score ∧ 128 ≤ lowest then 5 else 3

theorem third_tile (b s l m : Nat) (h : 3 < policy b s l m) :
    b = 24 ∧ l < 8192 ∧ 184 ≤ s ∧ 128 ≤ m := by
  unfold policy at h
  split at h
  · omega
  · split at h
    · assumption
    · omega

def limit (budget : Nat) := if budget == 24 then 5 else 3

def depth (budget active configured remaining cap : Nat) : Nat :=
  min (min (min (min (limit budget) configured) remaining) (budget / active - 1)) cap

theorem safe_shape (budget active configured remaining cap : Nat)
    (positive : 0 < active) (fits : active ≤ budget) :
    let d := depth budget active configured remaining cap
    active * (d + 1) ≤ budget ∧ d ≤ configured ∧ d ≤ remaining ∧ d ≤ limit budget ∧ d ≤ cap := by
  have one : 1 ≤ budget / active := (Nat.le_div_iff_mul_le positive).mpr (by simpa using fits)
  dsimp [depth]
  constructor
  · rw [Nat.mul_comm]
    apply (Nat.le_div_iff_mul_le positive).mp
    omega
  · omega

theorem four_ceilings :
    depth 8 4 3 256 3 = 1 ∧ depth 12 4 3 256 3 = 2 ∧ depth 12 3 3 256 3 = 3 ∧
    depth 16 4 3 256 3 = 3 ∧ depth 24 4 5 256 5 = 5 := by
  decide

-- A fully accepted block commits the previous sample and all accepted
-- proposals before process_token tests capacity. Leave the last cell to
-- a non-speculative step so it cannot suppress other accepted tokens.
theorem before_context_stop (used capacity accepted d : Nat)
    (draft : 0 < d) (room : d ≤ capacity - used - 3) (ok : accepted ≤ d) :
    used + 1 + accepted + 1 < capacity := by omega

-- The input is a position-ordered single-sequence list followed by
-- padding. At a causal query q, the partition points are the first
-- live position greater than q-window (or zero), and greater than q.
theorem mask_interval (q p window i left right length : Nat)
    (range : i < length)
    (lo : i < left ↔ window ≠ 0 ∧ p + window ≤ q)
    (hi : i < right ↔ p ≤ q) :
    left ≤ i ∧ i < right ↔ i < length ∧ p ≤ q ∧ (window = 0 ∨ q - p < window) := by
  omega

theorem mask_padding (i left right length : Nat)
    (pad : length ≤ i) (bound : right ≤ length) : ¬ (left ≤ i ∧ i < right) := by
  omega

-- If each stored position maps to a live cell of that position, and
-- the number of positions equals the number of live cells, the cache
-- cannot omit a live cell. This includes rollback and repeated positions.
theorem order_complete (live cached : List (Nat × Nat)) (unique : cached.Nodup)
    (present : cached ⊆ live) (count : cached.length = live.length) :
    ∀ c ∈ live, c ∈ cached := by
  induction cached generalizing live with
  | nil =>
    have empty : live = [] := List.length_eq_zero_iff.mp count.symm
    simp [empty]
  | cons c rest ih =>
    obtain ⟨fresh, distinct⟩ := List.nodup_cons.mp unique
    have hc : c ∈ live := present (by simp)
    have sub : rest ⊆ live.erase c := by
      intro x hx
      have ne : x ≠ c := fun eq => fresh (eq ▸ hx)
      exact (List.mem_erase_of_ne ne).mpr (present (List.mem_cons_of_mem _ hx))
    have len : rest.length = (live.erase c).length := by
      rw [List.length_erase_of_mem hc, ← count, List.length_cons]
      omega
    intro x hx
    by_cases eq : x = c
    · simp [eq]
    · exact List.mem_cons_of_mem _ (ih _ distinct sub len x ((List.mem_erase_of_ne eq).mpr hx))

theorem ewma_bounded (previous accepted proposed : Nat)
    (hp : 0 < proposed) (hprev : previous ≤ 256) (ha : accepted ≤ proposed) :
    (7 * previous + (accepted * 256) / proposed + 4) / 8 ≤ 256 := by
  have hr : accepted * 256 / proposed ≤ 256 := by
    apply Nat.le_of_lt_succ
    apply (Nat.div_lt_iff_lt_mul hp).mpr
    omega
  omega

-- A 128-thread CTA visits 8 blocks per pass, with 16 distinct packed
-- dot-product lanes per block. The same lane visits the same K indices
-- for each column. Consecutive row tiles partition the output rows.
theorem lane (block sub : Nat) (hs : sub < 16) :
    let tid := (block % 8) * 16 + sub
    tid < 128 ∧ tid % 16 = sub ∧ tid / 16 + 8 * (block / 8) = block := by
  dsimp
  omega

theorem distribute (rows col row : Nat) (hr : row < rows) :
    let out := col * rows + row
    out / rows = col ∧ out % rows = row ∧ out % 4 + 4 * (out / 4) = out := by
  have hpos : 0 < rows := by omega
  dsimp
  rw [Nat.add_comm (col * rows), Nat.add_mul_div_right _ _ hpos,
      Nat.div_eq_of_lt hr, Nat.zero_add, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]
  exact ⟨rfl, rfl, Nat.mod_add_div _ _⟩

theorem equal_share : 4 * (260000 + 512) + 6528 = 1048576 := by decide

-- IMMA covers the first eight columns and the four-column tail with
-- different lane maps. Both halves of the tail read valid Q8_1 columns.
theorem imma_pack12 (lane : Nat) (hl : lane < 32) :
    lane / 4 < 8 ∧ 8 + lane / 4 % 4 < 12 ∧
    8 + lane / 4 % 4 = 8 + (lane % 16) / 4 ∧
    (4 * (lane % 2) + lane / 16) + 2 < 8 := by omega

-- The four emitting lanes (0, 8, 16, 24) in each warp select the row
-- half and the low bit of the column. Recover the unique coordinates
-- for each output, including a masked last group of 5..7 columns.
theorem imma_store (row col : Nat) (hr : row < 16) (hc : col < 16) :
    let warp := row % 8
    let lane := (row / 8) * 16 + (col % 2) * 8
    let group := col / 8
    let j := col % 8 / 2
    warp < 8 ∧ lane < 32 ∧ lane % 8 = 0 ∧ group < 2 ∧ j < 4 ∧
    warp + lane / 16 * 8 = row ∧ 8 * group + 2 * j + lane / 8 % 2 = col := by
  dsimp
  omega

theorem imma_store_inverse (warp lane group j : Nat) (hw : warp < 8)
    (hl : lane < 32) (emit : lane % 8 = 0) (hg : group < 2) (hj : j < 4) :
    let row := warp + lane / 16 * 8
    let col := 8 * group + 2 * j + lane / 8 % 2
    row < 16 ∧ col < 16 ∧ row % 8 = warp ∧ col / 8 = group ∧
    col % 8 / 2 = j ∧ (row / 8) * 16 + (col % 2) * 8 = lane := by
  dsimp
  omega

-- The tensor kernel loads one unit each iteration for 32-row tiles or
-- three column groups. Pairing iterations preserves the two-unit serial
-- schedule for each warp and covers exactly the same K indices.
def unitAt (warp iter : Nat) := 2 * warp + 8 * (iter / 2) + iter % 2

theorem dense_next (warp i : Nat) :
    unitAt warp (i + 1) = unitAt warp i + (if i % 2 = 1 then 7 else 1) := by
  unfold unitAt
  split <;> omega

theorem serial_order (warp step : Nat) :
    unitAt warp (2 * step) = 2 * warp + 8 * step ∧
    unitAt warp (2 * step + 1) = 2 * warp + 8 * step + 1 := by
  unfold unitAt
  omega

theorem unit_inverse (u : Nat) :
    unitAt (u % 8 / 2) (2 * (u / 8) + u % 2) = u ∧ u % 8 / 2 < 4 := by
  unfold unitAt
  omega

theorem unique_unit (w i : Nat) (hw : w < 4) :
    unitAt w i % 8 / 2 = w ∧ 2 * (unitAt w i / 8) + unitAt w i % 2 = i := by
  unfold unitAt
  omega

-- The GGUF header check in uniform.h enforces these repeated bytes.
-- Decoding either half of the eight Q4_K groups recovers scale 1 and m.
theorem packed_scale (m : Nat) (hm : m < 64) :
    let a := 1
    let b := m + 64 * (m / 16)
    let c := 1 + 16 * (m % 16)
    b < 256 ∧ c < 256 ∧ a % 64 = 1 ∧ b % 64 = m ∧
    c % 16 + 16 * (a / 64) = 1 ∧ c / 16 + 16 * (b / 64) = m := by
  dsimp
  omega

end GlimmerFour
