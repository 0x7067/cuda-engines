import Std

/-!
The Qwen top-k fallback visits contiguous groups of 32 IDs in each warp.
For any fixed selection mask the destination must depend only on the
number of selected tokens with lower IDs. Floating-point cutoff selection
and CUDA synchronization are separate obligations.
-/
namespace TieOrder

def groups (v : Nat) := (v + 1023) / 1024

def index (v warp group lane : Nat) := (warp * groups v + group) * 32 + lane

theorem cover (v i : Nat) (hi : i < v) :
    let w := (i / 32) / groups v
    let g := (i / 32) % groups v
    w < 32 ∧ g < groups v ∧ i % 32 < 32 ∧ index v w g (i % 32) = i := by
  have pos : 0 < groups v := by unfold groups; omega
  have bound : i / 32 < 32 * groups v := by unfold groups; omega
  exact ⟨(Nat.div_lt_iff_lt_mul pos).2 bound, Nat.mod_lt _ pos, by omega, by
    unfold index
    rw [Nat.mul_comm (_ / groups v), Nat.div_add_mod, Nat.mul_comm (i / 32), Nat.div_add_mod]⟩

theorem ordered (v a b g h i j : Nat)
    (hg : g < groups v) (hi : i < 32)
    (order : a < b ∨ (a = b ∧ (g < h ∨ (g = h ∧ i < j)))) :
    index v a g i < index v b h j := by
  unfold index
  rcases order with lt|⟨rfl, h⟩
  · have := Nat.mul_le_mul_right (groups v) lt
    rw [Nat.succ_mul] at this
    omega
  · omega

def count (xs : List Bool) := xs.count true

def rank (otherWarps priorGroups earlierLanes : List Bool) :=
  count otherWarps + count priorGroups + count earlierLanes

theorem token_order (warps groups lanes : List Bool) :
    rank warps groups lanes = count (warps ++ groups ++ lanes) := by
  simp [rank, count, List.count_append, Nat.add_assoc]

theorem advance (warps groups group : List Bool) :
    rank warps groups [] + count group = rank warps (groups ++ group) [] := by
  simp [rank, count, List.count_append, Nat.add_assoc]

theorem compact_bound (a b c rest : List Bool)
    (small : count (a ++ b ++ c ++ true :: rest) ≤ 8192) :
    rank a b c < 8192 := by
  rw [token_order]
  simp only [count, List.count_append, List.count_cons_self] at *
  omega

theorem strictly_increasing (before between : List Bool) :
    count before < count (before ++ true :: between) := by
  simp [count, List.count_append]

theorem keep (xs : List Bool) (greater k : Nat) :
    count xs < k - greater ↔ greater + count xs < k := by omega

-- Independent scheduling of two equal tokens cannot decide a stable tie.
theorem old_counterexample :
    (0 : Nat) < 1 ∧ ¬ (1 : Nat) < 1 ∧
    ([1, 0] : List Nat).take 1 ≠ [0, 1].take 1 := by decide


-- A ballot masks out padded tokens. The low-bit mask used by next()
-- has no shifts by 32 and its popcount is exactly the earlier-lane rank.
def popcount (bits : Nat) := (List.range 32).countP bits.testBit

theorem ballot (bits lane : Nat) (h : lane < 32) :
    popcount (bits &&& (2^lane - 1)) = (List.range lane).countP bits.testBit := by
  unfold popcount
  have eq : List.range 32 = List.range lane ++
      (List.range (32-lane)).map (lane + ·) := by
    simpa only [show lane + (32-lane) = 32 by omega] using
      (List.range_add (n := lane) (m := 32-lane))
  rw [eq, List.countP_append]
  have high : ((List.range (32-lane)).map (lane + ·)).countP
      (bits &&& (2^lane-1)).testBit = 0 := by
    rw [List.countP_eq_zero]
    intro i hi
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp hi
    simp [Nat.testBit_and, Nat.testBit_two_pow_sub_one, show ¬ lane + j < lane by omega]
  rw [high, Nat.add_zero, List.countP_eq_length_filter, List.countP_eq_length_filter]
  congr 1
  apply List.filter_congr
  intro i hi
  simp [Nat.testBit_and, Nat.testBit_two_pow_sub_one, List.mem_range.mp hi]

-- The stable rule keeps a complete prefix of the ties even when the
-- cutoff is set by top-p and leaves fewer ties than the remaining budget.
theorem tie_count (ties budget : Nat) :
    ((List.range ties).filter fun i => decide (i < budget)).length = min ties budget := by
  induction ties with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih]
    by_cases hb : n < budget <;> simp [hb] <;> omega

end TieOrder
