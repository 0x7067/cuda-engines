import Binary32

/-!
Qwen3.8 sample_pick_kernel. A candidate qualifies when its mass is
positive and its inclusive cumulative mass reaches the draw. Key order is
exact for arbitrary Boolean tests, including rounded cumulative sums.
The two-level probability calculation below needs exact sums.
-/
namespace Cdf

open Reference

-- test_decode_exact --cdf, in units of 2^-149. All four masses sum to
-- one. Rounding the sum of the first two then subtracting the second
-- yields an exact binary32 number strictly above the chosen draw.
theorem gap :
    Binary32.rounds (units 0x3d800005 + units 0x3f000000) 0x3f100001 ∧
    units 0x3d800005 + units 0x3f000000 + units 0x3dfffffb + units 0x3ea00000 =
      units 0x3f800000 ∧
    units 0x3f100001 - units 0x3f000000 = units 0x3d800008 ∧
    units 0x3d800005 < units 0x3d800006 ∧ units 0x3d800006 < units 0x3d800008 ∧
    units 0x3d800006 < units 0x3f100001 := by
  refine ⟨⟨by unfold Binary32.finite; decide, ?_⟩, by decide⟩
  intro v _
  by_cases same : v = 0x3f100001
  · subst v; exact Or.inr ⟨rfl, Nat.le_refl _⟩
  left
  have near : units 0x3f100000 + units 0x3f100001 <
      2 * (units 0x3d800005 + units 0x3f000000) := by decide
  have above : units 0x3d800005 + units 0x3f000000 < units 0x3f100001 := by decide
  by_cases pos : v < 2^31
  · by_cases low : v < 0x3f100000
    · have := Binary32.positive_order _ _ low (by decide)
      omega
    by_cases eq : v = 0x3f100000
    · subst v; omega
    have := Binary32.positive_order 0x3f100001 v (by omega) pos
    omega
  · have neg : units v ≤ 0 := by
      unfold units
      rw [if_neg (show ¬ v < 2147483648 from pos)]
      omega
    have : 0 < units 0x3f100000 := by decide
    omega

variable (n : Nat) (pos reaches : Nat → Bool)

def key (i : Nat) :=
  if i < n ∧ pos i then (if reaches i then i else 2*n - 1 - i) else 2*n

def index (k : Nat) := if k ≥ 2*n then 0 else if k < n then k else 2*n - 1 - k

-- A positive int32 width fits even when doubled in an unsigned key.
theorem key_bounds (i : Nat) (h : n < 2^31) :
    key n pos reaches i ≤ 2*n ∧ 2*n < 2^32 ∧
      (i < n → i ≤ 2*n - 1 ∧ index n (2*n - 1 - i) = i) := by
  unfold key index
  split <;> repeat' split
  all_goals omega

def best : List Nat → Nat
  | [] => 2*n
  | i :: is => min (key n pos reaches i) (best is)

theorem merge (xs ys : List Nat) :
    best n pos reaches (xs ++ ys) = min (best n pos reaches xs) (best n pos reaches ys) := by
  induction xs with
  | nil =>
    have h : best n pos reaches ys ≤ 2*n := by
      cases ys with
      | nil => exact Nat.le_refl _
      | cons i is =>
        simp only [best, key]
        split <;> repeat' split
        all_goals omega
    exact (Nat.min_eq_right h).symm
  | cons x xs ih => simp [best, ih, Nat.min_assoc]

theorem order {xs ys : List Nat} (perm : xs.Perm ys) :
    best n pos reaches xs = best n pos reaches ys := by
  induction perm with
  | nil => rfl
  | cons x _ ih => simp [best, ih]
  | swap => simp only [best]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

-- The token loop can stop at the first tile with a crossing, because
-- every unvisited token has a larger ID. No monotonicity of the rounded
-- cumulative values is used here.
theorem stop {xs ys : List Nat} {k : Nat}
    (hit : best n pos reaches xs = k) (hk : k < n)
    (later : ∀ j ∈ ys, k < j) : best n pos reaches (xs ++ ys) = k := by
  rw [merge, hit]
  apply Nat.min_eq_left
  induction ys with
  | nil => unfold best; omega
  | cons j ys ih =>
    have hj := later j (by simp)
    have hs := ih fun i mem => later i (List.mem_cons_of_mem _ mem)
    simp only [best, key]
    split <;> repeat' split
    all_goals omega

private theorem least {xs : List Nat} {i : Nat} (mem : i ∈ xs)
    (le : ∀ j, key n pos reaches i ≤ key n pos reaches j) :
    best n pos reaches xs = key n pos reaches i := by
  have lower : ∀ ys, key n pos reaches i ≤ best n pos reaches ys := by
    intro ys
    induction ys with
    | nil => simpa [key, best] using le n
    | cons j ys ih => exact Nat.le_min.mpr ⟨le j, ih⟩
  apply Nat.le_antisymm _ (lower xs)
  induction xs with
  | nil => simp at mem
  | cons j ys ih =>
    cases List.mem_cons.mp mem with
    | inl eq => exact eq ▸ Nat.min_le_left _ _
    | inr rest => exact Nat.le_trans (Nat.min_le_right _ _) (ih rest)

-- Warp order, padding and the presence of several hits are immaterial.
theorem first {xs : List Nat} {i : Nat} (mem : i ∈ xs) (hi : i < n)
    (hp : pos i) (hr : reaches i)
    (early : ∀ j, j < n → pos j → reaches j → i ≤ j) :
    best n pos reaches xs = i := by
  rw [least n pos reaches mem, show key n pos reaches i = i by simp [key, hi, hp, hr]]
  intro j
  simp only [key, hi, hp, hr, and_self, ↓reduceIte]
  split
  · rename_i hj
    split
    · exact early j hj.1 hj.2 (by assumption)
    · omega
  · omega

-- A valid mass can remain even if every rounded comparison missed.
theorem last {xs : List Nat} {i : Nat} (mem : i ∈ xs) (hi : i < n) (hp : pos i)
    (miss : ∀ j, j < n → pos j → ¬ reaches j)
    (late : ∀ j, j < n → pos j → j ≤ i) :
    index n (best n pos reaches xs) = i := by
  have k : key n pos reaches i = 2*n - 1 - i := by simp [key, hi, hp, miss i hi hp]
  rw [least n pos reaches mem]
  · rw [k]; unfold index; split <;> repeat' split
    all_goals omega
  intro j
  rw [k]
  unfold key
  split
  · rename_i hj
    rw [if_neg (miss j hj.1 hj.2)]
    have := late j hj.1 hj.2
    omega
  · omega

-- With exact integer masses the cut is left-open, right-closed, and a
-- zero draw selects the first positive mass. No division is required.
def before (m : Nat → Nat) : Nat → Nat
  | 0 => 0
  | i+1 => before m i + m i

def sample (m : Nat → Nat) (size draw : Nat) :=
  index size (best size (fun i => decide (0 < m i))
    (fun i => decide (draw ≤ before m (i+1))) (List.range size))

private theorem monotone (m : Nat → Nat) {i j : Nat} (le : i ≤ j) :
    before m i ≤ before m j := by
  induction le with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [before]; omega

theorem choose (m : Nat → Nat) (draw i : Nat) (hi : i < n)
    (lo : before m i < max 1 draw) (up : max 1 draw ≤ before m (i+1)) :
    sample m n draw = i := by
  have positive : 0 < m i := by rw [before] at up; omega
  unfold sample
  rw [first _ _ _ (List.mem_range.mpr hi) hi]
  · unfold index; split <;> repeat' split
    all_goals omega
  · exact decide_eq_true positive
  · exact decide_eq_true (by omega)
  intro j _ hp hr
  have mass := of_decide_eq_true hp
  have crossing := of_decide_eq_true hr
  by_cases lt : j < i
  · have := monotone m lt
    rw [before] at this crossing
    omega
  · omega

private theorem exists_cut (m : Nat → Nat) (draw : Nat)
    (h : max 1 draw ≤ before m n) :
    ∃ i, i < n ∧ before m i < max 1 draw ∧ max 1 draw ≤ before m (i+1) := by
  induction n with
  | zero => rw [before] at h; omega
  | succ n ih =>
    by_cases earlier : max 1 draw ≤ before m n
    · obtain ⟨i, hi, lo, up⟩ := ih earlier
      exact ⟨i, by omega, lo, up⟩
    · exact ⟨n, by omega, by omega, h⟩

def chunk (m : Nat → Nat) (offset : Nat) := fun i => m (offset+i)

def totals (m : Nat → Nat) (width : Nat) := fun i => before (chunk m (i*width)) width

theorem within (m : Nat → Nat) (offset len : Nat) :
    before m (offset+len) = before m offset + before (chunk m offset) len := by
  induction len with
  | zero => simp [before]
  | succ l ih => rw [Nat.add_succ, before, ih, before]; simp [chunk, Nat.add_assoc]

theorem across (m : Nat → Nat) (width : Nat) :
    before (totals m width) n = before m (n*width) := by
  induction n with
  | zero => simp [before]
  | succ i ih => rw [before, ih, Nat.succ_mul, within]; rfl

-- Pad the last chunk with zeros. The 256-way outer decision followed
-- by a draw relative to the preceding prefix matches a flat decision.
theorem two_level (m : Nat → Nat) (width draw : Nat)
    (valid : max 1 draw ≤ before m (n*width)) :
    let c := sample (totals m width) n draw
    let localDraw := draw - before (totals m width) c
    c*width + sample (chunk m (c*width)) width localDraw = sample m (n*width) draw := by
  rw [← across] at valid
  obtain ⟨c, hc, lo, up⟩ := exists_cut _ _ _ valid
  simp only [choose n _ _ c hc lo up, across]
  rw [across] at lo
  rw [before, across] at up
  unfold totals at up
  have localOk : max 1 (draw - before m (c*width)) ≤ before (chunk m (c*width)) width := by
    omega
  obtain ⟨i, hi, lower, upper⟩ := exists_cut _ _ _ localOk
  rw [choose width _ _ i hi lower upper]
  symm
  apply choose
  · have := Nat.mul_le_mul_right width hc
    rw [Nat.succ_mul] at this
    omega
  · rw [within]; omega
  · rw [Nat.add_assoc, within]; omega

end Cdf
