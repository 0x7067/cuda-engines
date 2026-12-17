import Sparse

/-!
Qwen4 QSA selection on SM86. We model a full-warp unsigned reduction as
the sum of its 32 inputs. As in Sparse, assume synchronized shared memory,
correct histogram counts and inclusive scans, and counts that fit in a word.
The comparisons below use the same one-based ranks as Sparse.pick.
-/
namespace RadixRank
open Sparse

-- Each lane contributes its count only for an earlier span. Inactive
-- lanes contribute zero even when the block contains just eight warps.
def reduceBefore (counts : Nat → Nat) (active : Nat) :=
  sum (fun lane => if lane < active then counts lane else 0) 0 32

theorem masked (counts : Nat → Nat) {active : Nat} (bound : active ≤ 32) :
    reduceBefore counts active = sum counts 0 active := by
  have scan (n : Nat) :
      sum (fun lane => if lane < active then counts lane else 0) 0 n =
        sum counts 0 (min active n) := by
    induction n with
    | zero => simp [sum]
    | succ n ih =>
      rw [sum, ih, Nat.zero_add]
      by_cases h : n < active
      · rw [if_pos h, Nat.min_eq_right (by omega), Nat.min_eq_right (by omega), sum, Nat.zero_add]
      · rw [if_neg h, Nat.min_eq_left (by omega), Nat.min_eq_left (by omega), Nat.add_zero]
  exact (scan 32).trans (by rw [Nat.min_eq_left bound])

-- Applies independently to strict winners and threshold ties in
-- qsa_emit_ordered. Each base counts precisely the earlier block IDs.
theorem emission (p : Nat → Bool) (n span w threads : Nat)
    (cta : threads = 256 ∨ threads = 1024) (hw : w < threads / 32) :
    reduceBefore (warpFlags p n span) w =
      (((List.range n).take (w*span)).filter p).length := by
  rw [masked _ (by omega), warp_prefix]

-- The binary selector also needs the complete count of strict winners.
theorem binary_offset (p : Nat → Bool) (n : Nat) :
    reduceBefore (warpFlags p n (((n+256-1)/256)*32)) 8 =
      ((List.range n).filter p).length := by
  rw [masked _ (by decide)]
  exact all_warps p n 256 (Or.inl rfl)

-- Threads 0..255 own digits 255..0. Each warp sums one group of 32.
def digit (w lane : Nat) := 255 - (32*w + lane)
def group (bins : Nat → Nat) (w : Nat) := sum (fun i => bins (digit w i)) 0 32
def prior (bins : Nat → Nat) (w lane : Nat) := sum (fun i => bins (digit w i)) 0 lane

variable {a bins : Nat → Nat} {rank k w lane : Nat}

-- a d includes keys with a larger prefix, followed by digits d..255.
theorem lanes (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (hw : w < 8) (hl : lane ≤ 32) :
    a (256 - 32*w - lane) = a (256 - 32*w) + prior bins w lane := by
  unfold prior
  induction lane with
  | zero => simp [sum]
  | succ i ih =>
    have prev := ih (by omega)
    have step := counts (digit w i) (by unfold digit; omega)
    rw [show digit w i + 1 = 256 - 32*w - i by unfold digit; omega, prev] at step
    rw [sum, Nat.zero_add, ← Nat.add_assoc,
        show 256 - 32*w - (i+1) = digit w i by unfold digit; omega]
    exact step

theorem groups (counts : ∀ d < 256, a d = a (d+1) + bins d) (hw : w ≤ 8) :
    a (256 - 32*w) = a 256 + reduceBefore (group bins) w := by
  rw [masked _ (by omega)]
  induction w with
  | zero => simp [sum]
  | succ i ih =>
    rw [sum, Nat.zero_add, ← Nat.add_assoc, ← ih (by omega),
        show 256 - 32*(i+1) = 256 - 32*i - 32 by omega]
    exact lanes counts (by omega) (Nat.le_refl 32)

-- Test the group first, then the lane within it. The exclusive lane
-- count is the inclusive scan minus this digit's histogram count.
def writes (bins : Nat → Nat) (rank w lane : Nat) :=
  let before := reduceBefore (group bins) w
  let left := rank - before
  let bin := bins (digit w lane)
  let inclusive := prior bins w lane + bin
  before < rank ∧ rank ≤ before + group bins w ∧
    inclusive - bin < left ∧ left ≤ inclusive

def result (bins : Nat → Nat) (rank w lane : Nat) :=
  (digit w lane, rank - reduceBefore (group bins) w - prior bins w lane)

theorem crossing (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (r : rank = k - a 256) (hw : w < 8) (hl : lane < 32) :
    writes bins rank w lane ↔ a (digit w lane + 1) < k ∧ k ≤ a (digit w lane) := by
  have start := groups counts (Nat.le_of_lt hw)
  have stop : a (256 - 32*w - 32) = a (256 - 32*w) + group bins w :=
    lanes counts hw (Nat.le_refl 32)
  have prev := lanes counts hw (Nat.le_of_lt hl)
  rw [show 256 - 32*w - lane = digit w lane + 1 by unfold digit; omega] at prev
  have step := counts (digit w lane) (by unfold digit; omega)
  have tail := sum_counts counts (256 - 32*w - 32) (31 - lane) (by omega)
  rw [show 256 - 32*w - 32 + (31 - lane) = digit w lane by unfold digit; omega] at tail
  simp only [writes, Nat.add_sub_cancel]
  omega

-- Exactly the thread owning the serial selector's digit writes. Its
-- residual rank is also identical, so the next byte sees the same inputs.
theorem winner (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (lo : k ≤ a 0) (hi : a 256 < k) (r : rank = k - a 256) :
    let v := pick bins rank
    let tid := 255 - v.1
    (tid / 32 < 8 ∧ tid % 32 < 32 ∧ writes bins rank (tid / 32) (tid % 32)) ∧
    ∀ w lane, w < 8 → lane < 32 → writes bins rank w lane →
      32*w + lane = tid ∧ result bins rank w lane = v := by
  have spec := pick_found counts lo hi r
  have bound := spec.1
  dsimp only
  constructor
  · refine ⟨by omega, by omega, ?_⟩
    rw [crossing counts r (by omega) (by omega)]
    rw [show digit ((255 - (pick bins rank).1) / 32) ((255 - (pick bins rank).1) % 32) =
          (pick bins rank).1 by unfold digit; omega]
    exact ⟨spec.2.1, spec.2.2.1⟩
  · intro w lane hw hl writes'
    obtain ⟨upper, lower⟩ := (crossing counts r hw hl).mp writes'
    have start := groups counts (Nat.le_of_lt hw)
    have prev := lanes counts hw (Nat.le_of_lt hl)
    rw [show 256 - 32*w - lane = digit w lane + 1 by unfold digit; omega] at prev
    have found : Found a k 256 (result bins rank w lane) := by
      refine ⟨show digit w lane < 256 by unfold digit; omega, upper, lower, ?_⟩
      simp only [result]
      omega
    have same := writer_unique counts found spec
    refine ⟨?_, same⟩
    have d := congrArg Prod.fst same
    simp only [result, digit] at d
    omega

-- The new block barrier orders the rank reads in all eight digit warps
-- before the single write, including when the writer is outside warp 0.
theorem synchronized (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (lo : k ≤ a 0) (hi : a 256 < k) (r : rank = k - a 256)
    (load : Fin 256 → Nat) (sync write next : Nat)
    (before : ∀ t, load t < sync) (after : sync ≤ write) (t : Fin 256)
    (active : writes bins (rankRead rank next (load t) write) (t.val/32) (t.val%32)) :
    result bins (rankRead rank next (load t) write) (t.val/32) (t.val%32) = pick bins rank := by
  have seen : rankRead rank next (load t) write = rank :=
    if_pos (Nat.lt_of_lt_of_le (before t) after)
  rw [seen] at active ⊢
  exact ((winner counts lo hi r).2 _ _ (by omega) (by omega) active).2

-- In the most significant byte, the old descending loop performed at
-- least five five-shuffle scans before reaching any encoded score. Now
-- only the winning warp performs that scan. This counts shuffle steps,
-- excluding costs such as the new block barrier and group reductions.
theorem high_byte_scans (bits : Nat) :
    let d := scoreKey bits / 2^24
    let serial := 5 * ((255-d)/32 + 1)
    25 ≤ serial ∧ serial ≤ 40 := by
  have := (key_classes bits).1
  dsimp only
  omega

-- A winning singleton bin has no remaining tie to resolve. Its member
-- must still be emitted after every strict winner, even if its ID is zero.
theorem singleton_rank (active : writes bins rank w lane)
    (one : bins (digit w lane) = 1) : (result bins rank w lane).2 = 1 := by
  simp only [writes, Nat.add_sub_cancel] at active
  simp only [result]
  omega

-- Division by the remaining byte weight preserves strict and equal
-- comparisons against this key because no other key shares its prefix.
theorem singleton {xs : List Nat} {s p d : Nat}
    (hs : 0 < s) (one : hist xs s p d = 1) :
    ∃ x ∈ xs, x / s = p*256+d ∧ ∀ y ∈ xs,
      (x < y ↔ p*256+d < y/s) ∧ (x = y ↔ p*256+d = y/s) := by
  unfold hist at one
  obtain ⟨x, only⟩ := List.length_eq_one_iff.mp one
  simp only [← Nat.div_div_eq_div_mul] at only
  have xm : x ∈ xs.filter (fun y => decide (y/s/256 = p ∧ y/s%256 = d)) := by
    rw [only]; simp
  obtain ⟨hx, ok⟩ := List.mem_filter.mp xm
  rw [decide_eq_true_eq] at ok
  refine ⟨x, hx, by omega, ?_⟩
  intro y hy
  have eq : p*256+d = y/s → x = y := by
    intro q
    have mem : y ∈ xs.filter (fun y => decide (y/s/256 = p ∧ y/s%256 = d)) :=
      List.mem_filter.mpr ⟨hy, decide_eq_true (by omega)⟩
    rw [only, List.mem_singleton] at mem
    exact mem.symm
  constructor
  · constructor
    · intro lt
      have : x/s ≤ y/s :=
        (Nat.le_div_iff_mul_le hs).mpr (Nat.le_trans (Nat.div_mul_le_self x s) (Nat.le_of_lt lt))
      omega
    · intro lt
      apply Nat.lt_of_not_ge
      intro h
      have : y/s ≤ x/s :=
        (Nat.le_div_iff_mul_le hs).mpr (Nat.le_trans (Nat.div_mul_le_self y s) h)
      omega
  · exact ⟨by rintro rfl; omega, eq⟩

-- The selected prefix brackets k. Comparing the truncated keys gives
-- exactly the two full-width emission predicates and the same tie count.
open Selection

theorem early_exit {xs : List Nat} {p d shift k : Nat}
    (hd : d < 256) (one : hist xs (2^shift) p d = 1)
    (lo : k ≤ hits ((p*256+d)*2^shift) xs)
    (hi : hits ((p*256+(d+1))*2^shift) xs < k)
    (pos : 0 < k) (fit : k ≤ xs.length) (keys : ∀ x ∈ xs, x < 2^32) :
    let v := radix xs k
    v.2 = 1 ∧ ∀ y ∈ xs,
      (v.1 < y ↔ p*256+d < y >>> shift) ∧ (v.1 = y ↔ p*256+d = y >>> shift) := by
  have hs : 0 < 2^shift := Nat.pow_pos (by decide)
  obtain ⟨x, _, _, flags⟩ := singleton hs one
  have high : hits ((p*256+(d+1))*2^shift) xs = hits (x+1) xs := by
    unfold hits
    congr 1
    apply List.filter_congr
    intro y hy
    rw [decide_eq_decide, ← Nat.le_div_iff_mul_le hs, ← Nat.add_assoc]
    have := (flags y hy).1
    omega
  have low : hits ((p*256+d)*2^shift) xs = hits x xs := by
    unfold hits
    congr 1
    apply List.filter_congr
    intro y hy
    rw [decide_eq_decide, ← Nat.le_div_iff_mul_le hs]
    have := flags y hy
    omega
  have count := adjacent xs p hs hd
  rw [one, high, low] at count
  rw [low] at lo
  rw [high] at hi
  obtain ⟨cut, rank⟩ := radix_cut pos fit keys
  have same := unique cut (show Cut xs k x from ⟨hi,lo⟩)
  rw [same] at rank
  dsimp only
  rw [same, rank]
  exact ⟨by omega, by simpa only [Nat.shiftRight_eq_div_pow] using flags⟩

end RadixRank
