import Selection

/-!
Qwen4 sparse attention, qsa_indexer_radix_kernel. A score is its unsigned
binary32 key. The original threshold search is valid on [0, FLT_MAX] with
positive zero, as expected for finite sums of positive terms. The radix
search itself works over all four bytes. Assume correct, nonoverflowing
histogram counts, scans and barriers. In particular, warp prefix counts
include precisely the lower block IDs in each class. Changes in the
preceding score arithmetic or the subsequent floating-point attention
are separate.

`repaired_equal` compares the current selectors on all binary32 patterns.
`finite_radix` and `finite_binary` relate both to the original radix order.
The historical controls use `same_threshold` for the original scans,
`stable` for the CPU sort oracle and `same_scores` and `changed_keys`
for the old atomic writer. `causal` and `same_row` cover the final keys.
-/
namespace Sparse
open Selection

-- The old selector makes 31 full scans. The one-based kth key t is
-- characterized by fewer than k scores above t and at least k at t or above.
def Cut (xs : List Nat) (k t : Nat) := hits (t+1) xs < k ∧ k ≤ hits t xs

def bisect (xs : List Nat) (k : Nat) : Nat → Nat → Nat → Nat
  | 0, lo, _ => lo
  | fuel+1, lo, hi =>
    let mid := lo + (hi-lo+1)/2
    if k ≤ hits mid xs then bisect xs k fuel mid hi else bisect xs k fuel lo (mid-1)

def binary (xs : List Nat) (k : Nat) := bisect xs k 31 0 0x7f7fffff

theorem bisect_cut {xs : List Nat} {k lo hi : Nat} (fuel : Nat)
    (small : hi - lo < 2^fuel) (low : k ≤ hits lo xs) (high : hits (hi+1) xs < k)
    (le : lo ≤ hi) : Cut xs k (bisect xs k fuel lo hi) := by
  induction fuel generalizing lo hi with
  | zero =>
    rw [Nat.pow_zero] at small
    have e : hi = lo := by omega
    subst hi
    exact ⟨high, low⟩
  | succ fuel ih =>
    rw [Nat.pow_succ] at small
    simp only [bisect]
    split
    · exact ih (by omega) (by assumption) high (by omega)
    · rename_i bad
      have pos : lo < lo + (hi-lo+1)/2 := by
        apply Nat.lt_of_not_ge
        intro h
        rw [show lo + (hi-lo+1)/2 = lo by omega] at bad
        contradiction
      apply ih (by omega) low _ (by omega)
      rw [Nat.sub_add_cancel (show 1 ≤ lo + (hi-lo+1)/2 by omega)]
      omega

theorem all_keys (xs : List Nat) : hits 0 xs = xs.length := by simp [hits]

theorem no_keys {xs : List Nat} {limit : Nat} (keys : ∀ x ∈ xs, x < limit) :
    hits limit xs = 0 := by
  unfold hits
  rw [List.filter_eq_nil_iff.mpr]
  · rfl
  · exact fun x hx => by simp [keys x hx]

theorem binary_cut {xs : List Nat} {k : Nat}
    (pos : 0 < k) (fits : k ≤ xs.length) (finite : ∀ x ∈ xs, x < 0x7f800000) :
    Cut xs k (binary xs k) :=
  bisect_cut 31 (by decide) (by rwa [all_keys]) (by rw [no_keys finite]; exact pos) (by decide)

-- The GPU stores its prefix left aligned. Here p is the value of the
-- completed bytes and s = 2^shift. An accepted word has quotient p
-- before appending the digit. The histogram sums its eight shards.
def hist (xs : List Nat) (s p d : Nat) :=
  (xs.filter fun x => decide (x / (s*256) = p ∧ x / s % 256 = d)).length

theorem digit {s p d x : Nat} (hs : 0 < s) (hd : d < 256) :
    x / (s*256) = p ∧ x / s % 256 = d ↔
    (p*256+d)*s ≤ x ∧ x < (p*256+(d+1))*s := by
  rw [← Nat.div_div_eq_div_mul, ← Nat.add_assoc, Nat.succ_mul]
  have := Nat.div_eq_iff (x := x) (y := p*256+d) hs
  omega

-- One bin counts exactly the keys lost on raising the threshold to
-- the start of the following bin.
theorem adjacent (xs : List Nat) (p : Nat) {s d : Nat} (hs : 0 < s) (hd : d < 256) :
    hits ((p*256+d)*s) xs = hits ((p*256+(d+1))*s) xs + hist xs s p d := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [hits, hist, List.filter_cons, decide_eq_true_eq, digit hs hd] at *
    have le : (p*256+d)*s ≤ (p*256+(d+1))*s := Nat.mul_le_mul_right s (by omega)
    split <;> split <;> split <;> (try simp only [List.length_cons]) <;> omega

-- Descending scan with a residual one-based rank. It is used first
-- across eight groups and then within the winning group of 32.
def choose (bins : Nat → Nat) : Nat → Nat → Nat × Nat
  | 0, r => (0, r)
  | d+1, r => if r ≤ bins d then (d,r) else choose bins d (r-bins d)

def Found (a : Nat → Nat) (k n : Nat) (v : Nat × Nat) :=
  v.1 < n ∧ a (v.1+1) < k ∧ k ≤ a v.1 ∧ v.2 = k - a (v.1+1)

theorem choose_found {a bins : Nat → Nat} {k n r : Nat}
    (counts : ∀ d < n, a d = a (d+1) + bins d)
    (lo : k ≤ a 0) (hi : a n < k) (rank : r = k - a n) :
    Found a k n (choose bins n r) := by
  induction n generalizing r with
  | zero => omega
  | succ n ih =>
    have e := counts n (by omega)
    rw [choose]
    split
    · exact ⟨Nat.lt_succ_self _, hi, show k ≤ a n by omega, rank⟩
    · have prev := ih (r := r - bins n) (fun d hd => counts d (by omega)) (by omega) (by omega)
      exact ⟨Nat.lt_succ_of_lt prev.1, prev.2⟩

def sum (bins : Nat → Nat) (base : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => sum bins base n + bins (base+n)

theorem sum_counts {a bins : Nat → Nat} (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (b n : Nat) (h : b+n ≤ 256) : a b = a (b+n) + sum bins b n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have := ih (by omega)
    have := counts (b+n) (by omega)
    rw [sum, ← Nat.add_assoc b n 1]
    omega

def pick (bins : Nat → Nat) (rank : Nat) :=
  let g := choose (fun i => sum bins (i*32) 32) 8 rank
  let d := choose (fun i => bins (g.1*32+i)) 32 g.2
  (g.1*32+d.1,d.2)

theorem pick_found {a bins : Nat → Nat} {k rank : Nat}
    (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (lo : k ≤ a 0) (hi : a 256 < k) (r : rank = k - a 256) :
    Found a k 256 (pick bins rank) := by
  let g := choose (fun i => sum bins (i*32) 32) 8 rank
  have hg : Found (fun i => a (i*32)) k 8 g := by
    refine choose_found ?_ lo hi r
    intro i h
    dsimp only
    rw [Nat.succ_mul]
    exact sum_counts counts _ _ (by omega)
  obtain ⟨bg, high, low, rg⟩ := hg
  dsimp only at high low rg
  rw [Nat.succ_mul] at high rg
  let d := choose (fun i => bins (g.1*32+i)) 32 g.2
  have hd : Found (fun j => a (g.1*32+j)) k 32 d := by
    refine choose_found ?_ low high rg
    intro j hj
    exact counts (g.1*32+j) (by omega)
  obtain ⟨bd, top, bot, rd⟩ := hd
  exact ⟨show g.1*32+d.1 < 256 by omega, top, bot, rd⟩

-- In the winning group, lane 31 sees the group total. The writing
-- lane satisfies inclusive - hist[d] < left ≤ inclusive. The new
-- rank subtracts exactly the earlier lanes.
theorem warp_crossing {a bins : Nat → Nat} {k rank : Nat}
    (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (lo : k ≤ a 0) (hi : a 256 < k) (r : rank = k - a 256) :
    let v := pick bins rank
    let endDigit := (v.1 / 32 + 1) * 32
    let left := k - a endDigit
    let prior := sum bins (v.1+1) (endDigit - (v.1+1))
    prior < left ∧ left ≤ prior + bins v.1 ∧ v.2 = left - prior := by
  obtain ⟨bound, high, low, rank'⟩ := pick_found counts lo hi r
  let d := (pick bins rank).1
  let stop := (d/32+1)*32
  have le : d+1 ≤ stop := by unfold stop d; omega
  have limit : stop ≤ 256 := by unfold stop d; omega
  have before := sum_counts counts (d+1) (stop-(d+1)) (by omega)
  rw [Nat.add_sub_of_le le] at before
  have hd := counts d bound
  unfold d at hd
  dsimp only
  unfold stop d at before
  omega

-- Within a pass, a d counts entries in bins d through 255 plus the
-- previously discarded entries above the current prefix. The intervals
-- for distinct digits are disjoint, including when some bins are empty.
theorem writer_unique {a bins : Nat → Nat} {k : Nat} {x y : Nat × Nat}
    (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (hx : Found a k 256 x) (hy : Found a k 256 y) : x = y := by
  obtain ⟨bx, hx, lx, rx⟩ := hx
  obtain ⟨by', hy, ly, ry⟩ := hy
  have anti : ∀ i j, i ≤ j → j < 256 → a j ≤ a i := by
    intro i j h hj
    have t := sum_counts counts i (j-i) (by omega)
    rw [Nat.add_sub_of_le h] at t
    omega
  have same : x.1 = y.1 := by
    by_cases lt : x.1 < y.1
    · have := anti (x.1+1) y.1 lt by'
      omega
    by_cases gt : y.1 < x.1
    · have := anti (y.1+1) x.1 gt bx
      omega
    omega
  exact Prod.ext same (by rw [rx, ry, same])

-- Model one epoch of the shared rank. The preceding block barrier
-- publishes old, the next block barrier separates this epoch from the
-- following pass. A warp barrier orders all 32 loads before every store.
-- A shuffle on register values supplies no such memory-order assumption.
def rankRead (old next read write : Nat) := if read < write then old else next

theorem synchronized_pick {a bins : Nat → Nat} {k rank sync write : Nat}
    (counts : ∀ d < 256, a d = a (d+1) + bins d)
    (lo : k ≤ a 0) (hi : a 256 < k) (r : rank = k - a 256)
    (load : Fin 32 → Nat) (before : ∀ lane, load lane < sync) (after : sync ≤ write)
    (next : Nat) (lane : Fin 32) {v : Nat × Nat}
    (crossing : Found a (a 256 + rankRead rank next (load lane) write) 256 v) :
    v = pick bins rank := by
  have seen : a 256 + rankRead rank next (load lane) write = k := by
    rw [rankRead, if_pos (Nat.lt_of_lt_of_le (before lane) after)]
    omega
  rw [seen] at crossing
  exact writer_unique counts crossing (pick_found counts lo hi r)

-- With one score in each of the last two bins, the old rank 2 selects
-- digit 254 and writes residual rank 1. A late read would select 255.
-- This is a counterexample in the event model, not an observed GPU ID.
theorem mixed_epoch :
    let bins := fun i : Nat => if 254 ≤ i then 1 else 0
    let chosen := pick bins (rankRead 2 1 0 1)
    chosen = (254, 1) ∧ pick bins (rankRead 2 chosen.2 2 1) = (255, 1) := by
  decide

-- Four passes use s = 2^24, 2^16, 2^8 and 1 respectively. Prefix p
-- accounts for the high bytes already fixed. No sorting occurs here.
def refineBytes (xs : List Nat) : Nat → Nat → Nat → Nat × Nat
  | 0, p, rank => (p,rank)
  | digits+1, p, rank =>
    let v := pick (hist xs (256^digits) p) rank
    refineBytes xs digits (p*256+v.1) v.2

def radix (xs : List Nat) (k : Nat) := refineBytes xs 4 0 k

-- Each pass brackets the kth item and retains its exact rank inside
-- the new prefix. The last interval contains a single unsigned key.
theorem refine_cut {xs : List Nat} {k p rank : Nat} (digits : Nat)
    (lo : k ≤ hits (p * 256^digits) xs) (hi : hits ((p+1) * 256^digits) xs < k)
    (r : rank = k - hits ((p+1) * 256^digits) xs) :
    let v := refineBytes xs digits p rank
    Cut xs k v.1 ∧ v.2 = k - hits (v.1+1) xs := by
  induction digits generalizing p rank with
  | zero =>
    simp only [Nat.pow_zero, Nat.mul_one] at lo hi r
    exact ⟨⟨hi, lo⟩, r⟩
  | succ m ih =>
    have e (u : Nat) : u * 256^(m+1) = u * 256 * 256^m := by
      rw [Nat.pow_succ, Nat.mul_comm (256^m), Nat.mul_assoc]
    rw [e] at lo
    rw [e, Nat.succ_mul] at hi r
    have low : k ≤ hits ((p*256+0)*256^m) xs := by rwa [Nat.add_zero]
    let bins := hist xs (256^m) p
    have step : Found (fun d => hits ((p*256+d)*256^m) xs) k 256 (pick bins rank) :=
      pick_found (a := fun d => hits ((p*256+d)*256^m) xs) (bins := bins)
        (fun _ hd => adjacent xs p (Nat.pow_pos (by decide)) hd) low hi r
    dsimp only
    rw [refineBytes]
    exact ih (p := p*256+(pick bins rank).1) (rank := (pick bins rank).2)
      step.2.2.1 (by rw [Nat.add_assoc]; exact step.2.1)
      (by rw [Nat.add_assoc]; exact step.2.2.2)

theorem radix_cut {xs : List Nat} {k : Nat} (pos : 0 < k) (fits : k ≤ xs.length)
    (keys : ∀ x ∈ xs, x < 2^32) :
    Cut xs k (radix xs k).1 ∧ (radix xs k).2 = k - hits ((radix xs k).1+1) xs := by
  have empty : hits ((0+1) * 256^4) xs = 0 := no_keys keys
  apply refine_cut 4
  · rwa [Nat.zero_mul, all_keys]
  · rwa [empty]
  · rw [empty, Nat.sub_zero]

theorem antitone (xs : List Nat) {a b : Nat} (h : a ≤ b) : hits b xs ≤ hits a xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [hits, List.filter_cons, decide_eq_true_eq] at *
    split <;> split <;> (try simp only [List.length_cons]) <;> omega

theorem unique {xs : List Nat} {k a b : Nat} (ha : Cut xs k a) (hb : Cut xs k b) : a = b := by
  unfold Cut at *
  rcases Nat.lt_trichotomy a b with lt|eq|gt
  · have := antitone xs (show a+1 ≤ b from lt)
    omega
  · exact eq
  · have := antitone xs (show b+1 ≤ a from gt)
    omega

theorem same_threshold {xs : List Nat} {k : Nat}
    (pos : 0 < k) (fits : k ≤ xs.length) (finite : ∀ x ∈ xs, x < 0x7f800000) :
    (radix xs k).1 = binary xs k := by
  have keys : ∀ x ∈ xs, x < 2^32 := fun x h => Nat.lt_trans (finite x h) (by decide)
  exact unique (radix_cut pos fits keys).1 (binary_cut pos fits finite)

-- After finding the threshold the radix kernel writes two lists,
-- each in increasing block order. The CPU oracle in bench_qsa_select
-- instead sorts by score and ID, takes k, then reorders the strict prefix.
abbrev Score := Nat → Nat

def above (f : Score) (t : Nat) (ids : List Nat) := ids.filter (fun i => decide (t < f i))
def ties (f : Score) (t : Nat) (ids : List Nat) := ids.filter (fun i => decide (f i = t))

def selected (f : Score) (n k : Nat) :=
  let ids := List.range n
  if n ≤ k then ids else
    let v := radix (ids.map f) k
    above f v.1 ids ++ (ties f v.1 ids).take v.2

def priority (f : Score) (i j : Nat) :=
  decide (f i > f j ∨ (f i = f j ∧ i ≤ j))

def ascending (i j : Nat) := decide (i ≤ j)

def reference (f : Score) (n k : Nat) :=
  let ids := List.range n
  if n ≤ k then ids else
    let ranked := ids.mergeSort (priority f)
    let t := f (ranked[k-1]!)
    let keep := ranked.take k
    (above f t keep).mergeSort ascending ++ ties f t keep

theorem above_count (f : Score) (t : Nat) (ids : List Nat) :
    hits (t+1) (ids.map f) = (above f t ids).length := by
  simp [hits, List.filter_map, Function.comp_def, above, Nat.add_one_le_iff]

theorem combined (f : Score) (t : Nat) (ids : List Nat) :
    hits t (ids.map f) = (above f t ids).length + (ties f t ids).length := by
  induction ids with
  | nil => rfl
  | cons i ids ih =>
    simp only [hits, above, ties, List.map_cons, List.filter_cons, decide_eq_true_eq] at *
    split <;> split <;> split <;> (try simp only [List.length_cons]) <;> omega

theorem sorted (f : Score) (ids : List Nat) :
    (ids.mergeSort (priority f)).Pairwise (fun a b => priority f a b = true) := by
  apply List.sorted_mergeSort <;> simp [priority] <;> intros <;> omega

theorem ties_order {f : Score} {ys : List Nat} (t : Nat)
    (order : ys.Pairwise (fun a b => priority f a b = true)) :
    (ties f t ys).Pairwise (· ≤ ·) := by
  apply (order.filter (fun i => decide (f i = t))).imp_of_mem
  intro i j hi hj h
  simp [priority] at hi hj h
  omega

theorem select_kth {f : Score} {ys : List Nat} {t k : Nat}
    (order : ys.Pairwise (fun a b => priority f a b = true))
    (cut : Cut (ys.map f) k t) (fit : k ≤ ys.length) :
    f (ys[k-1]!) = t := by
  have byScore : (ys.map f).Pairwise (· ≥ ·) := by
    rw [List.pairwise_map]
    apply order.imp
    intro i j h
    simp [priority] at h
    omega
  unfold Cut at cut
  have ix : k-1 < ys.length := by omega
  have ix' : k-1 < (ys.map f).length := by rwa [List.length_map]
  have low := slot t (k-1) _ byScore ix'
  have high := slot (t+1) (k-1) _ byScore ix'
  rw [List.getElem_map] at low high
  rw [getElem!_pos ys _ ix]
  omega

-- A sorted list has contiguous strict, equal and lower regions.
theorem levels {f : Score} (t : Nat) {ys : List Nat}
    (order : ys.Pairwise (fun a b => priority f a b = true)) :
    ys = above f t ys ++ ties f t ys ++ ys.filter (fun i => decide (f i < t)) := by
  induction ys with
  | nil => rfl
  | cons i ys ih =>
    obtain ⟨head, rest⟩ := List.pairwise_cons.mp order
    have bound (j : Nat) (hj : j ∈ ys) : f j ≤ f i := by
      specialize head j hj
      simp [priority] at head
      omega
    specialize ih rest
    by_cases hi : t < f i
    · simpa [above, ties, hi, Nat.ne_of_gt hi, Nat.not_lt_of_ge (Nat.le_of_lt hi)] using
        congrArg (i :: ·) ih
    have none : above f t ys = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro j hj
      simp
      have := bound j hj
      omega
    rw [none] at ih
    unfold above at none
    by_cases eq : f i = t
    · simpa [above, ties, eq, none] using congrArg (i :: ·) ih
    have no_ties : ties f t ys = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro j hj
      simp
      have := bound j hj
      omega
    rw [no_ties] at ih
    unfold ties at no_ties
    simpa [above, ties, hi, eq, show f i < t by omega, none, no_ties] using congrArg (i :: ·) ih

theorem ranked_prefix {f : Score} {ys : List Nat} {t k : Nat}
    (order : ys.Pairwise (fun a b => priority f a b = true))
    (cut : Cut (ys.map f) k t) :
    ys.take k = above f t ys ++ (ties f t ys).take (k - (above f t ys).length) := by
  unfold Cut at cut
  rw [above_count, combined] at cut
  rw [congrArg (List.take k) (levels t order), List.append_assoc, List.take_append_eq_append_take,
      List.take_of_length_le (by omega), List.take_append_of_le_length (by omega)]

theorem regions (f : Score) (t r : Nat) (ys : List Nat) :
    let keep := above f t ys ++ (ties f t ys).take r
    above f t keep = above f t ys ∧ ties f t keep = (ties f t ys).take r := by
  let hi := fun i => decide (t < f i)
  let eq := fun i => decide (f i = t)
  let a := ys.filter hi
  let b := (ys.filter eq).take r
  have ah (i : Nat) (h : i ∈ a) : hi i := (List.mem_filter.mp h).2
  have be (i : Nat) (h : i ∈ b) : eq i := (List.mem_filter.mp (List.mem_of_mem_take h)).2
  have bh : b.filter hi = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro i h
    have := be i h
    simp [eq, hi] at *
    omega
  have ae : a.filter eq = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro i h
    have := ah i h
    simp [eq, hi] at *
    omega
  change (a ++ b).filter hi = a ∧ (a ++ b).filter eq = b
  rw [List.filter_append, List.filter_append, bh, ae, List.filter_eq_self.mpr ah,
      List.filter_eq_self.mpr be, List.append_nil, List.nil_append]
  exact ⟨rfl, rfl⟩

theorem canonical {f : Score} {n : Nat} {ys : List Nat}
    (order : ys.Pairwise (fun a b => priority f a b = true))
    (perm : ys.Perm (List.range n)) (t : Nat) :
    (above f t ys).mergeSort ascending = above f t (List.range n) ∧
    ties f t ys = ties f t (List.range n) := by
  have asc (zs : List Nat) : (zs.mergeSort ascending).Pairwise (· ≤ ·) := by
    have := List.sorted_mergeSort (le := ascending)
      (by simp [ascending]; intros; omega) (by simp [ascending]; intros; omega) zs
    simpa [ascending] using this
  have increasing : (List.range n).Pairwise (· ≤ ·) :=
    List.pairwise_lt_range.imp (fun h => Nat.le_of_lt h)
  have same {a b : List Nat} (pa : a.Pairwise (· ≤ ·)) (pb : b.Pairwise (· ≤ ·))
      (p : a.Perm b) : a = b :=
    List.Perm.eq_of_sorted (fun _ _ _ _ => Nat.le_antisymm) pa pb p
  exact ⟨same (asc _) (increasing.filter _) ((List.mergeSort_perm _ _).trans (perm.filter _)),
         same (ties_order t order) (increasing.filter _) (perm.filter _)⟩

def Bounded (f : Score) (n limit : Nat) := ∀ i < n, f i < limit

theorem keys {f : Score} {n limit : Nat} (h : Bounded f n limit) :
    ∀ x ∈ (List.range n).map f, x < limit := by
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hx
  exact h i (List.mem_range.mp hi)

-- Exact block IDs in the order consumed by attention. This holds even
-- on a constant row, for any positive budget and all unsigned keys.
theorem stable {f : Score} {n k : Nat} (pos : 0 < k) (valid : Bounded f n (2^32)) :
    selected f n k = reference f n k := by
  by_cases fit : n ≤ k
  · simp [selected, reference, fit]
  let ids := List.range n
  let ys := ids.mergeSort (priority f)
  let v := radix (ids.map f) k
  have perm : ys.Perm ids := List.mergeSort_perm _ _
  have order := sorted f ids
  have ok := radix_cut pos (by rw [List.length_map, List.length_range]; omega) (keys valid)
  have cut : Cut (ys.map f) k v.1 := by
    unfold Cut
    rw [hits_perm _ (perm.map f), hits_perm _ (perm.map f)]
    exact ok.1
  have kth := select_kth order cut (by rw [perm.length_eq, List.length_range]; omega)
  obtain ⟨high, equal⟩ := canonical order perm v.1
  have size := congrArg List.length high
  rw [List.length_mergeSort] at size
  have rank : v.2 = k - (above f v.1 ys).length := by
    rw [size, ← above_count]
    exact ok.2
  have prefix_ids := ranked_prefix order cut
  rw [← rank] at prefix_ids
  have groups := regions f v.1 v.2 ys
  simp only [selected, reference, if_neg fit]
  change above f v.1 ids ++ (ties f v.1 ids).take v.2 =
    (above f (f (ys[k-1]!)) (ys.take k)).mergeSort ascending ++ ties f (f (ys[k-1]!)) (ys.take k)
  rw [kth, prefix_ids, groups.1, groups.2, high, equal]

-- The previous kernel obtains a fresh atomic slot for each hit in
-- each of two passes. The two legal arrival orders need not agree.
def legacy (f : Score) (n k : Nat) (first second : List Nat) :=
  let ids := List.range n
  if n ≤ k then ids else
    let t := binary (ids.map f) k
    (above f t first ++ ties f t second).take k

theorem tie_scores (f : Score) (t r : Nat) (ys : List Nat) :
    ((ties f t ys).take r).map f = List.replicate ((ties f t ys).take r).length t := by
  apply List.map_eq_replicate_iff.mpr
  intro i hi
  exact of_decide_eq_true (List.mem_filter.mp (List.mem_of_mem_take hi)).2

-- Equal score multisets for all old arrival orders. No claim of
-- identical key vectors or identical floating-point accumulation.
theorem same_scores {f : Score} {n k : Nat} {first second : List Nat}
    (pos : 0 < k) (finite : Bounded f n 0x7f800000)
    (a : first.Perm (List.range n)) (b : second.Perm (List.range n)) :
    ((legacy f n k first second).map f).Perm ((selected f n k).map f) := by
  by_cases fit : n ≤ k
  · simp [legacy, selected, fit]
  let ids := List.range n
  let t := binary (ids.map f) k
  have room : k ≤ (ids.map f).length := by rw [List.length_map, List.length_range]; omega
  have cut := binary_cut pos room (keys finite)
  have bound : Bounded f n (2^32) := fun i hi => Nat.lt_trans (finite i hi) (by decide)
  have rank := (radix_cut pos room (keys bound)).2
  have exact_t := same_threshold pos room (keys finite)
  rw [exact_t, above_count] at rank
  have bigger : (above f t first).Perm (above f t ids) := a.filter _
  have eq : (ties f t second).Perm (ties f t ids) := b.filter _
  have few : (above f t first).length ≤ k := by
    rw [bigger.length_eq, ← above_count]
    exact Nat.le_of_lt cut.1
  unfold ids at exact_t rank
  simp only [legacy, selected, if_neg fit, exact_t, rank]
  rw [List.take_append_eq_append_take, List.take_of_length_le few, bigger.length_eq,
      List.map_append, List.map_append, tie_scores, tie_scores,
      List.length_take, List.length_take, eq.length_eq]
  exact (bigger.map f).append_right _

-- With one extra complete block and all scores zero, the reversed
-- arrival is legal. It keeps block k while radix keeps blocks 0..k-1.
-- This includes the deployed k=512, context 2052 boundary.
theorem changed_keys (k : Nat) (pos : 0 < k) :
    let ids := List.range (k+1)
    let f : Score := fun _ => 0
    ids.reverse.Perm ids ∧
    k ∈ legacy f (k+1) k ids ids.reverse ∧ k ∉ selected f (k+1) k := by
  let ids := List.range (k+1)
  let f : Score := fun _ => 0
  have above0 (ys : List Nat) : above f 0 ys = [] := by simp [above, f]
  have ties0 (ys : List Nat) : ties f 0 ys = ys := by simp [ties, f]
  have fits : k ≤ (ids.map f).length := by simp [ids]
  have finite : Bounded f (k+1) 0x7f800000 := by simp [Bounded, f]
  have limit : Bounded f (k+1) (2^32) := by simp [Bounded, f]
  have base : Cut (ids.map f) k 0 := by
    unfold Cut
    rw [above_count, above0, all_keys]
    exact ⟨pos, fits⟩
  have old := unique (binary_cut pos fits (keys finite)) base
  have new := radix_cut pos fits (keys limit)
  have threshold := unique new.1 base
  have rank := new.2
  rw [threshold, above_count, above0] at rank
  unfold ids at old threshold rank
  refine ⟨List.reverse_perm _, ?_, ?_⟩
  · change k ∈ legacy f (k+1) k ids ids.reverse
    simp only [legacy, if_neg (show ¬k+1 ≤ k by omega), old, above0, ties0, List.nil_append]
    change k ∈ ids.reverse.take k
    unfold ids
    rw [List.range_succ, List.reverse_append, List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append]
    cases k with
    | zero => omega
    | succ k => simp
  · change k ∉ selected f (k+1) k
    simp only [selected, if_neg (show ¬k+1 ≤ k by omega), threshold, rank, above0, ties0,
      List.nil_append, List.length_nil, Nat.sub_zero, List.take_range, List.mem_range]
    omega

-- Every retained block is complete and occupies just one slot.
theorem distinct (f : Score) (n k : Nat) :
    (selected f n k).Nodup ∧ ∀ i ∈ selected f n k, i < n := by
  by_cases fit : n ≤ k
  · rw [show selected f n k = List.range n by simp [selected, fit]]
    exact ⟨List.nodup_range, fun _ hi => List.mem_range.mp hi⟩
  let ids := List.range n
  let v := radix (ids.map f) k
  have a : (above f v.1 ids).Sublist ids := List.filter_sublist
  have b : ((ties f v.1 ids).take v.2).Sublist ids := (List.take_sublist _ _).trans List.filter_sublist
  simp only [selected, if_neg fit]
  constructor
  · refine List.pairwise_append.mpr
      ⟨List.nodup_range.sublist a, List.nodup_range.sublist b, ?_⟩
    intro i hi j hj eq
    have high : v.1 < f i := of_decide_eq_true (List.mem_filter.mp hi).2
    have tie : f j = v.1 := of_decide_eq_true (List.mem_filter.mp (List.mem_of_mem_take hj)).2
    subst j
    omega
  · intro i hi
    exact List.mem_range.mp ((List.mem_append.mp hi).elim (fun h => a.subset h) (fun h => b.subset h))

theorem count {f : Score} {n k : Nat} (pos : 0 < k) (valid : Bounded f n (2^32)) :
    (selected f n k).length = min n k := by
  by_cases fit : n ≤ k
  · simp [selected, fit, Nat.min_eq_left fit]
  have room : k ≤ ((List.range n).map f).length := by simp; omega
  obtain ⟨⟨lt, le⟩, rank⟩ := radix_cut pos room (keys valid)
  rw [above_count] at lt rank
  rw [combined] at le
  simp only [selected, if_neg fit, List.length_append, List.length_take]
  omega

-- The ballot/popcount prefix of an eligible block i counts earlier
-- IDs in its own class. In the tie case the kernel starts at k-rank.
-- Show that the computed slot is exactly that block's position in
-- the ordered lists, so expanding the lists models the four stores.
def dest (f : Score) (t k rank i : Nat) (prior : List Nat) :=
  if t < f i then (above f t prior).length else k-rank + (ties f t prior).length

theorem block_slot (f : Score) (t k rank i : Nat) (prior later : List Nat)
    (counts : (above f t (prior ++ i :: later)).length + rank = k)
    (eligible : t ≤ f i) (keep : dest f t k rank i prior < k) :
    let ids := prior ++ i :: later
    ∃ left right : List Nat, left.length = dest f t k rank i prior ∧
      above f t ids ++ (ties f t ids).take rank = left ++ i :: right := by
  by_cases high : t < f i
  · refine ⟨above f t prior, above f t later ++ (ties f t (prior ++ i :: later)).take rank,
      by simp [dest, high], ?_⟩
    simp [above, high]
  · let a := above f t (prior ++ i :: later)
    let b := ties f t prior
    have start : k-rank = a.length := by unfold a; omega
    rw [dest, if_neg high, start] at keep
    have inside : b.length < rank := (stable_tie _ _ _ _ counts).mp keep
    have equal : f i = t := by omega
    have e : ties f t (prior ++ i :: later) = b ++ i :: ties f t later := by
      simp [b, ties, equal]
    refine ⟨a ++ b, (ties f t later).take (rank-b.length-1), ?_, ?_⟩
    · rw [List.length_append, dest, if_neg high, start]
    · dsimp only
      rw [e, List.take_append_eq_append_take, List.take_of_length_le (Nat.le_of_lt inside),
          show rank-b.length = rank-b.length-1+1 by omega, List.take_succ_cons,
          Nat.add_sub_cancel, List.append_assoc]

-- Expand block i to keys 4i through 4i+3, in order. Then append all
-- remaining tokens of the incomplete block, even at full budget.
def expand (ids : List Nat) := ids.flatMap (fun b => List.range' (4*b) 4)
def tailKeys (len : Nat) := List.range' (4*(len/4)) (len%4)
def positions (f : Score) (len k : Nat) :=
  expand (selected f (len/4) k) ++ tailKeys len

theorem expanded_size (ids : List Nat) : (expand ids).length = 4*ids.length := by
  induction ids with
  | nil => rfl
  | cons b ids ih =>
    simp only [expand, List.flatMap_cons, List.length_append, List.length_range',
               List.length_cons] at *
    omega

theorem write_slot (earlier later : List Nat) (b j : Nat) (hj : j < 4) :
    (expand (earlier ++ b :: later))[4*earlier.length + j]! = 4*b + j := by
  let a := expand earlier
  let rest := List.range' (4*b) 4 ++ expand later
  have size : a.length = 4*earlier.length := expanded_size _
  have inside : a.length+j < (a ++ rest).length := by
    simp only [rest, List.length_append, List.length_range']
    omega
  unfold expand
  rw [List.flatMap_append, List.flatMap_cons, ← size]
  change (a ++ rest)[a.length+j]! = _
  rw [getElem!_pos (a ++ rest) _ inside, List.getElem_append_right (by omega)]
  unfold rest
  rw [List.getElem_append_left (by rw [List.length_range']; omega), List.getElem_range']
  omega

theorem member (ids : List Nat) (i : Nat) :
    i ∈ expand ids ↔ i / 4 ∈ ids := by
  simp only [expand, List.mem_flatMap, List.mem_range'_1]
  constructor
  · rintro ⟨b, hb, lo, hi⟩
    rwa [show i / 4 = b by omega]
  · intro h
    exact ⟨i/4, h, by omega⟩

theorem expanded_distinct {ids : List Nat} (h : ids.Nodup) : (expand ids).Nodup := by
  induction ids with
  | nil => exact List.nodup_nil
  | cons b ids ih =>
    obtain ⟨notin, rest⟩ := List.nodup_cons.mp h
    rw [expand, List.flatMap_cons]
    refine List.pairwise_append.mpr ⟨List.nodup_range' _, ih rest, ?_⟩
    intro i hi j hj eq
    rw [List.mem_range'_1] at hi
    have := (member ids j).mp hj
    exact notin (by rwa [show b = j / 4 by omega])

theorem causal (f : Score) (len k : Nat) :
    (positions f len k).Nodup ∧ ∀ i, i ∈ positions f len k ↔
      i < len ∧ (i/4 ∈ selected f (len/4) k ∨ i/4 = len/4) := by
  obtain ⟨once, valid⟩ := distinct f (len/4) k
  constructor
  · refine List.pairwise_append.mpr ⟨expanded_distinct once, List.nodup_range' _, ?_⟩
    intro i hi j hj eq
    have := valid _ ((member _ i).mp hi)
    rw [tailKeys, List.mem_range'_1] at hj
    omega
  · intro i
    rw [positions, List.mem_append, member, tailKeys, List.mem_range'_1]
    by_cases h : i / 4 ∈ selected f (len/4) k
    · have := valid _ h
      simp only [h, true_or, and_true, true_iff]
      omega
    · simp only [h, false_or]
      omega

theorem capacity {f : Score} {len : Nat} (valid : Bounded f (len/4) (2^32)) :
    (positions f len 512).length = 4 * min (len/4) 512 + len%4 ∧
    (positions f len 512).length ≤ 2051 := by
  rw [positions, List.length_append, expanded_size, count (by decide) valid,
      tailKeys, List.length_range']
  omega

theorem append_range (n m : Nat) :
    List.range n ++ List.range' n m = List.range (n+m) := by
  simpa [List.range_eq_range'] using List.range'_append_1 (s := 0) (m := n) (n := m)

theorem sequential (n : Nat) : expand (List.range n) = List.range (4*n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, expand, List.flatMap_append]
    change expand (List.range n) ++ (List.range' (4*n) 4 ++ []) = _
    rw [List.append_nil, ih, append_range, Nat.mul_succ]

-- Both selectors skip scoring altogether through length 2051 at k=512.
theorem dense (f : Score) {len k : Nat} (fit : len/4 ≤ k) :
    positions f len k = List.range len := by
  have all : selected f (len/4) k = List.range (len/4) := by simp [selected, fit]
  rw [positions, all, sequential, tailKeys, append_range, Nat.div_add_mod]

-- The scratch array can contain unrelated values outside this row's
-- complete blocks. No equality even on those blocks is needed if dense.
theorem local_scores {f g : Score} {len k : Nat}
    (same : k < len/4 → ∀ i < len/4, f i = g i) :
    positions f len k = positions g len k := by
  by_cases fit : len/4 ≤ k
  · rw [dense f fit, dense g fit]
  specialize same (by omega)
  have eq : (List.range (len/4)).map f = (List.range (len/4)).map g :=
    List.map_congr_left (fun i hi => same i (List.mem_range.mp hi))
  have a (t : Nat) : above f t (List.range (len/4)) = above g t (List.range (len/4)) := by
    apply List.filter_congr
    intro i hi
    rw [same i (List.mem_range.mp hi)]
  have b (t : Nat) : ties f t (List.range (len/4)) = ties g t (List.range (len/4)) := by
    apply List.filter_congr
    intro i hi
    rw [same i (List.mem_range.mp hi)]
  simp only [positions, selected, if_neg fit, eq, a, b]

-- qsa_indexer_score_kernel<4> loads through the tile's last complete
-- block and tests each query's own limit before writing. Even a partial
-- final tile covers every score needed by the scalar one-row kernel.
theorem tile_limit (base rows t b k : Nat) (ht : t < rows) :
    let t0 := t/4*4
    let limit := (base+t0+min 4 (rows-t0)) / 4
    let blocks := (base+t0+t%4+1) / 4
    (k < limit ∧ b < limit ∧ k < blocks ∧ b < blocks) ↔
      k < (base+t+1)/4 ∧ b < (base+t+1)/4 := by
  dsimp only
  omega

theorem scratch (base rows t stride b : Nat) (ht : t < rows)
    (space : (base+rows)/4 ≤ stride) (hb : b < (base+t+1)/4) :
    b < stride ∧ t*stride + b < rows*stride := by
  have next := Nat.mul_le_mul_right stride (show t+1 ≤ rows from ht)
  rw [Nat.succ_mul] at next
  omega

def row (scores : Score) (base t stride k : Nat) :=
  positions (fun b => scores (t*stride+b)) (base+t+1) k

-- The verifier uses offset zero and the maximum stride. A host prefill
-- can use a smaller scratch tile. Compare either row to decoding a single
-- token, assuming only that the required indexer scores are identical.
theorem same_row (batch decode : Score) (base offset t stride other k : Nat)
    (ht : offset ≤ t)
    (same : k < (base+t+1)/4 → ∀ b < (base+t+1)/4,
      batch ((t-offset)*stride+b) = decode b) :
    row batch (base+offset) (t-offset) stride k = row decode (base+t) 0 other k := by
  unfold row
  rw [show base+offset+(t-offset) = base+t by omega, Nat.add_zero]
  apply local_scores
  simpa using same

/-! Repair of qsa_indexer_topk_select_kernel and qsa_indexer_radix_kernel.
Both selectors encode raw binary32 scores before thresholding or emitting
blocks. Both use the ordered writer modeled by block_slot and write_slot.
The old binary search and atomic emission above are historical controls. -/

-- Positive infinity is the largest key, both signed zeros have key one.
-- NaNs and negative inputs other than minus zero share the bottom key.
def scoreKey (bits : Nat) :=
  if bits ≤ 0x7f800000 then bits+1 else if bits = 0x80000000 then 1 else 0

theorem key_classes (bits : Nat) :
    scoreKey bits ≤ 0x7f800001 ∧
    (scoreKey bits = 0 ↔ 0x7f800000 < bits ∧ bits ≠ 0x80000000) ∧
    (scoreKey bits = 1 ↔ bits = 0 ∨ bits = 0x80000000) ∧
    (scoreKey bits = 0x7f800001 ↔ bits = 0x7f800000) := by
  unfold scoreKey
  split <;> (try split) <;> omega

-- On the nonnegative domain the order is the binary32 magnitude order,
-- including the two representations of zero.
theorem key_order {x y : Nat}
    (hx : x ≤ 0x7f800000 ∨ x = 0x80000000) (hy : y ≤ 0x7f800000 ∨ y = 0x80000000) :
    scoreKey x ≤ scoreKey y ↔ x % 0x80000000 ≤ y % 0x80000000 := by
  unfold scoreKey
  split <;> split <;> (try split) <;> (try split) <;> omega

def encoded (raw : Score) (i : Nat) := scoreKey (raw i)

theorem encoded_bound (raw : Score) (n : Nat) : Bounded (encoded raw) n (2^32) := by
  intro i _
  exact Nat.lt_of_le_of_lt (key_classes _).1 (by decide)

def search31 (xs : List Nat) (k : Nat) := bisect xs k 31 0 0x7f800001

-- qsa_emit_ordered divides the ID range into consecutive warp spans.
-- A count for a span assumes exact per-lane comparisons and reduction.
def warpFlags (p : Nat → Bool) (n span w : Nat) :=
  ((((List.range n).drop (w*span)).take span).filter p).length

theorem warp_prefix (p : Nat → Bool) (n span w : Nat) :
    sum (warpFlags p n span) 0 w = (((List.range n).take (w*span)).filter p).length := by
  induction w with
  | zero => simp [sum]
  | succ w ih =>
    rw [sum, ih, Nat.zero_add, Nat.succ_mul, List.take_add, List.filter_append, List.length_append]
    rfl

def flagTotal (p : Nat → Bool) (n threads : Nat) :=
  let span := ((n+threads-1)/threads)*32
  sum (warpFlags p n span) 0 (threads/32)

theorem all_warps (p : Nat → Bool) (n threads : Nat) (cta : threads = 256 ∨ threads = 1024) :
    flagTotal p n threads = ((List.range n).filter p).length := by
  unfold flagTotal
  rw [warp_prefix, List.take_of_length_le]
  rw [List.length_range]
  rcases cta with rfl | rfl <;> omega

def tieStart (f : Score) (n t : Nat) := flagTotal (fun i => decide (t < f i)) n 256

theorem strict_count (f : Score) (n t : Nat) :
    tieStart f n t = (above f t (List.range n)).length :=
  all_warps _ _ _ (Or.inl rfl)

-- The new binary path gets its tie offset from the count of strict
-- matches. The radix path gets it from k minus the final residual rank.
def repairedBinary (raw : Score) (n k : Nat) :=
  let ids := List.range n
  if n ≤ k then ids else
    let f := encoded raw
    let t := search31 (ids.map f) k
    let high := above f t ids
    high ++ (ties f t ids).take (k - tieStart f n t)

def repairedRadix (raw : Score) (n k : Nat) := selected (encoded raw) n k

theorem repaired_cut (raw : Score) {n k : Nat} (pos : 0 < k) (fit : k ≤ n) :
    let xs := (List.range n).map (encoded raw)
    Cut xs k (search31 xs k) := by
  have lim : Bounded (encoded raw) n (0x7f800001 + 1) :=
    fun _ _ => Nat.lt_succ_of_le (key_classes _).1
  apply bisect_cut 31 (by decide) _ _ (by decide)
  · rwa [all_keys, List.length_map, List.length_range]
  · rwa [no_keys (keys lim)]

theorem same_offset (raw : Score) {n k : Nat} (pos : 0 < k) (fit : k ≤ n) :
    let xs := (List.range n).map (encoded raw)
    let t := search31 xs k
    let v := radix xs k
    let countGT := tieStart (encoded raw) n t
    t = v.1 ∧ countGT = k - v.2 ∧ k - countGT = v.2 := by
  have room : k ≤ ((List.range n).map (encoded raw)).length := by simpa using fit
  have binary_ok := repaired_cut raw pos fit
  obtain ⟨cut, rank⟩ := radix_cut pos room (keys (encoded_bound raw n))
  have lt := cut.1
  rw [above_count] at rank lt
  dsimp only
  rw [strict_count, unique binary_ok cut]
  omega

-- All input bit patterns are allowed. The selected IDs agree in order,
-- including ties at the boundary and rows of entirely invalid scores.
theorem repaired_equal (raw : Score) (n : Nat) {k : Nat} (pos : 0 < k) :
    repairedBinary raw n k = repairedRadix raw n k := by
  by_cases fit : n ≤ k
  · simp [repairedBinary, repairedRadix, selected, fit]
  obtain ⟨threshold, _, slots⟩ := same_offset raw pos (show k ≤ n by omega)
  simp only [repairedBinary, repairedRadix, selected, if_neg fit]
  rw [slots, threshold]

theorem repaired_oracle (raw : Score) (n : Nat) {k : Nat} (pos : 0 < k) :
    repairedBinary raw n k = reference (encoded raw) n k :=
  (repaired_equal raw n pos).trans (stable pos (encoded_bound raw n))

-- On the old radix domain (finite nonnegative scores and positive
-- zero), adding one preserves every strict and tied block ID.
theorem shifted_groups {raw : Score} {n : Nat} (finite : Bounded raw n 0x7f800000) (t : Nat) :
    above (encoded raw) (t+1) (List.range n) = above raw t (List.range n) ∧
    ties (encoded raw) (t+1) (List.range n) = ties raw t (List.range n) := by
  have shift (i : Nat) (hi : i ∈ List.range n) : encoded raw i = raw i + 1 :=
    if_pos (Nat.le_of_lt (finite i (List.mem_range.mp hi)))
  constructor <;> apply List.filter_congr <;> intro i hi <;> simp [shift i hi]

theorem finite_radix {raw : Score} {n k : Nat}
    (pos : 0 < k) (finite : Bounded raw n 0x7f800000) :
    repairedRadix raw n k = selected raw n k := by
  by_cases fit : n ≤ k
  · simp [repairedRadix, selected, fit]
  have room (f : Score) : k ≤ ((List.range n).map f).length := by simp; omega
  have bound : Bounded raw n (2^32) := fun i h => Nat.lt_trans (finite i h) (by decide)
  obtain ⟨prev, rank⟩ := radix_cut pos (room raw) (keys bound)
  obtain ⟨next, residual⟩ := radix_cut pos (room _) (keys (encoded_bound raw n))
  let t := (radix ((List.range n).map raw) k).1
  obtain ⟨high, equal⟩ := shifted_groups finite t
  have moved : Cut ((List.range n).map (encoded raw)) k (t+1) := by
    unfold Cut at prev ⊢
    rw [above_count, combined] at prev ⊢
    rw [high, equal]
    exact prev
  have threshold := unique next moved
  rw [above_count] at rank
  rw [threshold, above_count, high] at residual
  simp only [repairedRadix, selected, if_neg fit]
  rw [threshold, high, equal, residual, rank]

theorem finite_binary {raw : Score} {n k : Nat}
    (pos : 0 < k) (finite : Bounded raw n 0x7f800000) :
    repairedBinary raw n k = selected raw n k :=
  (repaired_equal raw n pos).trans (finite_radix pos finite)

-- All token positions agree, including the incomplete final block.
theorem repaired_positions (raw : Score) (len : Nat) {k : Nat} (pos : 0 < k) :
    expand (repairedBinary raw (len/4) k) ++ tailKeys len = positions (encoded raw) len k := by
  rw [repaired_equal raw _ pos]
  rfl

end Sparse
