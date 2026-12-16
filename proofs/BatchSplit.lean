import Std

/-!
Qwen3.8 target verification in run_target_layers_batch_spec compared with
run_target_layers_batch using device positions. For T <= 8 the BF16, KV8
and WHT4 launchers in qwen/src/kernels.cu use the same 16-token grouping.
The T=1 graph uses max_ctx_ as kv_len_hint. The hint selects a split count,
while each row's actual position determines the loop bounds.

We compare ordered logical key visits, separately for each query head.
Assume valid non-overflowing offsets, equivalent query and gate values,
the same logical KV data through the page maps, and completed scratch
writes before reduction. GPU arithmetic is an arbitrary fixed operation
for each stage and cache format. These proofs assume neither exact real
arithmetic nor associativity. They do not compare different KV formats,
generated machine code, the T > 8 prefill path, or other model layers.
-/
namespace BatchSplit

def splits (hint : Nat) :=
  if hint ≥ 1024 then 32 else if hint ≥ 256 then 16 else if hint ≥ 64 then 8 else 1

def hint (ctx maxPos width : Nat) :=
  if ctx ≥ 64 ∧ maxPos + width ≤ 128 then 128 else ctx

-- batch_full_splits in model.hpp uses subtraction in the guard. The
-- graph launchers use the full context hint when this guard is true.
def batchHint (ctx maxPos width : Nat) :=
  if ctx < 64 ∨ maxPos > 8 * 16 - width then ctx else 128

def blocks (pos : Nat) := (pos + 1 + 15) / 16
def chunkBlocks (pos n : Nat) := (blocks pos + n - 1) / n

-- The inner j loop visits only the causal part of the last page.
def page (pos b : Nat) := List.range' (16 * b) (min 16 (pos + 1 - 16 * b))

-- gqa6_decode_split_kernel and its KV8/WHT4 variants use [b_start,b_end).
def chunk (pos n sp : Nat) :=
  let w := chunkBlocks pos n
  let lo := sp * w
  let hi := min (blocks pos) (lo + w)
  (List.range' lo (hi - lo)).flatMap (page pos)

def chunks (pos n : Nat) := (List.range n).map (chunk pos n)
def active (cs : List (List Nat)) := cs.filter fun xs => !xs.isEmpty

theorem page_key (pos b k : Nat) :
    k ∈ page pos b ↔ k ≤ pos ∧ k / 16 = b := by
  simp only [page, List.mem_range', Nat.one_mul]
  constructor
  · rintro ⟨i, hi, eq⟩
    omega
  · intro h
    exact ⟨k - 16*b, by omega, by omega⟩

theorem size (pos n : Nat) (hn : 0 < n) :
    0 < chunkBlocks pos n ∧ blocks pos ≤ n * chunkBlocks pos n := by
  have hb : 0 < blocks pos := by unfold blocks; omega
  unfold chunkBlocks
  have := Nat.div_add_mod (blocks pos + n - 1) n
  have := Nat.mod_lt (blocks pos + n - 1) hn
  exact ⟨Nat.div_pos (by omega) hn, by omega⟩

theorem owner (pos n sp k : Nat) (hn : 0 < n) :
    k ∈ chunk pos n sp ↔ k ≤ pos ∧ k / 16 / chunkBlocks pos n = sp := by
  have hw := (size pos n hn).1
  have eq : k / 16 / chunkBlocks pos n = sp ↔
      sp * chunkBlocks pos n ≤ k / 16 ∧ k / 16 < sp * chunkBlocks pos n + chunkBlocks pos n := by
    rw [← Nat.succ_mul, ← Nat.div_lt_iff_lt_mul hw, ← Nat.le_div_iff_mul_le hw]
    omega
  simp only [chunk, List.mem_flatMap, List.mem_range', Nat.one_mul, page_key, eq]
  unfold blocks
  constructor
  · rintro ⟨b, ⟨i, hi, e⟩, hk, hb⟩
    omega
  · intro h
    exact ⟨k / 16, ⟨k / 16 - sp * chunkBlocks pos n, by omega, by omega⟩, h.1, rfl⟩

theorem partition (pos n k : Nat) (hn : 0 < n) :
    (∃ sp : Fin n, k ∈ chunk pos n sp ∧
      ∀ j : Fin n, k ∈ chunk pos n j → sp = j) ↔ k ≤ pos := by
  constructor
  · rintro ⟨sp, h, _⟩
    exact ((owner pos n sp k hn).mp h).1
  · intro h
    obtain ⟨hw, cover⟩ := size pos n hn
    have fit : k / 16 / chunkBlocks pos n < n := by
      rw [Nat.div_lt_iff_lt_mul hw]
      exact Nat.lt_of_lt_of_le (by unfold blocks; omega) cover
    refine ⟨⟨_, fit⟩, (owner pos n _ k hn).mpr ⟨h, rfl⟩, ?_⟩
    intro j hj
    exact Fin.ext ((owner pos n _ k hn).mp hj).2

-- With enough splits every active CTA visits exactly one page. No
-- permutation of pages or within-page arithmetic is needed.
theorem single_pages (pos n : Nat) (enough : blocks pos ≤ n) :
    chunks pos n =
      (List.range (blocks pos)).map (page pos) ++ List.replicate (n - blocks pos) [] := by
  have hb : 0 < blocks pos := by unfold blocks; omega
  have one : chunkBlocks pos n = 1 := by
    unfold chunkBlocks
    have hlo : 0 < (blocks pos + n - 1) / n := Nat.div_pos (by omega) (by omega)
    have hhi : (blocks pos + n - 1) / n < 2 := by
      rw [Nat.div_lt_iff_lt_mul (by omega)]
      omega
    omega
  have split : List.range n = List.range (blocks pos) ++ List.range' (blocks pos) (n - blocks pos) := by
    rw [List.range'_eq_map_range, ← List.range_add, Nat.add_sub_of_le enough]
  rw [chunks, split, List.map_append]
  congr 1
  · apply List.map_congr_left
    intro i hi
    rw [List.mem_range] at hi
    simp [chunk, one, Nat.min_eq_right hi, show i + 1 - i = 1 by omega]
  · apply List.eq_replicate_iff.mpr
    refine ⟨by simp, ?_⟩
    intro xs h
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp h
    obtain ⟨j, _, eq⟩ := List.mem_range'.mp hi
    have le : blocks pos ≤ i := by omega
    simp [chunk, one, Nat.min_eq_left (by omega : blocks pos ≤ i+1), Nat.sub_eq_zero_of_le le]

theorem ordered (ctx maxPos width start t : Nat) (slot : start ≤ maxPos) (row : t < width) :
    let pos := start + t
    let n := splits (hint ctx maxPos width)
    (n = 1 ↔ splits ctx = 1) ∧ active (chunks pos n) = active (chunks pos (splits ctx)) := by
  dsimp only
  unfold hint
  split
  · rename_i h
    have hn : 8 ≤ splits ctx := by
      unfold splits
      rw [if_pos h.1]
      split
      · omega
      · split <;> omega
    have small : blocks (start + t) ≤ 8 := by unfold blocks; omega
    rw [show splits 128 = 8 by decide, single_pages _ _ small,
        single_pages _ _ (Nat.le_trans small hn)]
    simp [active, List.filter_replicate, show splits ctx ≠ 1 by omega]
  · exact ⟨Iff.rfl, rfl⟩

-- gqa_attention_reduce_gated_kernel and the WHT4 reducer scan in
-- increasing sp order twice. M is m_tot. A holds l_tot and o_tot or
-- o8. Treat reciprocal/multiply and division as distinct finalizers.
structure Ops (S M A O : Type) where
  empty : S
  visit : S → Nat → S
  positive : S → Bool             -- ls > 0
  low : M                         -- -1e30f
  peak : M → S → M
  valid : M → Bool                -- m_tot > -1e29f
  zero : A
  mix : M → A → S → A
  finish : A → O
  direct : S → O                  -- splits == 1 bypasses both passes

variable {S M A O X : Type} (ops : Ops S M A O)

def pass (update : X → S → X) (init : X) (cs : List (List Nat)) :=
  cs.foldl (fun x keys =>
    let summary := keys.foldl ops.visit ops.empty
    if ops.positive summary then update x summary else x) init

-- Empty splits leave l_w at its initial +0. Both loops skip the update
-- entirely, so this holds even for a non-associative rounded operation.
theorem skip_empty (update : X → S → X) (init : X) (cs : List (List Nat))
    (skip : ops.positive ops.empty = false) :
    pass ops update init cs = pass ops update init (active cs) := by
  induction cs generalizing init with
  | nil => rfl
  | cons keys cs ih =>
    cases keys with
    | nil => simpa [pass, active, skip] using ih init
    | cons k ks =>
      unfold pass active at *
      simp only [List.filter_cons, List.isEmpty_cons, Bool.not_false, if_true, List.foldl_cons]
      exact ih _

def reduce (cs : List (List Nat)) :=
  let m := pass ops ops.peak ops.low cs
  ops.finish (if ops.valid m then pass ops (ops.mix m) ops.zero cs else ops.zero)

theorem reduce_active (cs : List (List Nat)) (skip : ops.positive ops.empty = false) :
    reduce ops cs = reduce ops (active cs) := by
  unfold reduce
  rw [skip_empty ops ops.peak ops.low cs skip]
  dsimp only
  rw [skip_empty ops _ ops.zero cs skip]

-- Only the decode launcher is in scope. The empty option denotes a row
-- outside this path. The serial row is queried at its advanced position.
def launch (start width t kvHint : Nat) : Option O :=
  if t < width ∧ width ≤ 8 then
    let pos := start + t
    let n := splits kvHint
    some (if n = 1 then ops.direct ((chunk pos 1 0).foldl ops.visit ops.empty)
          else reduce ops (chunks pos n))
  else none

theorem serial_row (ctx maxPos width start t : Nat)
    (slot : start ≤ maxPos) (row : t < width) (decode : width ≤ 8)
    (skip : ops.positive ops.empty = false) :
    launch ops start width t (batchHint ctx maxPos width) = launch ops (start+t) 1 0 ctx := by
  have selector : batchHint ctx maxPos width = hint ctx maxPos width := by
    unfold batchHint hint
    split <;> split <;> omega
  rw [selector]
  obtain ⟨path, tree⟩ := ordered ctx maxPos width start t slot row
  simp only [launch, if_pos (And.intro row decode), if_pos (show 0 < 1 ∧ 1 ≤ 8 by decide),
      Nat.add_zero]
  by_cases one : splits ctx = 1
  · rw [if_pos (path.mpr one), if_pos one]
  · rw [if_neg (mt path.mp one), if_neg one, reduce_active ops _ skip,
        reduce_active ops (chunks (start+t) (splits ctx)) skip, tree]

-- split_scratch stores m, l and 256 weighted components for each head.
-- The producer uses the same packed offset as both reducers.
theorem scratch (kvHint : Nat) (t : Fin 8) (kv : Fin 4) (warp : Fin 6)
    (sp : Fin (splits kvHint)) (lane : Fin 32) (i : Fin 8) :
    let head := t.val * 24 + (kv.val * 6 + warp.val)
    let base := (head * splits kvHint + sp.val) * 258
    base + 2 + lane.val * 8 + i.val < 8 * 24 * 32 * 258 := by
  have bound : splits kvHint ≤ 32 := by
    unfold splits
    split
    · omega
    · split
      · omega
      · split <;> omega
  dsimp only
  have := Nat.mul_le_mul_left (t.val * 24 + (kv.val * 6 + warp.val)) bound
  omega

def oldHint (ctx maxPos : Nat) := if maxPos < 1024 then 128 else ctx

-- At the last row of a six-row verify starting at 123 the old bucket
-- grouped pages 0 and 1. The serial graph reduced them separately.
theorem old_tree_differs :
    let pos := 123 + 5
    let old := splits (oldHint 4096 123)
    let serial := splits 4096
    (active (chunks pos old)).head? = some (List.range 32) ∧
    (active (chunks pos serial)).head? = some (List.range 16) ∧
    splits (batchHint 4096 123 6) = serial := by decide

-- Matching chunk geometry alone cannot justify switching from the
-- direct output to the reducer for the smallest contexts.
theorem direct_guard :
    splits (oldHint 63 1) = 8 ∧ splits (batchHint 63 1 6) = 1 ∧ splits 63 = 1 := by decide

end BatchSplit
