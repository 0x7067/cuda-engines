import Admission
import Marlin
import Memory

/-!
Qwen4Model::{capture,restore}_state_snapshot in qwen4/src/model.cu.
Model one of K, V or either scale array at a time, in bytes. Each copy
takes a horizontal run of pages across all target attention layers.
The device row pitch uses the physical pool size. The compact host row
holds exactly pos tokens. The two transfers may have different tables,
pool sizes, and run boundaries.

Assume stable tables and allocations, exact size arithmetic, disjoint host
and device buffers of the stated sizes, and successful ordered copies.
The model does not execute CUDA or cover recurrent and indexer state.
-/
namespace PagedSnapshot

open Admission (pages)

structure Layout where
  slots : Nat
  table : Nat → Nat

def host (pos : Nat) : Layout := ⟨pos, id⟩
def pool (blocks : Nat) (table : Nat → Nat) : Layout := ⟨blocks * 16, table⟩

def Fits (v : Layout) (pos : Nat) :=
  ∀ t < pos, Memory.slot 16 v.table t < v.slots

def Unique (v : Layout) (pos : Nat) :=
  ∀ i < pages pos, ∀ j < pages pos, v.table i = v.table j → i = j

variable {v w : Layout} {pos layers bytes l t b p : Nat}

theorem page_lt (ht : t < pos) : t / 16 < pages pos := by
  unfold pages
  omega

theorem pool_fits {blocks : Nat} {table : Nat → Nat}
    (valid : ∀ i < pages pos, table i < blocks) : Fits (pool blocks table) pos := by
  intro t ht
  exact (Marlin.linear (valid _ (page_lt ht)) (Nat.mod_lt t (by decide : 0 < 16))).1

theorem host_fits (pos : Nat) : Fits (host pos) pos := by
  intro t ht
  simpa [host, Memory.flat] using ht

theorem host_unique (pos : Nat) : Unique (host pos) pos := by
  intro i _ j _
  exact id

-- From PagedKvPool::init: 2 KV heads of 256 values each. The respective
-- token widths for BF16, INT8/K8, WHT4/V4, V5 and a scale plane.
theorem token_widths (slots : Nat) :
    slots * 2 * 256 * 2 = slots * 1024 ∧
    slots * 2 * 256 * 1 = slots * 512 ∧
    slots * 2 * 256 * 8 / 8 = slots * 512 ∧
    slots * 2 * 256 * 4 / 8 = slots * 256 ∧
    slots * 2 * 256 * 5 / 8 = slots * 320 ∧
    slots * 2 * 2 = slots * 4 := by omega

-- regions() gives the compact pitch, transfer_snapshot() recovers
-- the token stride, and snapshot_bytes() sums bytes * rows.
theorem payload (slots pos layers bytes : Nat) (capacity : 0 < slots) (live : 0 < pos) :
    let part := slots * bytes / slots * pos
    part = pos * bytes ∧ part / pos = bytes ∧ part * layers = layers * pos * bytes := by
  dsimp only
  rw [Nat.mul_div_cancel_left _ capacity, Nat.mul_comm bytes pos,
      Nat.mul_div_cancel_left _ live, Nat.mul_comm _ layers, Nat.mul_assoc]
  exact ⟨rfl, rfl, rfl⟩

-- One logical run starting at page first and containing count pages.
structure Run where
  first : Nat
  count : Nat

def width (pos : Nat) (r : Run) := min (16 * r.count) (pos - 16 * r.first)

def Covers (r : Run) (t : Nat) := r.first ≤ t / 16 ∧ t / 16 < r.first + r.count

def Consecutive (v : Layout) (r : Run) :=
  ∀ i, r.first ≤ i → i < r.first + r.count →
    v.table i = v.table r.first + (i - r.first)

-- An adjacent-page test in the coalescing loop suffices.
theorem adjacent {r : Run}
    (step : ∀ i, r.first ≤ i → i+1 < r.first + r.count → v.table (i+1) = v.table i + 1) :
    Consecutive v r := by
  intro i lo hi
  induction lo with
  | refl => simp
  | @step i h ih =>
    rw [step i h hi, ih (by omega), Nat.succ_sub h, Nat.add_assoc]

-- An exact partition into positive runs. The only extra requirement
-- for merging adjacent pages is physical consecutiveness within a run.
inductive Plan (v : Layout) (pos : Nat) : Nat → List Run → Prop where
  | done : Plan v pos (pages pos) []
  | next {r : Run} {rs : List Run} :
      0 < r.count → Consecutive v r → Plan v pos (r.first + r.count) rs →
      Plan v pos r.first (r :: rs)

variable {r : Run} {rs : List Run}

def singles (first count : Nat) : List Run :=
  (List.range' first count).map (fun i => ⟨i, 1⟩)

theorem single_pages (v : Layout) (pos : Nat) :
    Plan v pos 0 (singles 0 (pages pos)) := by
  suffices ∀ n p, p + n = pages pos → Plan v pos p (singles p n) from
    this _ _ (Nat.zero_add _)
  intro n
  induction n with
  | zero =>
    intro p h
    rw [Nat.add_zero] at h
    simpa [singles, h] using (Plan.done : Plan v pos (pages pos) [])
  | succ n ih =>
    intro p h
    unfold singles
    rw [List.range'_succ, List.map_cons]
    refine Plan.next (r := ⟨p, 1⟩) (by decide : 0 < 1) ?_ (ih (p+1) (by omega))
    intro i lo hi
    simp only at lo hi ⊢
    rw [show i = p by omega, Nat.sub_self, Nat.add_zero]

-- The coalescing loop starts at first+1 and probes only the remaining
-- pages. Its bound is expressed as fuel = pages pos - (first+1).
def runEnd (v : Layout) (j : Nat) : Nat → Nat
  | 0 => j
  | n+1 => if v.table j = v.table (j-1) + 1 then runEnd v (j+1) n else j

theorem run_end (v : Layout) (j n : Nat) :
    let stop := runEnd v j n
    j ≤ stop ∧ stop ≤ j+n ∧
    ∀ i, j ≤ i → i < stop → v.table i = v.table (i-1) + 1 := by
  induction n generalizing j with
  | zero => simp [runEnd]; intros; omega
  | succ n ih =>
    dsimp only
    rw [runEnd]
    split
    · rename_i eq
      obtain ⟨lo, hi, step⟩ := ih (j+1)
      refine ⟨by omega, by omega, ?_⟩
      intro i a b
      by_cases same : i = j
      · subst i
        exact eq
      exact step i (by omega) b
    · exact ⟨by omega, by omega, by intros; omega⟩

def merged (v : Layout) (pos first : Nat) : List Run :=
  if first < pages pos then
    let stop := runEnd v (first+1) (pages pos - (first+1))
    ⟨first, stop - first⟩ :: merged v pos stop
  else []
termination_by pages pos - first
decreasing_by
  have lo := (run_end v (first+1) (pages pos - (first+1))).1
  omega

theorem merged_plan (v : Layout) (pos first : Nat) (h : first ≤ pages pos) :
    Plan v pos first (merged v pos first) := by
  rw [merged]
  split
  · let stop := runEnd v (first+1) (pages pos - (first+1))
    obtain ⟨lo, hi, step⟩ := run_end v (first+1) (pages pos - (first+1))
    have lower : first < stop := lo
    have upper : stop ≤ pages pos := by unfold stop; omega
    refine Plan.next (r := ⟨first, stop - first⟩) ?_ ?_ ?_
    · simp only
      omega
    · apply adjacent
      intro i a b
      simp only at a b
      exact step (i+1) (by omega) (by change i+1 < stop; omega)
    · simp only [Nat.add_sub_of_le (Nat.le_of_lt lower)]
      exact merged_plan v pos stop upper
  · rw [show first = pages pos by omega]
    exact Plan.done
termination_by pages pos - first
decreasing_by omega

theorem host_plan (plan : Plan v pos p rs) : Plan (host pos) pos p rs := by
  induction plan with
  | done => exact Plan.done
  | next h _ _ ih =>
    apply Plan.next h _ ih
    intro i lo _
    exact (Nat.add_sub_of_le lo).symm

-- A private contiguous allocation uses a single 2D copy, even when
-- the context limit is not a multiple of the page size.
theorem private_copy {capacity : Nat} (positive : 0 < pos) (within : pos ≤ capacity) :
    Fits (host capacity) pos ∧ Plan (host capacity) pos 0 [⟨0, pages pos⟩] ∧
      width pos ⟨0, pages pos⟩ = pos := by
  refine ⟨fun t h => host_fits capacity _ (Nat.lt_of_lt_of_le h within), ?_, ?_⟩
  · refine Plan.next (r := ⟨0, pages pos⟩) ?_ ?_ ?_
    · change 0 < pages pos
      unfold pages
      omega
    · exact adjacent (fun _ _ _ => rfl)
    · simp only [Nat.zero_add]
      exact Plan.done
  · simp [width, pages]
    omega

theorem exact_length (plan : Plan v pos p rs) :
    p ≤ pages pos ∧ (rs.map (width pos)).sum = pos - 16 * p := by
  induction plan with
  | done => simp [pages]; omega
  | @next r rs positive _ _ ih =>
    simp only [List.map_cons, List.sum_cons, ih.2, width]
    unfold pages at *
    omega

theorem plan_run (plan : Plan v pos p rs) (member : r ∈ rs) :
    0 < r.count ∧ r.first + r.count ≤ pages pos ∧ Consecutive v r := by
  induction plan with
  | done => simp at member
  | next h c tail ih =>
    rcases List.mem_cons.mp member with rfl | m
    · exact ⟨h, (exact_length tail).1, c⟩
    · exact ih m

theorem plan_covers (plan : Plan v pos p rs) (ht : t < pos) (lo : p ≤ t/16) :
    ∃ r ∈ rs, Covers r t := by
  induction plan with
  | done => exact False.elim (Nat.not_le.mpr (page_lt ht) lo)
  | @next r rs _ _ _ ih =>
    by_cases h : t/16 < r.first + r.count
    · exact ⟨r, List.mem_cons_self, lo, h⟩
    obtain ⟨r', m, c⟩ := ih (Nat.le_of_not_lt h)
    exact ⟨r', List.mem_cons_of_mem _ m, c⟩

-- Addresses within a single byte plane. 'start' is the pointer passed
-- to the 2D copy for one run after adding l row pitches.
def addr (v : Layout) (bytes l t b : Nat) :=
  (l * v.slots + Memory.slot 16 v.table t) * bytes + b

def start (v : Layout) (bytes l : Nat) (r : Run) :=
  (l * v.slots + v.table r.first * 16) * bytes

theorem loop_guard (p pos : Nat) : p * 16 < pos ↔ p < pages pos := by
  unfold pages
  omega

theorem slice_width (r : Run) (pos : Nat) :
    width pos r = min ((r.first + r.count) * 16) pos - r.first * 16 := by
  unfold width
  omega

theorem slice_address (v : Layout) (bytes l : Nat) (r : Run) :
    start v bytes l r = l * (v.slots * bytes) + v.table r.first * 16 * bytes := by
  rw [start, Nat.add_mul, Nat.mul_assoc l]

theorem host_address (pos bytes l t b : Nat) :
    addr (host pos) bytes l t b = (l * pos + t) * bytes + b := by
  simp [addr, host, Memory.flat]

theorem slot_in_run (c : Consecutive v r) (h : Covers r t) :
    Memory.slot 16 v.table t = v.table r.first * 16 + (t - 16 * r.first) := by
  unfold Memory.slot
  rw [c _ h.1 h.2]
  unfold Covers at h
  omega

theorem run_bounds (plan : Plan v pos 0 rs) (fits : Fits v pos) (m : r ∈ rs)
    (hl : l < layers) (bytes : Nat) :
    0 < width pos r ∧
    start v bytes l r + width pos r * bytes ≤ (l+1) * v.slots * bytes ∧
    (l+1) * v.slots * bytes ≤ layers * v.slots * bytes := by
  obtain ⟨positive, top, c⟩ := plan_run plan m
  unfold pages at top
  let last := 16 * r.first + width pos r - 1
  have ht : last < pos := by unfold last width; omega
  have h : Covers r last := by unfold Covers last width; omega
  have hv := fits last ht
  rw [slot_in_run c h] at hv
  refine ⟨by unfold width; omega, ?_, Nat.mul_le_mul_right bytes (Nat.mul_le_mul_right _ hl)⟩
  unfold start
  rw [← Nat.add_mul, Nat.succ_mul l]
  apply Nat.mul_le_mul_right
  unfold last width at *
  omega

-- A token's within-run byte offset is independent of the page table.
def rel (r : Run) (bytes t b : Nat) := (t - 16 * r.first) * bytes + b

theorem offset_lt (h : Covers r t) (ht : t < pos) (hb : b < bytes) :
    rel r bytes t b < width pos r * bytes :=
  (Marlin.linear (j := b) (i := t - 16*r.first)
    (by unfold width; unfold Covers at h; omega) hb).1

theorem offset_addr (c : Consecutive v r) (h : Covers r t) (bytes l b : Nat) :
    start v bytes l r + rel r bytes t b = addr v bytes l t b := by
  unfold start addr rel
  simp only [slot_in_run c h, Nat.add_mul, Nat.add_assoc]

-- Conversely each copied byte belongs to a live token of this run,
-- even in the last partial page.
theorem offset_live {off : Nat} (inside : off < width pos r * bytes) :
    ∃ t < pos, ∃ b < bytes, Covers r t ∧ rel r bytes t b = off := by
  have positive : 0 < bytes := Nat.pos_of_ne_zero (by intro h; simp [h] at inside)
  have lo := (Nat.div_lt_iff_lt_mul positive).2 inside
  have nonneg := Nat.zero_le (off / bytes)
  refine ⟨16*r.first + off/bytes, ?_, off%bytes, Nat.mod_lt _ positive, ?_, ?_⟩
  · unfold width at lo
    omega
  · unfold Covers
    unfold width at lo
    omega
  · unfold rel
    rw [Nat.add_sub_cancel_left, Nat.mul_comm, Nat.div_add_mod]

theorem digits {i j k m n : Nat} (hj : j < n) (hm : m < n)
    (eq : i * n + j = k * n + m) : i = k ∧ j = m := by
  have a := (Marlin.linear (Nat.lt_succ_self i) hj).2
  have d := (Marlin.linear (Nat.lt_succ_self k) hm).2
  rw [eq, d.1, d.2] at a
  exact ⟨a.1.symm, a.2.symm⟩

theorem address_eq {l' t' b' : Nat} (same : v.slots = w.slots)
    (h : Memory.slot 16 v.table t < v.slots) (h' : Memory.slot 16 w.table t' < w.slots)
    (hb : b < bytes) (hb' : b' < bytes)
    (eq : addr v bytes l t b = addr w bytes l' t' b') :
    l = l' ∧ Memory.slot 16 v.table t = Memory.slot 16 w.table t' ∧ b = b' := by
  obtain ⟨e, e'⟩ := digits hb hb' eq
  rw [same] at e h
  obtain ⟨row, col⟩ := digits h h' e
  exact ⟨row, col, e'⟩

-- Each 2D copy acts as a sequence of byte intervals, one per layer.
abbrev Buffer := Nat → UInt8

structure Window where
  src : Nat
  dst : Nat
  size : Nat

def row (v w : Layout) (pos bytes l : Nat) (r : Run) : Window :=
  ⟨start v bytes l r, start w bytes l r, width pos r * bytes⟩

def windows (v w : Layout) (pos layers bytes : Nat) (rs : List Run) :=
  rs.flatMap fun r => (List.range layers).map fun l => row v w pos bytes l r

theorem window_mem {x : Window} :
    x ∈ windows v w pos layers bytes rs ↔
    ∃ r ∈ rs, ∃ l < layers, row v w pos bytes l r = x := by
  simp [windows]

def applyRow (source before : Buffer) (x : Window) : Buffer :=
  fun i => if x.dst ≤ i ∧ i < x.dst + x.size then source (x.src + (i-x.dst)) else before i

def copy (v w : Layout) (pos layers bytes : Nat) (rs : List Run)
    (source initial : Buffer) : Buffer :=
  (windows v w pos layers bytes rs).foldl (applyRow source) initial

-- At a given address all writes agree, and either at least one occurs
-- or the old byte is already correct. No particular order is needed.
theorem fold_at {xs : List Window} {i : Nat} {value : UInt8} {source initial : Buffer}
    (cover : (∃ x ∈ xs, ∃ j < x.size, x.dst + j = i) ∨ initial i = value)
    (writes : ∀ x ∈ xs, ∀ j < x.size, x.dst + j = i → source (x.src + j) = value) :
    xs.foldl (applyRow source) initial i = value := by
  induction xs generalizing initial with
  | nil => simpa using cover
  | cons x xs ih =>
    rw [List.foldl_cons]
    refine ih ?_ (fun y m => writes y (List.mem_cons_of_mem _ m))
    by_cases hit : x.dst ≤ i ∧ i < x.dst + x.size
    · right
      rw [applyRow, if_pos hit]
      exact writes x List.mem_cons_self (i - x.dst) (by omega) (by omega)
    rcases cover with ⟨y, m, j, hj, e⟩ | old
    · rcases List.mem_cons.mp m with rfl | mem
      · omega
      · exact Or.inl ⟨y, mem, j, hj, e⟩
    · right
      rw [applyRow, if_neg hit, old]

-- The physical destination must have unique slots for the live prefix.
-- Gathering into a compact array imposes no uniqueness on the source.
theorem copy_at (read : Plan v pos 0 rs) (write : Plan w pos 0 rs)
    (fits : Fits w pos) (unique : Unique w pos)
    (hl : l < layers) (ht : t < pos) (hb : b < bytes) (source initial : Buffer) :
    copy v w pos layers bytes rs source initial (addr w bytes l t b) =
      source (addr v bytes l t b) := by
  unfold copy
  apply fold_at
  · obtain ⟨run, m, c⟩ := plan_covers write ht (Nat.zero_le _)
    exact Or.inl ⟨row v w pos bytes l run, window_mem.mpr ⟨run, m, l, hl, rfl⟩,
      rel run bytes t b, offset_lt c ht hb, offset_addr (plan_run write m).2.2 c _ _ _⟩
  intro x m off inside eq
  obtain ⟨run, member, layer, _, rfl⟩ := window_mem.mp m
  obtain ⟨u, hu, d, hd, c, rfl⟩ :=
    offset_live (r := run) (bytes := bytes) (pos := pos) inside
  simp only [row, offset_addr (plan_run write member).2.2 c] at eq
  obtain ⟨rfl, same, rfl⟩ := address_eq rfl (fits u hu) (fits t ht) hd hb eq
  have tok := Memory.no_alias 16 u t w.table (by decide)
    (unique _ (page_lt hu) _ (page_lt ht)) same
  subst t
  simp only [row, offset_addr (plan_run read member).2.2 c]

theorem copy_sizes (plan : Plan v pos 0 rs) (layers bytes : Nat) :
    (rs.map fun r => width pos r * bytes * layers).sum = layers * pos * bytes := by
  have total : ∀ xs : List Run, (xs.map fun r => width pos r * bytes * layers).sum =
      (xs.map (width pos)).sum * bytes * layers := by
    intro xs
    induction xs with
    | nil => simp
    | cons r xs ih => simp only [List.map_cons, List.sum_cons, Nat.add_mul, ih]
  rw [total rs, (exact_length plan).2, Nat.mul_zero, Nat.sub_zero]
  ac_rfl

theorem copy_bounds {x : Window}
    (read : Plan v pos 0 rs) (write : Plan w pos 0 rs)
    (src : Fits v pos) (dst : Fits w pos)
    (m : x ∈ windows v w pos layers bytes rs) :
    x.src + x.size ≤ layers * v.slots * bytes ∧
    x.dst + x.size ≤ layers * w.slots * bytes := by
  obtain ⟨run, member, layer, hl, rfl⟩ := window_mem.mp m
  obtain ⟨_, a, b⟩ := run_bounds read src member hl bytes
  obtain ⟨_, c, d⟩ := run_bounds write dst member hl bytes
  exact ⟨Nat.le_trans a b, Nat.le_trans c d⟩

-- In particular, choosing singles for both transfers always works.
-- Physical source bounds are checked independently by copy_bounds.
theorem roundtrip {ds : List Run} (gather : Plan v pos 0 rs) (scatter : Plan w pos 0 ds)
    (fits : Fits w pos) (unique : Unique w pos)
    (hl : l < layers) (ht : t < pos) (hb : b < bytes)
    (source scratch target : Buffer) :
    let saved := copy v (host pos) pos layers bytes rs source scratch
    copy (host pos) w pos layers bytes ds saved target (addr w bytes l t b) =
      source (addr v bytes l t b) := by
  dsimp only
  rw [copy_at (host_plan scatter) scatter fits unique hl ht hb,
      copy_at gather (host_plan gather) (host_fits pos) (host_unique pos) hl ht hb]

-- Untouched destination bytes are preserved even if their initial
-- contents differ from both the snapshot and the old device pool.
theorem scatter_unused (plan : Plan v pos 0 rs) (fits : Fits v pos)
    (same : v.slots = w.slots) (bound : Memory.slot 16 w.table t < w.slots)
    (unused : ∀ u < pos, Memory.slot 16 v.table u ≠ Memory.slot 16 w.table t)
    (hb : b < bytes) (layers l : Nat) (saved target : Buffer) :
    copy (host pos) v pos layers bytes rs saved target (addr w bytes l t b) =
      target (addr w bytes l t b) := by
  unfold copy
  apply fold_at (Or.inr rfl)
  intro x m off inside eq
  obtain ⟨run, member, layer, _, rfl⟩ := window_mem.mp m
  obtain ⟨u, hu, d, hd, c, rfl⟩ :=
    offset_live (r := run) (bytes := bytes) (pos := pos) inside
  simp only [row, offset_addr (plan_run plan member).2.2 c] at eq
  exact False.elim (unused u hu (address_eq same (fits u hu) bound hd hb eq).2.1)

theorem other_worker {otherPos : Nat} (plan : Plan v pos 0 rs)
    (fits : Fits v pos) (other : Fits w otherPos) (same : v.slots = w.slots)
    (apart : ∀ i < pages pos, ∀ j < pages otherPos, v.table i ≠ w.table j)
    (ht : t < otherPos) (hb : b < bytes) (layers l : Nat) (saved target : Buffer) :
    copy (host pos) v pos layers bytes rs saved target (addr w bytes l t b) =
      target (addr w bytes l t b) := by
  apply scatter_unused plan fits same (other t ht) _ hb
  intro u hu
  exact Memory.separate_pools 16 u t v.table w.table (by decide)
    (apart _ (page_lt hu) _ (page_lt ht))

theorem final_padding {blocks : Nat} {table : Nat → Nat}
    (plan : Plan (pool blocks table) pos 0 rs)
    (valid : ∀ i < pages pos, table i < blocks) (unique : Unique (pool blocks table) pos)
    (past : pos ≤ t) (allocated : t/16 < pages pos) (hb : b < bytes)
    (layers l : Nat) (saved target : Buffer) :
    let v := pool blocks table
    copy (host pos) v pos layers bytes rs saved target (addr v bytes l t b) =
      target (addr v bytes l t b) := by
  dsimp only
  apply scatter_unused plan (pool_fits valid) rfl _ _ hb
  · exact (Marlin.linear (valid _ allocated) (Nat.mod_lt t (by decide : 0 < 16))).1
  · intro u hu eq
    have := Memory.no_alias 16 u t table (by decide)
      (unique _ (page_lt hu) _ allocated) eq
    omega

-- A 48-slot pool and a per-request context limit of 32. Dividing the
-- layer pitch by the context limit gives an incorrect INT8 row width.
theorem pitch_failure :
    let pitch := 48 * 512
    pitch / 32 * 17 = 13056 ∧ pitch / 48 * 17 = 8704 := by
  decide

-- One layer of K scales, 17 live tokens, 4 bytes each. The worker
-- owns pages 1 and 2, while page 0 belongs to a different worker.
-- Even granting the old contiguous copy the correct byte width, its
-- gather reads page 0 and its scatter overwrites that neighbor.
theorem contiguous_failure :
    let v := pool 3 (· + 1)
    let rs := singles 0 2
    let data : Buffer := fun i => i.toUInt8
    let fill : Buffer := fun _ => 255
    let oldSave := applyRow data fill ⟨0, 0, 17 * 4⟩
    let saved := copy v (host 17) 17 1 4 rs data fill
    let oldLoad := applyRow oldSave fill ⟨0, 0, 17 * 4⟩
    let loaded := copy (host 17) v 17 1 4 rs saved fill
    oldSave 0 = 0 ∧ saved 0 = 64 ∧ saved 67 = 131 ∧
    oldLoad 0 = 0 ∧ loaded 0 = 255 ∧ loaded 64 = 64 ∧ loaded 132 = 255 := by
  decide

end PagedSnapshot
