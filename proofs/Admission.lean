import Std

/-!
QwenEngine::batch_pages and scheduler_loop. Count references for every
live slot, including an incoming request and any pages retained across a
solo handoff. Detached checkpoints record epochs without pinning pages.

Assume valid page IDs, no counter or epoch overflow, accurate refcounts,
serialized changes and a pool in which an inactive victim can be reused.
This is a capacity argument. It does not prove the copy implementation,
the safety of concurrent device operations or fairness of the queue.
-/
namespace Admission

def pages (tokens : Nat) := (tokens + 15) / 16

-- Number of table entries required by ensure_blocks_writable_slot.
def writable (start count : Nat) :=
  if count = 0 then 0 else (start + count - 1) / 16 + 1

theorem covers (tokens n : Nat) : pages tokens ≤ n ↔ tokens ≤ 16*n := by
  unfold pages
  omega

-- The preceding MTP pair can extend the write to the left, but the end
-- exclusive is unchanged. Applies to positive chunks, including scalar.
theorem endpoint {pos prev n : Nat} (back : prev ≤ pos) (nonempty : 0 < n) :
    writable (pos - prev) (n + prev) = pages (pos + n) := by
  unfold writable pages
  split <;> omega

def committedPages (ctx prompt limit : Nat) := pages (min ctx (prompt + limit - 1))

def reservation (ctx prompt limit : Nat) (mtp : Bool) :=
  let extra := if mtp && 3 ≤ limit then 5 else 0
  pages (min ctx (prompt + limit - 1 + extra))

def batchPages (ctx prompt limit : Nat) (mtp : Bool) (held : Nat) :=
  if prompt = 0 ∨ limit = 0 then held else max held (reservation ctx prompt limit mtp)

-- One output is pending at the start of each iteration.
def Pending (prompt limit generated pos : Nat) : Prop :=
  1 ≤ generated ∧ generated ≤ limit ∧ pos + 1 = prompt + generated

theorem first {prompt limit : Nat} (positive : 1 ≤ limit) :
    Pending prompt limit 1 prompt := ⟨Nat.le_refl _, positive, rfl⟩

-- Every resumed step advances both the number of outputs and the
-- number of processed inputs by n. A verified step may stop early.
theorem advance {prompt limit generated pos n : Nat}
    (live : Pending prompt limit generated pos) (budget : generated + n ≤ limit) :
    Pending prompt limit (generated + n) (pos + n) ∧
      pos + n = prompt + (generated + n) - 1 := by
  unfold Pending at *
  omega

theorem prefill {ctx prompt limit pos prev n : Nat}
    (valid : prompt < ctx) (positive : 1 ≤ limit)
    (back : prev ≤ pos) (nonempty : 0 < n) (chunk : pos + n ≤ prompt) :
    writable (pos - prev) (n + prev) ≤ committedPages ctx prompt limit := by
  rw [endpoint back nonempty]
  unfold committedPages pages
  omega

-- n = 1 for scalar decode, n = keep_steps for verified history. A
-- context-stop step can consume its input and skip its final emission.
theorem committed {ctx prompt limit generated pos prev n : Nat}
    (live : Pending prompt limit generated pos) (budget : generated + n ≤ limit)
    (back : prev ≤ pos) (nonempty : 0 < n) (context : pos + n ≤ ctx) :
    writable (pos - prev) (n + prev) ≤ committedPages ctx prompt limit := by
  rw [endpoint back nonempty]
  have := (advance live budget).2
  unfold committedPages pages
  omega

-- Forced close emits c terminators and must still have room for a new
-- pending output to reach the forward pass. Earlier stops do not write.
theorem close {ctx prompt limit generated pos prev c : Nat}
    (live : Pending prompt limit generated pos) (more : generated + c < limit)
    (back : prev ≤ pos) (context : pos + (c + 1) < ctx) :
    writable (pos - prev) (c + 1 + prev) ≤ committedPages ctx prompt limit :=
  committed live (by omega) back (by omega) (by omega)

theorem ordinary (ctx prompt limit : Nat) (mtp : Bool) :
    committedPages ctx prompt limit ≤ reservation ctx prompt limit mtp := by
  simp only [reservation, committedPages, pages]
  split <;> omega

-- T_ver = k + 1. The guard checks pos + T_ver + 2. Allocation starts
-- one earlier and touches positions through pos + k + 1 inclusive.
theorem verify {ctx prompt limit generated pos k : Nat}
    (live : Pending prompt limit generated pos) (positive : 1 ≤ pos)
    (budget : generated + 2 ≤ limit) (context : pos + k + 3 ≤ ctx) (depth : k ≤ 5) :
    writable (pos - 1) (k + 3) = pages (pos + k + 2) ∧
    writable (pos - 1) (k + 3) ≤ reservation ctx prompt limit true := by
  unfold Pending at live
  have extra : 3 ≤ limit := by omega
  simp only [reservation, extra, decide_true, Bool.and_true, if_true]
  unfold writable pages
  split <;> omega

theorem no_lookahead {ctx prompt limit : Nat} {mtp : Bool}
    (disabled : mtp = false ∨ limit < 3) :
    reservation ctx prompt limit mtp = committedPages ctx prompt limit := by
  rcases disabled with off | small
  · simp [reservation, off, committedPages]
  · simp [reservation, Nat.not_le.mpr small, committedPages]

-- A solo graph can leave more pages in the table than a batch would
-- request. Count them immediately. Later expansion within the reservation
-- cannot increase this charge.
theorem handoff {ctx prompt limit held need : Nat} {mtp : Bool}
    (valid : 0 < prompt ∧ 0 < limit) (bound : need ≤ reservation ctx prompt limit mtp) :
    max held need ≤ batchPages ctx prompt limit mtp held ∧
    batchPages ctx prompt limit mtp (max held need) =
      batchPages ctx prompt limit mtp held := by
  unfold batchPages
  split <;> omega

theorem fits_alone {ctx prompt limit held : Nat} {mtp : Bool} (ok : held ≤ pages ctx) :
    batchPages ctx prompt limit mtp held ≤ pages ctx := by
  simp only [batchPages, reservation, pages] at *
  split <;> omega

structure Slot where
  prompt : Nat
  limit : Nat
  mtp : Bool
  ids : List Nat

def charge (ctx : Nat) (s : Slot) :=
  batchPages ctx s.prompt s.limit s.mtp s.ids.length

def budget (ctx : Nat) (slots : List Slot) := (slots.map (charge ctx)).sum
def owners (slots : List Slot) := slots.flatMap Slot.ids

-- The check on the FIFO head is equivalent to bounding all reservations
-- together. Prior admissions guarantee that the subtraction cannot wrap.
theorem fifo {ctx : Nat} {slots : List Slot} (next : Slot) (fits : budget ctx slots ≤ pages ctx) :
    charge ctx next ≤ pages ctx - budget ctx slots ↔ budget ctx (next :: slots) ≤ pages ctx := by
  change _ ↔ charge ctx next + budget ctx slots ≤ pages ctx
  omega

-- Scalar steps, chunks and verified steps may all grow or remap an
-- existing page table. Their reservation stays fixed at any slot index.
theorem grow {ctx need : Nat} {s : Slot} (before after : List Slot) (ids : List Nat)
    (live : 0 < s.prompt ∧ 0 < s.limit)
    (bound : need ≤ reservation ctx s.prompt s.limit s.mtp)
    (size : ids.length = max s.ids.length need) :
    budget ctx (before ++ {s with ids := ids} :: after) = budget ctx (before ++ s :: after) := by
  have same : charge ctx {s with ids := ids} = charge ctx s := by
    change batchPages ctx s.prompt s.limit s.mtp ids.length = _
    rw [size]
    exact (handoff live bound).2
  induction before with
  | nil => simp [budget, same]
  | cons h rest ih =>
    change charge ctx h + budget ctx (rest ++ {s with ids := ids} :: after) = charge ctx h + _
    rw [ih]
    rfl

theorem retire (ctx : Nat) (s : Slot) (before after : List Slot) :
    budget ctx (before ++ after) ≤ budget ctx (before ++ s :: after) := by
  induction before with
  | nil => simp [budget]
  | cons h rest ih => exact Nat.add_le_add_left ih (charge ctx h)

theorem covered (ctx : Nat) (slot : Slot) : slot.ids.length ≤ charge ctx slot := by
  unfold charge batchPages
  split <;> omega

-- Repeated physical IDs still consume multiple references.
theorem references (ctx : Nat) (slots : List Slot) :
    (owners slots).length ≤ budget ctx slots := by
  induction slots with
  | nil => simp [owners, budget]
  | cons s rest ih => simpa [owners, budget] using Nat.add_le_add (covered ctx s) ih

-- Even with no sharing, a distinct physical page can be assigned to
-- every reserved logical page, including future growth.
theorem private_layout {ctx : Nat} {slots : List Slot} (fits : budget ctx slots ≤ pages ctx) :
    ∃ ids : List Nat, ids.Nodup ∧ ids.length = budget ctx slots ∧ ∀ i ∈ ids, i < pages ctx := by
  refine ⟨List.range (budget ctx slots), List.nodup_range, List.length_range, ?_⟩
  intro i mem
  exact Nat.lt_of_lt_of_le (List.mem_range.mp mem) fits

def Full (ids : List Nat) (pool : Nat) := ∀ i, i < pool → i ∈ ids

theorem full_length {pool : Nat} {ids : List Nat} (full : Full ids pool) :
    pool ≤ ids.length := by
  induction pool generalizing ids with
  | zero => omega
  | succ n ih =>
    have mem := full n (by omega)
    have pos := List.length_pos_of_mem mem
    have smaller : Full (ids.erase n) n := by
      intro i hi
      rw [List.mem_erase_of_ne (by omega : i ≠ n)]
      exact full i (by omega)
    have lower := ih smaller
    rw [List.length_erase_of_mem mem] at lower
    omega

-- If all physical pages have an owner then another reference to any ID
-- would keep the pool full after erasing that reference. This contradicts
-- the number of reservations.
theorem exclusive {pool : Nat} {ids : List Nat} (fits : ids.length ≤ pool)
    (full : Full ids pool) {i : Nat} (mem : i ∈ ids) : ids.count i = 1 := by
  by_cases one : ids.count i = 1
  · exact one
  have pos := List.count_pos_iff.mpr mem
  have still : Full (ids.erase i) pool := by
    intro j hj
    by_cases e : j = i
    · subst j
      apply List.count_pos_iff.mp
      rw [List.count_erase_self]
      omega
    · rw [List.mem_erase_of_ne e]
      exact full j hj
  have lower := full_length still
  have positive := List.length_pos_of_mem mem
  rw [List.length_erase_of_mem mem] at lower
  omega

-- A page with two owners always has a potential copy destination.
theorem write {ctx : Nat} {slots : List Slot} (fits : budget ctx slots ≤ pages ctx)
    {i : Nat} (mem : i ∈ owners slots) :
    (∃ j, j < pages ctx ∧ j ∉ owners slots) ∨ (owners slots).count i = 1 := by
  by_cases full : Full (owners slots) (pages ctx)
  · exact Or.inr (exclusive (Nat.le_trans (references ctx slots) fits) full mem)
  · unfold Full at full
    rw [Classical.not_forall] at full
    simp only [Classical.not_imp] at full
    exact Or.inl full

-- An extension of a page table needs no in-place fallback. Before
-- allocating a new entry, at least one logical reservation is unused.
theorem room {ctx : Nat} {slots : List Slot}
    (need : ∃ s ∈ slots, s.ids.length < charge ctx s) :
    (owners slots).length < budget ctx slots := by
  induction slots with
  | nil => simp at need
  | cons s rest ih =>
    have one := covered ctx s
    have others := references ctx rest
    change (s.ids ++ owners rest).length < charge ctx s + budget ctx rest
    rw [List.length_append]
    obtain ⟨x, mem, more⟩ := need
    rcases List.mem_cons.mp mem with rfl | h
    · omega
    · have := ih ⟨x, h, more⟩
      omega

theorem extend {ctx : Nat} {slots : List Slot} (fits : budget ctx slots ≤ pages ctx)
    (need : ∃ s ∈ slots, s.ids.length < charge ctx s) :
    ∃ j, j < pages ctx ∧ j ∉ owners slots := by
  have h : ¬ Full (owners slots) (pages ctx) := by
    intro full
    have := full_length full
    have := room need
    omega
  unfold Full at h
  rw [Classical.not_forall] at h
  simpa only [Classical.not_imp] using h

-- Device references in a detached checkpoint are pairs of page ID and
-- epoch. A sole owner can invalidate the old snapshots without copying.
def valid (epochs : Nat → Nat) (entries : List (Nat × Nat)) :=
  ∀ j e, (j, e) ∈ entries → e = epochs j

def bump (epochs : Nat → Nat) (i j : Nat) :=
  if j = i then epochs j + 1 else epochs j

theorem in_place {ctx : Nat} {slots : List Slot} (fits : budget ctx slots ≤ pages ctx)
    (full : Full (owners slots) (pages ctx)) {i : Nat} (mem : i ∈ owners slots)
    (epochs : Nat → Nat) :
    (owners slots).count i = 1 ∧
    ∀ entries, valid epochs entries →
      (valid (bump epochs i) entries ↔ ∀ e, (i, e) ∉ entries) := by
  refine ⟨exclusive (Nat.le_trans (references ctx slots) fits) full mem, ?_⟩
  intro entries prior
  constructor
  · intro after e member
    have := prior i e member
    have later := after i e member
    simp [bump] at later
    omega
  · intro missing j e member
    have ne : j ≠ i := fun eq => missing e (eq ▸ member)
    simpa [bump, ne] using prior j e member

-- At prompt 26, g = 1 and limit 3, verification is eligible at depth five.
-- Four extra positions would end at token count 32 and miss page three.
theorem tight :
    Pending 26 3 1 26 ∧ 1 + 2 ≤ 3 ∧ 26 + 5 + 3 ≤ 64 ∧
    pages (26 + 3 - 1 + 4) = 2 ∧ writable (26 - 1) (5 + 3) = 3 ∧
    batchPages 64 26 3 true 0 = 3 := by
  unfold Pending
  decide

-- Two disjoint 2032-token prompts start with 127 pages each. With MTP
-- the final scalar step revisits the preceding page. When it is sealed,
-- the old copy path needs a 257th page after the second table grows.
theorem old_scratch :
    pages 2032 = 127 ∧ (2032 - 1) / 16 = 126 ∧
    writable (2032 - 1) (1 + 1) = 128 ∧
    2 * batchPages 4096 2032 2 true 0 = pages 4096 ∧
    pages 4096 < 2 * writable (2032 - 1) (1 + 1) + 1 ∧
    Full (List.range (2 * writable (2032 - 1) (1 + 1))) (pages 4096) := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_⟩
  intro i hi
  exact List.mem_range.mpr hi

-- Two disjoint 2048-token prompts already occupy the entire pool at
-- prefill. Their final scalar inputs would require two more pages.
theorem delay :
    2 * pages 2048 = pages 4096 ∧ 2 * writable (2048 - 1) (1 + 1) = 258 ∧
    ¬ (batchPages 4096 2048 2 true 0 ≤
      pages 4096 - batchPages 4096 2048 2 true 0) := by decide

end Admission
