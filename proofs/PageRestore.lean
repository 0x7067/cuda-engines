import Std

/-!
Reference counts in QwenEngine::acquire_prefix_blocks. Consider the state
after validating the checkpoint and releasing the caller's previous pages.
The remaining counts belong to other owners. Checkpoints themselves hold
an epoch for each page. Assume valid device IDs, no counter or epoch
overflow, serialized metadata updates, and no change to other owners during
the operation. Copies, epochs, and checkpoint lookup need separate tests.
Repeated resident IDs are allowed. Each occurrence owns one reference.
-/
namespace PageRestore

abbrev Pool := Nat → Nat

-- Negative entries encode -1 - host_slot. A match with a device ID is
-- possible only for a nonnegative entry. Nat.pred saturates as in the
-- guarded decrement in release_slot_blocks.
def change (op : Nat → Nat) (refs : Pool) (page : Int) : Pool :=
  fun i => if page = (i : Int) then op (refs i) else refs i

def pin (refs : Pool) (pages : List Int) := pages.foldl (change Nat.succ) refs
def release (refs : Pool) (pages : List Int) := pages.foldl (change Nat.pred) refs

theorem pin_count (refs : Pool) (pages : List Int) (i : Nat) :
    pin refs pages i = refs i + pages.count (i : Int) := by
  induction pages generalizing refs with
  | nil => simp [pin]
  | cons b bs ih =>
    change pin (change Nat.succ refs b) bs i = _
    rw [ih, List.count_cons]
    by_cases e : b = (i : Int) <;> simp [change, e] <;> omega

theorem release_count (refs : Pool) (pages : List Int) (i : Nat) :
    release refs pages i = refs i - pages.count (i : Int) := by
  induction pages generalizing refs with
  | nil => simp [release]
  | cons b bs ih =>
    change release (change Nat.pred refs b) bs i = _
    rw [ih, List.count_cons]
    by_cases e : b = (i : Int) <;> simp [change, e] <;> omega

-- The list contains the destinations returned by alloc_kv_block. Check
-- that each victim was inactive at the time of allocation. Each success
-- sets the count to one, including allocations before a failed copy.
def allocate (refs : Pool) : List Nat → Option Pool
  | [] => some refs
  | b :: bs =>
    if refs b = 0 then allocate (fun i => if i = b then 1 else refs i) bs else none

theorem allocated {refs held : Pool} {fresh : List Nat}
    (ok : allocate refs fresh = some held) (i : Nat) :
    held i = refs i + fresh.count i := by
  induction fresh generalizing refs with
  | nil =>
    simp only [allocate, Option.some.injEq] at ok
    simp [ok]
  | cons b bs ih =>
    rw [allocate] at ok
    split at ok
    · rename_i zero
      rw [ih ok, List.count_cons]
      by_cases e : b = i
      · subst i
        simp [zero, Nat.add_comm]
      · simp [e, Ne.symm e]
    · contradiction

-- The list of successful destinations may stop at any position, including
-- inside a batch before copies start. Other resident entries remain pinned
-- even when they occur after the last entry replaced.
def pending (pages : List Int) := pages.filter (· < 0)

def fill : List Int → List Nat → List Int
  | [], _ => []
  | b :: bs, [] => b :: bs
  | b :: bs, d :: ds =>
    if b < 0 then (d : Int) :: fill bs ds else b :: fill bs (d :: ds)

-- Splitting the queue into successive batches targets the same positions.
theorem fill_empty (pages : List Int) : fill pages [] = pages := by
  cases pages <;> rfl

theorem incremental (pages : List Int) (first next : List Nat) :
    fill (fill pages first) next = fill pages (first ++ next) := by
  induction pages generalizing first with
  | nil => simp [fill]
  | cons b bs ih =>
    cases first with
    | nil => simp [fill_empty]
    | cons d ds =>
      cases next with
      | nil => simp [fill_empty]
      | cons n ns =>
        have dn : ¬ (d : Int) < 0 := by omega
        by_cases e : b < 0 <;> simp [fill, e, dn, ih]

theorem untouched (pages : List Int) (fresh : List Nat) :
    pending (fill pages fresh) = (pending pages).drop fresh.length := by
  induction pages generalizing fresh with
  | nil => simp [fill, pending]
  | cons b bs ih =>
    cases fresh with
    | nil => simp [fill]
    | cons d ds =>
      unfold pending at *
      by_cases e : b < 0 <;> simp [fill, e, ih]

theorem fill_count (pages : List Int) (fresh : List Nat)
    (fits : fresh.length ≤ (pending pages).length) (i : Nat) :
    (fill pages fresh).count (i : Int) = pages.count (i : Int) + fresh.count i := by
  induction pages generalizing fresh with
  | nil =>
    have : fresh = [] := by simpa [pending] using fits
    simp [this, fill]
  | cons b bs ih =>
    cases fresh with
    | nil => simp [fill]
    | cons d ds =>
      by_cases e : b < 0
      · have ne : b ≠ (i : Int) := by omega
        have bound : ds.length ≤ (pending bs).length := by simpa [pending, e] using fits
        rw [fill, if_pos e, List.count_cons, ih ds bound]
        by_cases eq : d = i <;> simp [List.count_cons, eq, ne] <;> omega
      · have bound : (d :: ds).length ≤ (pending bs).length := by simpa [pending, e] using fits
        rw [fill, if_neg e, List.count_cons, ih _ bound]
        simp only [List.count_cons]
        omega

-- Upon swap this is the caller's ownership. There is no extra increment.
-- Up to that point the same list belongs to the rollback guard.
theorem transfer {base held : Pool} {pages : List Int} {fresh : List Nat}
    (fits : fresh.length ≤ (pending pages).length)
    (ok : allocate (pin base pages) fresh = some held) (i : Nat) :
    held i = base i + (fill pages fresh).count (i : Int) := by
  rw [allocated ok, pin_count, fill_count _ _ fits, Nat.add_assoc]

theorem active {base held : Pool} {pages : List Int} {fresh : List Nat}
    (fits : fresh.length ≤ (pending pages).length)
    (ok : allocate (pin base pages) fresh = some held) (i : Nat)
    (mem : (i : Int) ∈ fill pages fresh) :
    0 < held i ∧ allocate held [i] = none := by
  have pos : 0 < held i := by
    rw [transfer fits ok]
    have := List.count_pos_iff.mpr mem
    omega
  exact ⟨pos, by rw [allocate, if_neg (by omega)]⟩

-- Only the successful prefix is needed. In particular, a later
-- allocation need not be possible for this guarantee to hold.
theorem rollback {base held : Pool} {pages : List Int} {fresh : List Nat}
    (fits : fresh.length ≤ (pending pages).length)
    (ok : allocate (pin base pages) fresh = some held) :
    release held (fill pages fresh) = base := by
  funext i
  rw [release_count, transfer fits ok]
  omega

-- A host gap remains between resident entries when a batch is interrupted.
#guard fill [-1, 5, -2, 5, -3] [8] == [8, 5, -2, 5, -3]

theorem success {base held : Pool} {pages : List Int} {fresh : List Nat}
    (all : fresh.length = (pending pages).length)
    (ok : allocate (pin base pages) fresh = some held) :
    pending (fill pages fresh) = [] ∧ held = pin base (fill pages fresh) ∧
      release held (fill pages fresh) = base := by
  refine ⟨by rw [untouched, all, List.drop_length], ?_, rollback (Nat.le_of_eq all) ok⟩
  funext i
  rw [transfer (Nat.le_of_eq all) ok, pin_count]

-- Previously only the resident pins were dropped, then every position
-- was pinned again. After final release, each allocation still contributes
-- a reference. The old checkpoint must have published those destinations.
def oldInstall (held : Pool) (pages : List Int) (fresh : List Nat) :=
  pin (release held pages) (fill pages fresh)

theorem old_leak {base held : Pool} {pages : List Int} {fresh : List Nat}
    (ok : allocate (pin base pages) fresh = some held) (i : Nat) :
    release (oldInstall held pages fresh) (fill pages fresh) i = base i + fresh.count i := by
  rw [oldInstall, release_count, pin_count, release_count, allocated ok, pin_count]
  omega

-- Device page 0 and host slot 0, with slot 0 restored into device page 1.
-- The two final numbers are the old and new reference counts after teardown.
theorem double_count :
    let pages : List Int := [0, -1]
    let fresh := [1]
    (allocate (pin (fun _ => 0) pages) fresh).map (fun held =>
      let old := oldInstall held pages fresh
      let finished := fill pages fresh
      (old 0, old 1, release old finished 1, release held finished 1)) = some (1, 2, 1, 0) := by
  decide

-- alloc_host_kv_slot reaches this LRU loop only after checking for free
-- space and trying to grow. All candidates are occupied. Each host source
-- still needed by the restore has its last_used_tick set to INT64_MAX.
abbrev Slot := Nat × Int
def protectedTick : Int := 2^63 - 1

def tick : Option Slot → Int
  | none => protectedTick
  | some s => s.2

def consider (current : Option Slot) (s : Slot) :=
  if s.2 < tick current then some s else current

def victim (slots : List Slot) := slots.foldl consider none

def oldVictim : List Slot → Option Slot
  | [] => none
  | s :: rest => rest.foldl consider (some s)

theorem scan (slots : List Slot) (current : Option Slot) :
    let result := slots.foldl consider current
    tick result ≤ tick current ∧
    (∀ s ∈ slots, tick result ≤ s.2) ∧
    (∀ s, result = some s → current = some s ∨ (s ∈ slots ∧ s.2 < tick current)) := by
  induction slots generalizing current with
  | nil => simp
  | cons t ts ih =>
    simp only [List.foldl_cons, consider]
    by_cases e : t.2 < tick current
    · rw [if_pos e]
      obtain ⟨cap, lower, source⟩ := ih (some t)
      change tick (ts.foldl consider (some t)) ≤ t.2 at cap
      simp only [tick] at source
      refine ⟨by omega, ?_, ?_⟩
      · intro s member
        rcases List.mem_cons.mp member with eq | rest
        · exact eq.symm ▸ cap
        · exact lower s rest
      · intro s eq
        right
        rcases source s eq with same | ⟨mem, lt⟩
        · rw [← Option.some.inj same]
          exact ⟨List.mem_cons_self, e⟩
        · exact ⟨List.mem_cons_of_mem _ mem, by omega⟩
    · rw [if_neg e]
      obtain ⟨cap, lower, source⟩ := ih current
      refine ⟨cap, ?_, ?_⟩
      · intro s member
        rcases List.mem_cons.mp member with rfl | rest
        · omega
        · exact lower s rest
      · intro s eq
        rcases source s eq with same | ⟨mem, lt⟩
        · exact Or.inl same
        · exact Or.inr ⟨List.mem_cons_of_mem _ mem, lt⟩

theorem eligible {slots : List Slot} {s : Slot} (h : victim slots = some s) :
    s ∈ slots ∧ s.2 < protectedTick ∧ ∀ t ∈ slots, s.2 ≤ t.2 := by
  have H := scan slots none
  unfold victim at h
  rw [h] at H
  have := (H.2.2 s rfl).resolve_left (by simp)
  exact ⟨this.1, this.2, H.2.1⟩

theorem exhausted (slots : List Slot) :
    victim slots = none ↔ ∀ s ∈ slots, protectedTick ≤ s.2 := by
  constructor
  · intro h
    have H := scan slots none
    unfold victim at h
    rw [h] at H
    exact H.2.1
  · intro all
    cases h : victim slots with
    | none => rfl
    | some s =>
      obtain ⟨mem, lt, _⟩ := eligible h
      have := all s mem
      omega

-- Pin the negative checkpoint entries by their host encoding. The LRU
-- search may fail, but cannot return a slot still needed by this restore.
def protect (pages : List Int) (s : Slot) : Slot :=
  if -1 - (s.1 : Int) ∈ pages then (s.1, protectedTick) else s

theorem protected_host (pages : List Int) (slots : List Slot) {s : Slot}
    (found : victim (slots.map (protect pages)) = some s) :
    -1 - (s.1 : Int) ∉ pages := by
  obtain ⟨mem, lt, _⟩ := eligible found
  obtain ⟨original, _, rfl⟩ := List.mem_map.mp mem
  by_cases h : -1 - (original.1 : Int) ∈ pages
  · rw [protect, if_pos h] at lt
    exact False.elim ((Int.lt_irrefl _) lt)
  · simp [protect, h]

theorem protected_example :
    let slots := [(0, protectedTick)]
    oldVictim slots = some (0, protectedTick) ∧ victim slots = none := by decide

-- On failure the guard restores the prior tick only for a still-occupied
-- slot of the saved epoch. A completed batch may have freed and reused it.
def undoTick (occupied : Bool) (epoch saved : Nat) (now before : Int) :=
  if occupied && epoch == saved then before else now

theorem undo_live (saved : Nat) (before : Int) :
    undoTick true saved saved protectedTick before = before := by
  simp [undoTick]

theorem undo_reused {occupied : Bool} {epoch saved : Nat} (now before : Int)
    (changed : occupied = false ∨ epoch ≠ saved) :
    undoTick occupied epoch saved now before = now := by
  rcases changed with h | h <;> simp [undoTick, h]

end PageRestore
