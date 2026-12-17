import Admission

/-!
Qwen4Model::forward_batch_decode and Workers::can_keep_pages. Model
successful init and attach_dflash2 calls in the modification order of
new_capture_id's process-wide atomic counter. The worker is exclusively
leased during use. All graph-bound addresses and static settings are
stable between such events, and a freed worker (ID zero) cannot run.
The uniqueness proofs require fewer than 2^64 issued IDs.

For allocation assume one shared pool, disjoint pages, a complete free
list, no size overflow, and synchronization before reset releases pages.
This proves a capacity bound at allocation time. Concurrent demand can
still exceed capacity. The model makes no scheduling or fairness claims.
-/
namespace WorkerPool

-- Addresses include the device page table pointer, whose contents may
-- change independently. DFlash attachment installs a new tap buffer.
structure Binding where
  worker : Nat
  addresses : List Nat
  taps : Option Nat
  deriving DecidableEq

structure Entry where
  id : UInt64
  binding : Binding

def ticket (i : Nat) := UInt64.ofNat (i + 1)

theorem counter (i : Nat) : ticket 0 = 1 ∧ ticket (i+1) = ticket i + 1 := by
  exact ⟨rfl, UInt64.ofNat_add (i+1) 1⟩

theorem ticket_nat {i : Nat} (room : i+1 < 2^64) : (ticket i).toNat = i+1 := by
  rw [ticket, UInt64.toNat_ofNat', Nat.mod_eq_of_lt room]

-- The log is a proof device. A cache may still contain entries from
-- former lifetimes, including versions of a different worker.
def issue (log : List Binding) (b : Binding) : Entry := ⟨ticket log.length, b⟩

def Recorded (log : List Binding) (e : Entry) :=
  ∃ i < log.length, log[i]? = some e.binding ∧ e.id = ticket i

variable {log : List Binding} {a b : Entry}

theorem issued (log : List Binding) (args : Binding) :
    Recorded (log ++ [args]) (issue log args) := by
  refine ⟨log.length, by simp, ?_, rfl⟩
  simp [issue, List.getElem?_append_right]

theorem retained (prior : Recorded log a) (later : List Binding) :
    Recorded (log ++ later) a := by
  obtain ⟨i, hi, mem, id⟩ := prior
  exact ⟨i, by simp; omega, (List.getElem?_append_left hi).trans mem, id⟩

-- Even a rebuild at the same C++ address or an attachment with no
-- change to the rest of the worker gets a different nonzero ID.
theorem fresh (old : Recorded log a) (args : Binding) (room : log.length+1 < 2^64) :
    (issue log args).id ≠ 0 ∧ (issue log args).id ≠ a.id := by
  obtain ⟨i, hi, _, eq⟩ := old
  have now := ticket_nat room
  have thenId := ticket_nat (show i+1 < 2^64 by omega)
  simp only [issue, eq]
  constructor <;> intro same <;> rw [same] at now
  · rw [UInt64.toNat_zero] at now
    omega
  · omega

theorem unique (room : log.length < 2^64) (ha : Recorded log a) (hb : Recorded log b)
    (eq : a.id = b.id) : a = b := by
  obtain ⟨i, hi, x, hx⟩ := ha
  obtain ⟨j, hj, y, hy⟩ := hb
  have ids := congrArg UInt64.toNat (hx.symm.trans (eq.trans hy))
  rw [ticket_nat (by omega), ticket_nat (by omega)] at ids
  rw [show i = j by omega, y] at x
  have same := (Option.some.inj x).symm
  cases a
  cases b
  simp_all

-- List equality checks the width and every ID in order, as in
-- BatchGraphEntry::matches. No assumption about address reuse.
def key (slots : List Entry) := slots.map Entry.id

theorem cache_hit {saved current : List Entry} (room : log.length < 2^64)
    (old : ∀ e ∈ saved, Recorded log e) (live : ∀ e ∈ current, Recorded log e)
    (hit : key saved = key current) :
    saved.map Entry.binding = current.map Entry.binding := by
  unfold key at hit
  suffices saved = current by rw [this]
  apply List.ext_getElem (by simpa using congrArg List.length hit)
  intro i hi hj
  apply unique room (old _ (List.getElem_mem hi)) (live _ (List.getElem_mem hj))
  have eq := congrArg (fun ids => ids[i]?) hit
  simpa [List.getElem?_map, hi, hj] using eq

-- A DFlash attachment invalidates the tuple even when every worker
-- address and every previously allocated device buffer is unchanged.
theorem attachment (old : Recorded log a) (room : log.length+1 < 2^64)
    (tap : Nat) (before after : List Entry) :
    let attached := issue log {a.binding with taps := some tap}
    key (before ++ a :: after) ≠ key (before ++ attached :: after) := by
  dsimp only
  simp [key, Ne.symm (fresh old {a.binding with taps := some tap} room).2]

-- Worker 10 keeps a graph containing worker 20. Worker 20 is then
-- recreated at the same host address with different device buffers.
theorem pointer_only :
    let lead : Binding := ⟨10, [100], none⟩
    let old : Binding := ⟨20, [200], none⟩
    let new : Binding := ⟨20, [300], none⟩
    let saved := [issue [] lead, issue [lead] old]
    let current := [issue [] lead, issue [lead, old] new]
    saved.map (·.binding.worker) = current.map (·.binding.worker) ∧
    saved.map (·.binding.addresses) ≠ current.map (·.binding.addresses) ∧
    key saved ≠ key current := by decide

-- The no-wrap assumption is essential, even if zero is rejected.
theorem wrap : ticket (2^64) = ticket 0 := by decide

/- Initialization is a separate requirement from freshness. free_all
   clears the ID before every init attempt. An unsuccessful init leaves
   it clear. Attaching a drafter only changes a live target's bindings.
   Model successful CUDA operations, plus reset or failure. A rejected
   attachment leaves the state unchanged. Even wrapping to zero cannot
   admit an uninitialized worker. -/
namespace AdmissionId

structure Slot where
  initialized : Bool
  id : UInt64
  deriving DecidableEq

inductive Change where
  | clear
  | init (id : UInt64)
  | attach (id : UInt64)

def empty : Slot := ⟨false, 0⟩

def update (guarded : Bool) (s : Slot) : Change → Slot
  | .clear => empty
  | .init id => ⟨true, id⟩
  | .attach id =>
    if guarded && s.id == 0 then s else {s with id}

def valid (s : Slot) := s.id ≠ 0 → s.initialized = true

theorem step {s : Slot} (h : valid s) (c : Change) : valid (update true s c) := by
  cases c with
  | clear => simp [valid, update, empty]
  | init => simp [valid, update]
  | attach id =>
    by_cases zero : s.id = 0
    · simpa [update, zero] using h
    · simp [valid, update, zero, h zero]

theorem admitted (events : List Change) :
    valid (events.foldl (update true) empty) := by
  suffices ∀ s : Slot, valid s → valid (events.foldl (update true) s) from
    this empty (by simp [valid, empty])
  induction events with
  | nil => exact fun _ h => h
  | cons c _ ih => exact fun _ h => ih _ (step h c)

theorem former_attachment : ¬ valid (update false empty (.attach 1)) := by
  simp [valid, update, empty]

end AdmissionId

open Admission (pages)

-- Focus on one paged requester and the other HTTP workers. Represent
-- a private peer by zero context and zero pages in this shared pool.
structure Peer where
  context : Nat
  held : Nat
  busy : Bool

def bounded (peers : List Peer) := ∀ w ∈ peers, w.held ≤ pages w.context

def ceiling (peers : List Peer) := (peers.map fun w => pages w.context).sum

def canKeep (capacity ctx : Nat) (peers : List Peer) :=
  peers.isEmpty || decide (pages ctx + ceiling peers ≤ capacity / 16)

-- WorkerLease drains the stream and frees the pages before marking
-- a discarded worker idle. With retention allowed, charge the worst
-- case in which every idle peer actually keeps its resident prefix.
def charged (keep : Bool) (peers : List Peer) :=
  (peers.map fun w => if w.busy || keep then w.held else 0).sum

variable {peers : List Peer} {capacity ctx need held : Nat}

-- A successful ensure_paged_blocks keeps the old pages or grows to the
-- requested size. Reset returns to zero. Capacity is in physical slots.
theorem grow (was : held ≤ pages ctx) (within : need ≤ ctx) :
    max held (pages need) ≤ pages ctx := by
  unfold pages at *
  omega

theorem rounded_pool (requested : Nat) :
    pages requested * 16 / 16 = pages requested ∧
    requested ≤ pages requested * 16 ∧ pages requested * 16 < requested + 16 := by
  unfold pages
  omega

theorem allocation_bound (keep : Bool) (ok : bounded peers) :
    charged keep peers ≤ ceiling peers := by
  induction peers with
  | nil => exact Nat.le_refl _
  | cons w ws ih =>
    have head := ok w List.mem_cons_self
    have tail := ih (fun x hx => ok x (List.mem_cons_of_mem _ hx))
    simp only [charged, ceiling, List.map_cons, List.sum_cons] at tail ⊢
    split <;> omega

-- A valid request fits with every retained prefix iff it fits with
-- only the busy peers. This includes the one-worker exception.
theorem idle_safe (ok : bounded peers) (within : need ≤ ctx) :
    pages need + charged (canKeep capacity ctx peers) peers ≤ capacity / 16 ↔
    pages need + charged false peers ≤ capacity / 16 := by
  cases peers with
  | nil => simp [charged]
  | cons w ws =>
    by_cases fits : pages ctx + ceiling (w :: ws) ≤ capacity / 16
    · have demand : pages need ≤ pages ctx := by unfold pages; omega
      have busy := allocation_bound false ok
      have all := allocation_bound (canKeep capacity ctx (w :: ws)) ok
      omega
    · simp [canKeep, fits]

-- The free-list check needs only the additional pages, even when the
-- requesting worker already holds part or all of its required prefix.
theorem available (ok : bounded peers) (within : need ≤ ctx)
    (fit : pages need + charged false peers ≤ capacity / 16) (held : Nat) :
    pages need - held ≤
      capacity / 16 - (held + charged (canKeep capacity ctx peers) peers) := by
  have := (idle_safe ok within).mpr fit
  omega

theorem solo (ok : bounded peers) (idle : ∀ w ∈ peers, w.busy = false)
    (within : need ≤ ctx) (fit : pages need ≤ capacity / 16) (held : Nat) :
    pages need - held ≤
      capacity / 16 - (held + charged (canKeep capacity ctx peers) peers) := by
  have empty : charged false peers = 0 := by
    clear ok
    induction peers with
    | nil => rfl
    | cons w ws ih =>
      have rest := ih (fun x hx => idle x (List.mem_cons_of_mem _ hx))
      simp [charged, idle w List.mem_cons_self] at rest ⊢
      exact rest
  apply available ok within
  simpa [empty] using fit

-- Two 18-token contexts. Rounding only their sum suggests three pages
-- suffice. Retaining the first worker's two pages would prevent an
-- otherwise feasible 17-token request. A busy worker can still block it.
theorem stranded :
    let idle := [Peer.mk 18 2 false]
    let active := [Peer.mk 18 2 true]
    pages (18 + 18) = 3 ∧ pages 18 + ceiling idle = 4 ∧
    pages 17 + charged true idle > 48 / 16 ∧
    pages 17 + charged (canKeep 48 18 idle) idle ≤ 48 / 16 ∧
    pages 17 + charged (canKeep 48 18 active) active > 48 / 16 := by decide

end WorkerPool
