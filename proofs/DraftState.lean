import Admission
import Memory
import Position
import Rollback
import Sparse
import Speculative

/-!
Qwen4Model::mtp_step and decode_step_mtp_greedy. Each successful step
processes one token in the extra full-attention layer, without PLE or
GDN. Assume stable, valid page mappings, separate HC buffers, ordered
successful launches, no overflow, and deterministic per-row operations.
The proposals need not match those from the old scratch layout. Target
equivalence requires the causal target answers of Speculative.verify.
-/
namespace DraftState

variable {pos depth k n : Nat}

-- mtp_base_ = -1 is represented by none. A reset or restore clears it
-- even when the new prompt has exactly the previous length.
structure Cursor where
  base : Option Nat
  next : Nat

def allowed (c : Cursor) (pos atPos : Nat) :=
  pos ≤ atPos ∧ (atPos = pos ∨ (c.base = some pos ∧ c.next = atPos))

def after (pos k : Nat) : Cursor := ⟨some pos, pos + k + 1⟩

theorem restart (next pos atPos : Nat) :
    allowed ⟨none, next⟩ pos atPos ↔ atPos = pos := by simp [allowed]; omega

theorem contiguous (pos k cur atPos : Nat) :
    allowed (after pos k) cur atPos ↔
      atPos = cur ∨ (cur = pos ∧ atPos = pos + k + 1) := by
  simp only [allowed, after, Option.some.injEq]
  omega

-- Reserving the verification span before the first proposal covers
-- every mtp_step check, including when the target ends on a page edge.
theorem reserve (pos : Nat) (inChain : k < depth) (short : depth ≤ 7) :
    Admission.pages (pos+k+1) ≤ Admission.pages (pos+depth+1) ∧
    k / 16 < Admission.pages (pos+k+1) ∧ k / 16 = 0 := by
  unfold Admission.pages
  omega

-- The explicit int3 overrides the local cache offset in resolve_token_pos.
def xyz (pos k : Nat) (delta : Int) : Position.Coord :=
  let p := ((pos + k : Nat) : Int) + delta
  (p, p, p)

theorem absolute (pos k : Nat) (delta : Int) :
    xyz pos k delta = Position.resolve pos k delta := by simp [xyz, Position.resolve]

structure Pool where
  full : Nat
  capacity : Nat
  table : Nat → Nat

def address (p : Pool) (k : Nat) := p.full * p.capacity + Memory.slot 16 p.table k

theorem scratch_bound (p : Pool) (valid : p.table 0 * 16 + 16 ≤ p.capacity) (short : k < 7) :
    p.full * p.capacity ≤ address p k ∧ address p k < (p.full+1) * p.capacity := by
  unfold address Memory.slot
  rw [show k/16 = 0 by omega, Nat.succ_mul]
  omega

theorem separate (p : Pool) {i j : Nat} (earlier : i < j) (short : j < 7) :
    address p i ≠ address p j := by
  intro eq
  have := Memory.no_alias 16 i j p.table (by decide) (by intros; omega)
    (Nat.add_left_cancel eq)
  omega

-- Sparse.positions is the deterministic selection including the tail.
-- Even arbitrary stale score words cannot affect a chain of this size.
theorem selected (scores : Sparse.Score) (short : n ≤ 7) :
    Sparse.positions scores n 512 = List.range n := Sparse.dense scores (by omega)

-- H packages hidden state, pending token and any observed logit bits.
-- A row of A includes K/V and scales. K is the raw index key, V its
-- compressed representation. project and finish can include rounding.
structure Ops (H A K V : Type) where
  project : H → Position.Coord → A × K
  compress : Position.Block K → V
  scores : Position.Cache K V → Sparse.Score
  finish : H → Position.Coord → List A → H

structure State (H A K V : Type) where
  target : H
  draft : H
  rows : Nat → A
  index : Position.Cache K V

variable {H A K V : Type}

def input (s : State H A K V) (k : Nat) := if k = 0 then s.target else s.draft

def step (ops : Ops H A K V) (p : Pool) (pos : Nat) (delta : Int)
    (s : State H A K V) (k : Nat) : State H A K V :=
  let h := input s k
  let coord := xyz pos k delta
  let row := ops.project h coord
  let mem := Rollback.write s.rows (address p k) row.1
  let idx := Position.step ops.compress s.index k (row.2, coord)
  let ids := Sparse.positions (ops.scores idx) (k+1) 512
  { s with rows := mem, index := idx,
           draft := ops.finish h coord (ids.map fun i => mem (address p i)) }

def run (ops : Ops H A K V) (p : Pool) (pos : Nat) (delta : Int)
    (s : State H A K V) : Nat → State H A K V
  | 0 => s
  | n+1 => step ops p pos delta (run ops p pos delta s n) n

variable (ops : Ops H A K V) (p : Pool) (base : Nat) (delta : Int) (s : State H A K V)

theorem target_unchanged (n : Nat) :
    (run ops p base delta s n).target = s.target ∧
    ∀ layer < p.full, ∀ slot < p.capacity,
      (run ops p base delta s n).rows (layer * p.capacity + slot) =
        s.rows (layer * p.capacity + slot) := by
  induction n with
  | zero => exact ⟨rfl, fun _ _ _ _ => rfl⟩
  | succ n ih =>
    refine ⟨ih.1, ?_⟩
    intro layer hl slot hs
    have lt := Rollback.layer_isolation layer p.full p.capacity p.capacity slot hl
      (Nat.le_refl _) hs
    have ne : layer * p.capacity + slot ≠ address p n := by unfold address; omega
    simpa only [run, step, Rollback.write, if_neg ne] using ih.2 layer hl slot hs

-- Every attended row was written by this invocation of the proposal
-- chain. The theorem names the exact earlier projection supplying it.
theorem written {i : Nat} (live : i < n) (short : n ≤ 7) :
    (run ops p base delta s n).rows (address p i) =
      (ops.project (input (run ops p base delta s i) i) (xyz base i delta)).1 := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [run]
    by_cases last : i = n
    · subst i
      simp [step, Rollback.write]
    · have ne := separate p (show i < n by omega) (by omega)
      simpa only [step, Rollback.write, if_neg ne] using ih (by omega) (by omega)

-- Eliminate the physical memory and score array from the recurrence.
theorem replay (short : n+1 ≤ 7) :
    (run ops p base delta s (n+1)).draft =
      ops.finish (input (run ops p base delta s n) n) (xyz base n delta)
        ((List.range (n+1)).map fun i =>
          (ops.project (input (run ops p base delta s i) i) (xyz base i delta)).1) := by
  calc
    _ = ops.finish (input (run ops p base delta s n) n) (xyz base n delta)
        ((List.range (n+1)).map fun i =>
          (run ops p base delta s (n+1)).rows (address p i)) := by
            simp only [run, step, selected _ short]
    _ = _ := by
      congr 1
      apply List.map_congr_left
      intro i hi
      exact written ops p base delta s (List.mem_range.mp hi) short

-- For n > 0, input is the newly computed draft, including its logits.
-- No equality of previous draft hidden state, data, index, or physical
-- mapping is required. Only the committed anchor has to agree.
theorem poison (q : Pool) (t : State H A K V) (same : s.target = t.target) (short : n ≤ 7) :
    input (run ops p base delta s n) n = input (run ops q base delta t n) n := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    cases n with
    | zero => exact same
    | succ k =>
      change (run ops p base delta s (k+1)).draft = (run ops q base delta t (k+1)).draft
      rw [replay ops p base delta s short, replay ops q base delta t short,
          ih k (by omega) (by omega)]
      congr 1
      apply List.map_congr_left
      intro i hi
      have h := List.mem_range.mp hi
      rw [ih i h (by omega)]

def key (i : Nat) : Position.Row K :=
  ((ops.project (input (run ops p base delta s i) i) (xyz base i delta)).2,
   Position.resolve base i delta)

-- Position.Valid gives both the live tail keys and their int3 positions.
-- Each group of four closes using its first proposal's coordinates.
theorem index_valid (n : Nat) :
    Position.Valid ops.compress (key ops p base delta s) n (run ops p base delta s n).index := by
  induction n with
  | zero => simp [Position.Valid]
  | succ n ih =>
    simpa only [run, step, key, absolute] using Position.step_valid ih

theorem index_poison (q : Pool) (t : State H A K V)
    (same : s.target = t.target) (short : n ≤ 7) :
    Position.LiveEq n (run ops p base delta s n).index (run ops q base delta t n).index := by
  apply Position.live_eq (index_valid ops p base delta s n)
  have valid := index_valid ops q base delta t n
  have eq : ∀ i < n, key ops q base delta t i = key ops p base delta s i := by
    intro i h
    unfold key
    rw [poison ops p base delta s q t same (show i ≤ 7 by omega)]
  constructor
  · intro b h
    rw [valid.1 _ h]
    congr 1
    exact Position.group_eq _ fun i _ hi => eq i (by omega)
  · intro j h
    rw [valid.2 _ h, eq _ (by omega)]

-- Even the additional full layer is shared by workers. During this
-- chain all MTP writes stay on our first logical page.
theorem other_worker (q : Pool) (sameLayer : p.full = q.full)
    (samePitch : p.capacity = q.capacity) (i : Nat)
    (apart : q.table (i/16) ≠ p.table 0) (short : n ≤ 7) :
    (run ops p base delta s n).rows (address q i) = s.rows (address q i) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have ne : address q i ≠ address p n := by
      unfold address
      rw [sameLayer, samePitch]
      exact fun eq => Memory.separate_pools 16 i n q.table p.table (by decide)
        (by rwa [show n/16 = 0 by omega]) (Nat.add_left_cancel eq)
    simpa only [run, step, Rollback.write, if_neg ne] using ih (by omega)

-- The historical call passed mtp_pos as the cache position. Its first
-- proposal writes just row pos, but for the test prefixes 16 and 2050
-- the selector includes row 0, which still depends on the old request.
theorem old_gap (scores : Sparse.Score) (positive : 0 < pos) (dense : pos ≤ 2050) :
    0 ∈ Sparse.positions scores (pos+1) 512 ∧
    Rollback.write (fun _ => 0) pos 2 0 ≠ Rollback.write (fun _ => 1) pos 2 0 := by
  rw [Sparse.dense scores (by omega), List.mem_range]
  simp [Rollback.write, Nat.ne_of_lt positive]

-- At the aligned prefix of test_mtp_state.cpp the old address also
-- indexes one past the page table unless the next page was preallocated.
theorem old_page (aligned : pos % 16 = 0) :
    pos / 16 = Admission.pages pos ∧ Admission.pages (pos+1) = Admission.pages pos + 1 := by
  unfold Admission.pages
  omega

-- At P=2050 the next proposal closes block 512 after only two fresh
-- keys. A compressor projecting the first key witnesses a stale read.
def legacyBlock (old : Nat) :=
  let c : Position.Cache Nat Nat := ⟨fun _ => 0, fun _ => (old, (0, 0, 0))⟩
  let first : Position.Block Nat → Nat := fun block => block.2.1
  let a := Position.step first c 2050 (2, xyz 2050 0 0)
  let b := Position.step first a 2051 (3, xyz 2050 1 0)
  b.compressed 512

theorem old_tail : legacyBlock 0 = 0 ∧ legacyBlock 1 = 1 := by decide

-- For the same target predictor, transitions, stopping policy and
-- budget, completely different proposal chains can change acceptance
-- lengths while leaving the final tokens and committed state identical.
theorem target_equivalent {S T : Type} [DecidableEq T]
    (predict : S → T) (advance : S → T → S) (stop : T → Bool)
    (old fresh : S → Nat → List T) (budget : Nat) (initial : S) :
    Speculative.batched predict advance stop old budget budget initial =
    Speculative.batched predict advance stop fresh budget budget initial := by
  rw [Speculative.decode_exact _ _ _ old _ _ _ (Nat.le_refl _),
      Speculative.decode_exact _ _ _ fresh _ _ _ (Nat.le_refl _)]

end DraftState
