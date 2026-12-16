import Boundary
import Rollback

/-!
QwenEngine::scheduler_loop, the two descending loops after batched MTP.
The batch ordinal b selects a block of T_ver target rows. slot_ids[b]
selects the persistent arena, which can be a different index.

Assume distinct active arenas, valid storage, ordered copies, and that
the captured rows satisfy the serial transition below. In particular,
any CUDA rounding must already agree on the relevant data. The first
loop reads a fixed capture. close_thinking can reuse that scratch only
in the second loop. This models successful synchronous observations of
the stream, not a proof of CUDA synchronization or cache eviction.
-/
namespace Retirement

variable {A T S H R P : Type}

-- consume_verified_batch in model.hpp appends the previous pending
-- input, then calls emit_slot_tok with each match or the final bonus.
-- n is the remaining output budget beyond the current prediction.
structure Receipt (T P : Type) where
  history : List T
  pending : T
  policy : P
  keep : Nat

def deliver (emit : P → T → P) (cut : P → Bool) (history : List T)
    (pending : T) (policy : P) (bonus : T) : Nat → List T → Receipt T P
  | _, [] => ⟨history ++ [pending], bonus, emit policy bonus, 1⟩
  | 0, t :: _ => ⟨history ++ [pending], t, emit policy t, 1⟩
  | n+1, t :: ts =>
    let next := emit policy t
    if cut next then ⟨history ++ [pending], t, next, 1⟩
    else
      let r := deliver emit cut (history ++ [pending]) t next bonus n ts
      { r with keep := r.keep + 1 }

-- Instantiate with matched = block.accepted and bonus = block.pending.
-- The last conjunct supplies the per-ordinal count used in retired.
theorem delivered (emit : P → T → P) (cut : P → Bool) (history : List T)
    (pending : T) (policy : P) (bonus : T) (n : Nat) (matched : List T) :
    let r := deliver emit cut history pending policy bonus n matched
    let out := Boundary.consume emit cut policy (n+1) (matched ++ [bonus])
    r.history ++ [r.pending] = (history ++ [pending]) ++ out.1 ∧
      r.policy = out.2 ∧ r.keep = out.1.length := by
  induction matched generalizing history pending policy n with
  | nil =>
    cases n <;> cases e : cut (emit policy bonus) <;>
      simp [deliver, Boundary.consume, e, Speculative.prepend]
  | cons t ts ih =>
    cases n with
    | zero =>
      cases e : cut (emit policy t) <;>
        simp [deliver, Boundary.consume, e, Speculative.prepend]
    | succ n =>
      cases e : cut (emit policy t) with
      | true => simp [deliver, Boundary.consume, e]
      | false =>
        simpa [deliver, Boundary.consume, e, Speculative.prepend, List.append_assoc] using
          ih (history ++ [pending]) t (emit policy t) n

-- First loop. Commit an ordinal's result to its physical slot.
def install (slots : List Nat) (save : Nat → Nat → A) (before : Nat → A)
    (offset : Nat := 0) : Nat → A :=
  (slots.zipIdx offset).reverse.foldl
    (fun mem e => Rollback.write mem e.1 (save e.2 e.1)) before

theorem installed (slots : List Nat) (save : Nat → Nat → A) (before : Nat → A)
    (offset b sid : Nat) (distinct : slots.Nodup) (atSlot : slots[b]? = some sid) :
    install slots save before offset sid = save (offset + b) sid := by
  induction slots generalizing offset b with
  | nil => simp at atSlot
  | cons x xs ih =>
    rw [List.nodup_cons] at distinct
    unfold install
    rw [List.zipIdx_cons, List.reverse_cons, List.foldl_append, List.foldl_cons, List.foldl_nil]
    cases b with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at atSlot
      simp [Rollback.write, atSlot]
    | succ b =>
      rw [List.getElem?_cons_succ] at atSlot
      have ne : sid ≠ x := by
        intro eq
        exact distinct.1 (eq ▸ List.mem_of_getElem? atSlot)
      simp only [Rollback.write, if_neg ne]
      rw [show offset + b.succ = offset + 1 + b by omega]
      exact ih (offset+1) b distinct.2 atSlot

-- S is the compact convolution/GDN state. H is the last hidden row.
-- R groups the per-slot compact records and the corresponding hidden
-- row in d_last_hid_. Grouping is logical, the buffers need not alias.
variable (step : S × H → T → S × H) (record : S × H → T → R)
variable (update : S → R → S) (hidden : R → H)

def trace (start : S × H) : List T → List R
  | [] => []
  | t :: ts => record start t :: trace (step start t) ts

theorem trace_take (start : S × H) (ts : List T) (k : Nat) :
    (trace step record start ts).take k = trace step record start (ts.take k) := by
  induction ts generalizing start k with
  | nil => simp [trace]
  | cons t ts ih => cases k <;> simp [trace, ih]

theorem replay (start : S × H) (ts : List T)
    (correct : ∀ s t, (update s.1 (record s t), hidden (record s t)) = step s t) :
    (trace step record start ts).foldl
        (fun s r => (update s.1 r, hidden r)) start = ts.foldl step start := by
  induction ts generalizing start with
  | nil => rfl
  | cons t ts ih => rw [trace, List.foldl_cons, correct, ih, List.foldl_cons]

-- The compact kernels replay every retained record. cudaMemcpyAsync
-- copies just the final hidden row at b * T_ver + consumed_matches.
def rows (scratch : Nat → R) (width b k : Nat) :=
  (List.range k).map fun j => scratch (b * width + j)

def compact (scratch : Nat → R) (width b k : Nat) (start : S × H) : S × H :=
  ((rows scratch width b k).foldl update start.1,
   hidden (scratch (b * width + (k - 1))))

theorem last_row (scratch : Nat → R) (width b k : Nat) (start : S × H) (pos : 0 < k) :
    compact update hidden scratch width b k start =
      (rows scratch width b k).foldl (fun s r => (update s.1 r, hidden r)) start := by
  have fst (rs : List R) (s : S × H) :
      (rs.foldl (fun p r => (update p.1 r, hidden r)) s).1 = rs.foldl update s.1 := by
    induction rs generalizing s with
    | nil => rfl
    | cons x xs ih => exact ih (update s.1 x, hidden x)
  cases k with
  | zero => omega
  | succ k => simp [compact, rows, List.range_succ, List.foldl_append, fst]

-- emit_mtp_forward_ops_slot reads a token one position after each
-- paired hidden row. Both reads stay within the retained block, and
-- the complete 5120-element last row fits before the next batch member.
theorem paired_offsets (b width keep : Nat) (pos : 0 < keep) (fit : keep ≤ width) :
    let base := b * width
    let last := base + (keep - 1)
    (last + 1) * 5120 ≤ ((b + 1) * width) * 5120 ∧
      ∀ j < keep - 1, base + 1 + j ≤ last ∧ (base + j + 1) * 5120 ≤ last * 5120 := by
  have := Rollback.layer_isolation b (b+1) width keep (keep-1) (by omega) fit (by omega)
  dsimp
  constructor
  · omega
  · intro j hj
    omega

-- consume_verified_batch counts the output that triggered the stop, but
-- leaves it pending. Emit/cut may use different policy states in each
-- slot. The captured prefix must be causal. All discarded rows are free.
-- The restored state therefore supports any subsequent input sequence,
-- including a changed continuation or the pending token plus a forced close.
theorem retired [DecidableEq T]
    (slots : List Nat) (before : Nat → S × H) (keep : Nat → Nat)
    (scratch : Nat → R) (width b sid : Nat) (anchor p : T) (ds ps : List T)
    (emit : P → T → P) (cut : P → Bool) (policy : P) (n : Nat)
    (distinct : slots.Nodup) (atSlot : slots[b]? = some sid)
    (correct : ∀ s t, (update s.1 (record s t), hidden (record s t)) = step s t)
    (captured : (trace step record (before sid) (anchor :: ds)).take (keep b) <+:
        rows scratch width b width)
    (count : keep b = (Boundary.consume emit cut policy (n+1)
        (Speculative.scan (fun _ => false) p ds ps).output).1.length) :
    let block := Speculative.scan (fun _ => false) p ds ps
    let visible := (Boundary.consume emit cut policy (n+1) block.output).1
    let after := install slots (fun i id =>
      compact update hidden scratch width i (keep i) (before id)) before
    0 < keep b ∧ keep b ≤ width ∧ ds.take (keep b - 1) = visible.dropLast ∧
      ∀ tail : List T, tail.foldl step (after sid) =
        ((anchor :: visible.dropLast) ++ tail).foldl step (before sid) := by
  let block := Speculative.scan (fun _ => false) p ds ps
  let visible := (Boundary.consume emit cut policy (n+1) block.output).1
  have key : (anchor :: ds).take (keep b) = anchor :: visible.dropLast := by
    rw [count]
    exact Boundary.checkpoint emit cut policy anchor p ds ps n
  have pos : 0 < keep b := by
    cases h : keep b with
    | zero => simp [h] at key
    | succ => omega
  have len : ∀ s ts, (trace step record s ts).length = ts.length := by
    intro s ts
    induction ts generalizing s with
    | nil => rfl
    | cons t ts ih => simp [trace, ih]
  rw [trace_take, key] at captured
  have size : (trace step record (before sid) (anchor :: visible.dropLast)).length = keep b := by
    change keep b = visible.length at count
    rw [len, List.length_cons, List.length_dropLast]
    omega
  have fit : keep b ≤ width := by
    have h := captured.length_le
    rw [size] at h
    simpa only [rows, List.length_map, List.length_range] using h
  have pairs : ds.take (keep b - 1) = visible.dropLast := by
    rw [← Nat.sub_add_cancel pos, List.take_succ_cons] at key
    exact (List.cons.inj key).2
  refine ⟨pos, fit, pairs, ?_⟩
  intro tail
  have kept : rows scratch width b (keep b) =
      trace step record (before sid) (anchor :: visible.dropLast) := by
    rw [List.prefix_iff_eq_take, size] at captured
    simpa only [rows, ← List.map_take, List.take_range, Nat.min_eq_left fit] using captured.symm
  rw [installed _ _ _ 0 b sid distinct atSlot, Nat.zero_add,
      last_row update hidden _ _ _ _ _ pos, kept, replay step record update hidden _ _ correct,
      List.foldl_append]

-- Second loop. The boolean includes the outcome of close_thinking.
-- Descending erase preserves the original rank of each unvisited slot.
def removeStopped (keep : Nat → Bool) : Nat → List Nat → List Nat
  | 0, xs => xs
  | i+1, xs => removeStopped keep i (if keep i then xs else xs.eraseIdx i)

theorem survivors (keep : Nat → Bool) (slots : List Nat) :
    removeStopped keep slots.length slots =
      slots.zipIdx.filterMap (fun e => if keep e.2 then some e.1 else none) := by
  have aux (xs rest : List Nat) :
      removeStopped keep xs.reverse.length (xs.reverse ++ rest) =
        (xs.reverse.zipIdx.filterMap (fun e => if keep e.2 then some e.1 else none)) ++ rest := by
    induction xs generalizing rest with
    | nil => simp [removeStopped]
    | cons x xs ih =>
      rw [List.reverse_cons, List.length_append, List.length_singleton, removeStopped,
          List.zipIdx_append, List.filterMap_append, List.append_assoc]
      rw [List.eraseIdx_append_of_length_le (Nat.le_refl _)]
      cases e : keep xs.reverse.length <;>
        simp [-List.length_reverse, e, List.zipIdx_cons, List.filterMap, ih, List.append_assoc]
  simpa using aux slots.reverse []

-- Two slots at MTP depth five. The second matches all five proposals
-- but the client cancels on its first prediction. In this toy recurrence
-- the state sums inputs and the hidden row is the most recent input.
-- Committing n_acc + 1 before emission saves the wrong values for key [1].
theorem overcommit :
    let block := Speculative.scan (fun _ => false) 2 [2,3,4,5,6] [3,4,5,6,7]
    let visible := (Boundary.consume (fun n _ => n + 1) (fun n => decide (n ≥ 1))
      0 6 block.output).1
    let save := fun k => compact Nat.add id (fun i => i - 5) 6 1 k (0, 0)
    1 :: visible.dropLast = [1] ∧ save visible.length = (1, 1) ∧
      save (block.accepted.length + 1) = (21, 6) := by decide

end Retirement
