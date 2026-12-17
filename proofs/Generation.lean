import Trace

/-!
Serial CUDA generated the history. A CPU control predicted each next ID
given that history. The control's predictions after a disagreement are
not the continuation it would have generated on its own. Compare all
recorded runs against serial, then find the longest common prefix with
the control and count all agreements on the forced history.
-/
namespace Generation

def check (cpu serial : List Nat) (runs : List (List Nat))
    (width count n common hits : Nat) : Bool :=
  0 < count && 0 < n && cpu.length == n && serial.length == n &&
  cpu.all (· < width) && serial.all (· < width) &&
  runs.length == count && runs.all (· == serial) &&
  cpu.take common == serial.take common &&
  (common == n || (common < n && decide (cpu[common]? ≠ serial[common]?))) &&
  Trace.matchCount cpu serial == hits

def Verified (cpu serial : List Nat) (runs : List (List Nat))
    (width count n common hits : Nat) : Prop :=
  0 < count ∧ 0 < n ∧ cpu.length = n ∧ serial.length = n ∧
  (∀ i ∈ cpu, i < width) ∧ (∀ i ∈ serial, i < width) ∧
  runs.length = count ∧ common ≤ n ∧
  ∀ out ∈ runs, out = serial ∧ Trace.matchCount cpu out = hits ∧
    (∀ j ≤ n, cpu.take j = out.take j ↔ j ≤ common) ∧
    (common < n → cpu[common]? ≠ out[common]?)

theorem longest {a b : List Nat} {k n : Nat}
    (same : a.take k = b.take k) (last : k = n ∨ k < n ∧ a[k]? ≠ b[k]?) :
    ∀ j ≤ n, a.take j = b.take j ↔ j ≤ k := by
  intro j hj
  constructor
  · intro h
    by_cases le : j ≤ k
    · exact le
    rcases last with rfl | ⟨_, ne⟩
    · exact hj
    have eq := congrArg (fun xs : List Nat => xs[k]?) h
    exact False.elim (ne (by simpa [List.getElem?_take, Nat.lt_of_not_le le] using eq))
  · intro le
    simpa [List.take_take, Nat.min_eq_left le] using congrArg (List.take j) same

theorem sound {cpu serial : List Nat} {runs : List (List Nat)}
    {width count n common hits : Nat} (h : check cpu serial runs width count n common hits) :
    Verified cpu serial runs width count n common hits := by
  simp only [check, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq,
    decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨pos, len⟩, ca⟩, cb⟩, va⟩, vb⟩, size⟩, equal⟩, prefixEq⟩, last⟩, matched⟩ := h
  refine ⟨pos, len, ca, cb, va, vb, size, by omega, ?_⟩
  intro out mem
  have eq := equal out mem
  subst out
  refine ⟨rfl, matched, longest prefixEq last, ?_⟩
  intro lt
  exact (last.resolve_left (Nat.ne_of_lt lt)).2

-- Any deterministic evaluation of the emitted IDs, with the prompt and
-- answer key held fixed, scores these recorded runs exactly like serial.
theorem score {cpu serial : List Nat} {runs : List (List Nat)}
    {width count n common hits : Nat} (h : Verified cpu serial runs width count n common hits)
    {α : Type} (evaluate : List Nat → α) (out : List Nat) (mem : out ∈ runs) :
    evaluate out = evaluate serial := by
  obtain ⟨_, _, _, _, _, _, _, _, results⟩ := h
  exact congrArg evaluate (results out mem).1

end Generation
