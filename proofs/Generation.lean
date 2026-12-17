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

-- Qwen4 finish_candidates stores the xorshift state before multiplying
-- it to obtain a draw. A rejected suffix must not consume further draws.
def nextState (seed : Nat) : Nat :=
  let x := if seed == 0 then 0x9E3779B97F4A7C15 else seed
  let y := x ^^^ (x >>> 12)
  let z := y ^^^ ((y <<< 25) % 2^64)
  z ^^^ (z >>> 27)

def draws : Nat → Nat → Nat
  | 0, x => x
  | n+1, x => draws n (nextState x)

def Seeded (xs ys : List Nat) (vocab n seed serialFinal otherFinal : Nat) : Prop :=
  0 < n ∧ xs.length = n ∧ (∀ i ∈ xs, i < vocab) ∧ xs = ys ∧ seed < 2^64 ∧
    serialFinal = draws n seed ∧ otherFinal = serialFinal

theorem sampled {xs ys : List Nat} {vocab n seed serialFinal otherFinal : Nat}
    (ok : 0 < n && xs.length == n && xs.all (· < vocab) && xs == ys &&
      seed < 2^64 && serialFinal == draws n seed && otherFinal == serialFinal) :
    Seeded xs ys vocab n seed serialFinal otherFinal := by
  simpa only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq,
    and_assoc, Seeded] using ok

-- Qwen4 uses seed 42 for both the 128-choice suffix runs and the 11
-- sampled steps across the sparse boundary. Only literals enter the proof.
def recordSeeded (label : String) (xs ys : List Nat) (a b n : Nat) : IO Unit := do
  unless n > 0 && xs.length == n && xs.all (· < 248320) && xs == ys && a == b && a == draws n 42 do
    throw <| IO.userError "Seeded token or RNG drift"
  let some path ← IO.getEnv "CUDA_TIMING_LEAN" | return
  IO.FS.withFile path .append fun out => do
    out.putStrLn s!"-- {label} sampled IDs and final RNG"
    out.putStrLn s!"example : Generation.Seeded {xs} {ys} 248320 {n} 42 {a} {b} := Generation.sampled rfl"

end Generation
