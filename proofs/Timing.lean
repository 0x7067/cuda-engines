import Work
import Rates
import Trace

/-!
Compile the *actual* duration and rate vectors as closed Lean examples.
An executable checker parses the logs, computes the claimed bounds, and
emits only natural-number literals. The proof of each bound is checked
again by kernel reduction. No native_decide or trusted timing oracle.
The origin of the inputs, clock, rounding and matched work remain
assumptions. A bound below one is not a speedup.
-/
namespace Timing

def Bound (old new : List Nat) (num den count addends : Nat) : Prop :=
  old.length = count ∧ new.length = count ∧ 0 < den ∧ 0 < count ∧
    ∀ x ∈ old, ∀ y ∈ new, ∀ a b k tokens : Nat, 0 < k → 0 < tokens →
      (2*x-addends)*k ≤ a → b ≤ (2*y+addends)*k →
      num * (tokens * b) < den * (tokens * a)

theorem certify {old new : List Nat} {num den count addends : Nat}
    (pos : 0 < count) (h : Work.timingCheck old new num den count addends) :
    Bound old new num den count addends := by
  have shape := h
  simp only [Work.timingCheck, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at shape
  exact ⟨shape.1.1.1, shape.1.1.2, shape.1.2, pos, fun _ hx _ hy _ _ _ _ =>
    Work.timed_pair h hx hy⟩

-- Some drivers print one complete prediction vector per timed pass.
-- Others check five repeats in C++ and print one vector per window.
-- Keep that distinction explicit in the theorem and in each example.
structure Outputs where
  reference : List Nat
  before : List (List Nat)
  after : List (List Nat)
  vocab : Nat
  width : Nat
  perVector : Nat

def Outputs.check (o : Outputs) (count : Nat) : Bool :=
  0 < o.width && o.reference.length == o.width &&
  o.reference.all (· < o.vocab) &&
  o.before.length * o.perVector == count && o.after.length * o.perVector == count &&
  o.before.all (· == o.reference) && o.after.all (· == o.reference)

def Compared (old new : List Nat) (num den count addends : Nat) (o : Outputs) : Prop :=
  Bound old new num den count addends ∧
  0 < o.width ∧ o.reference.length = o.width ∧ (∀ t ∈ o.reference, t < o.vocab) ∧
  o.before.length * o.perVector = count ∧ o.after.length * o.perVector = count ∧
  (∀ row ∈ o.before, row = o.reference) ∧ (∀ row ∈ o.after, row = o.reference)

theorem compareRuns {old new : List Nat} {num den count addends : Nat} {o : Outputs}
    (pos : 0 < count) (times : Work.timingCheck old new num den count addends)
    (ids : o.check count) : Compared old new num den count addends o := by
  simp only [Outputs.check, Bool.and_eq_true, List.all_eq_true, beq_iff_eq,
    decide_eq_true_eq] at ids
  obtain ⟨⟨⟨⟨⟨⟨width, size⟩, vocab⟩, left⟩, right⟩, before⟩, after⟩ := ids
  exact ⟨certify pos times, width, size, vocab, left, right, before, after⟩

-- The CPU scores the histories from the serial GPU run. A speedup that
-- preserves those IDs inherits exactly the same agreements and differences
-- with the checkpoint, even when the checkpoint itself disagrees.
def AgainstSource (old new : List Nat) (num den count addends : Nat)
    (o : Outputs) (source : List Nat) (hits : Nat) : Prop :=
  Compared old new num den count addends o ∧
  source.length = o.width ∧ (∀ t ∈ source, t < o.vocab) ∧
  Trace.matchCount o.reference source = hits ∧
  ∀ row ∈ o.before ++ o.after, Trace.matchCount row source = hits ∧
    ∀ i : Nat, row[i]? = source[i]? ↔ o.reference[i]? = source[i]?

theorem compareSource {old new : List Nat} {num den count addends : Nat}
    {o : Outputs} {source : List Nat} {hits : Nat}
    (runs : Compared old new num den count addends o)
    (len : source.length = o.width) (valid : source.all (· < o.vocab))
    (agrees : Trace.matchCount o.reference source = hits) :
    AgainstSource old new num den count addends o source hits := by
  simp only [List.all_eq_true, decide_eq_true_eq] at valid
  refine ⟨runs, len, valid, agrees, ?_⟩
  obtain ⟨_, _, _, _, _, _, left, right⟩ := runs
  intro row h
  have same : row = o.reference := (List.mem_append.mp h).elim (left row) (right row)
  subst row
  exact ⟨agrees, fun _ => Iff.rfl⟩

def Aggregate (old new : List Nat) (num den : Nat) : Prop :=
  ∀ k a b : Nat, 0 < k → Rates.group k old a → Rates.group k new b → num * b < den * a

theorem group {old new : List Nat} {num den : Nat} (h : Rates.beats old new num den) :
    Aggregate old new num den := fun _ _ _ => Rates.aggregate h

-- A standalone script still checks its input without requesting a file.
-- During a Make run the sink is a new file in its private build directory.
private def emit (name term : String) : IO Unit := do
  let some path ← IO.getEnv "CUDA_TIMING_LEAN" | return
  let label := String.mk (name.toList.map fun c =>
    if c.isAlphanum || " ._-+/()=".toList.contains c then c else ' ')
  IO.FS.withFile path .append fun out => do
    out.putStrLn s!"-- {label}"
    out.putStrLn s!"example : Timing.{term}"

def bound (label : String) (old new : List Nat) (num den count addends : Nat) : IO Unit := do
  unless count > 0 && Work.timingCheck old new num den count addends do
    throw <| IO.userError s!"Duration bound failed for {label}"
  emit label s!"Bound {old} {new} {num} {den} {count} {addends} := Timing.certify (by decide) rfl"

-- Only the base and adapter were available for Pi. Never imply that
-- this CPU run used the historical materialized BF16 checkpoint.
def sourceNote (pack : String) : String :=
  if pack == "pi" then " (reconstructed BF16 adapter merge)" else ""

def greedySource (index : Array String) (pack : String) : IO (List Nat) := do
  let #[row] := index.filter (·.startsWith s!"{pack}/bf16.greedy\t248320\t")
    | throw <| IO.userError s!"Expected one source checkpoint reference for {pack}"
  let some ids := ((row.splitOn "\t").drop 2).mapM String.toNat?
    | throw <| IO.userError "Invalid source token"
  return ids

def compare (label : String) (old new : List Nat) (num den count addends : Nat)
    (o : Outputs) (source : Option (List Nat) := none) : IO Unit := do
  unless count > 0 && Work.timingCheck old new num den count addends && o.check count do
    throw <| IO.userError s!"Prediction or duration bound failed for {label}"
  let data := s!"⟨{o.reference}, {o.before}, {o.after}, {o.vocab}, {o.width}, {o.perVector}⟩"
  let args := s!"{old} {new} {num} {den} {count} {addends} {data}"
  let proof := "Timing.compareRuns (by decide) rfl rfl"
  match source with
  | none => emit label s!"Compared {args} := {proof}"
  | some xs =>
    unless xs.length == o.width && xs.all (· < o.vocab) do
      throw <| IO.userError s!"Invalid source IDs for {label}"
    let hits := Trace.matchCount o.reference xs
    emit s!"{label} checkpoint matches {hits}/{o.width}"
      s!"AgainstSource {args} {xs} {hits} := Timing.compareSource ({proof}) rfl rfl rfl"

def aggregate (label : String) (old new : List Nat) (num den : Nat) : IO Unit := do
  unless Rates.beats old new num den do throw <| IO.userError s!"Rate bound failed for {label}"
  emit label s!"Aggregate {old} {new} {num} {den} := Timing.group rfl"

end Timing
