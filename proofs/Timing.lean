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

-- These vectors have at most twelve readings. Structural insertion sort
-- lets the kernel reduce the closed examples without a native evaluator.
private def insertNs (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertNs x ys

private theorem insert_perm (x : Nat) (xs : List Nat) :
    (insertNs x xs).Perm (x :: xs) := by
  induction xs with
  | nil => exact .refl _
  | cons y ys ih =>
    simp only [insertNs]
    split
    · exact .refl _
    · exact (ih.cons y).trans (.swap _ _ _)

private theorem insert_sorted (x : Nat) (xs : List Nat) (h : xs.Pairwise (· ≤ ·)) :
    (insertNs x xs).Pairwise (· ≤ ·) := by
  induction xs with
  | nil => simp [insertNs]
  | cons y ys ih =>
    obtain ⟨small, tail⟩ := List.pairwise_cons.mp h
    simp only [insertNs]
    split
    · rename_i le
      refine List.pairwise_cons.mpr ⟨?_, h⟩
      intro z hz
      rcases List.mem_cons.mp hz with rfl | hz
      · exact le
      · exact Nat.le_trans le (small z hz)
    · refine List.pairwise_cons.mpr ⟨?_, ih tail⟩
      intro z hz
      rcases List.mem_cons.mp ((insert_perm x ys).mem_iff.mp hz) with rfl | hz
      · omega
      · exact small z hz

def sortedNs (xs : List Nat) := xs.foldr insertNs []

theorem sortedNs_spec (xs : List Nat) :
    (sortedNs xs).Perm xs ∧ (sortedNs xs).Pairwise (· ≤ ·) := by
  induction xs with
  | nil => exact ⟨.refl _, .nil⟩
  | cons x xs ih =>
    exact ⟨(insert_perm x (sortedNs xs)).trans (ih.1.cons x), insert_sorted x _ ih.2⟩

-- Twice the median keeps both middle observations for an even sample.
-- Rates use the median duration of equal-work trials. They are rounded
-- only for display, never used to compute the ratio or the extrema.
def twiceMedian (xs : List Nat) : Nat :=
  let sorted := sortedNs xs
  sorted[(xs.length-1)/2]?.getD 0 + sorted[xs.length/2]?.getD 0

def rounded (n d : Nat) : Nat := (2*n + d) / (2*d)

abbrev MedianRates (a b : List Nat) (work before after ratio : Nat) : Prop :=
  a.length = b.length ∧ 0 < work ∧ 0 < twiceMedian a ∧ 0 < twiceMedian b ∧
  before = rounded (200 * work * 10^9) (twiceMedian a) ∧
  after = rounded (200 * work * 10^9) (twiceMedian b) ∧
  ratio = rounded (1000 * twiceMedian a) (twiceMedian b)

theorem nearest {n d : Nat} (h : 0 < d) :
    2 * rounded n d * d ≤ 2*n + d ∧ 2*n < 2 * rounded n d * d + d := by
  have a := Nat.div_mul_le_self (2*n+d) (2*d)
  have b := Nat.mod_lt (2*n+d) (by omega : 0 < 2*d)
  have c := Nat.mod_add_div (2*n+d) (2*d)
  rw [Nat.mul_comm (2*d)] at c
  rw [Nat.mul_comm 2 (rounded _ _), Nat.mul_assoc]
  unfold rounded
  omega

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

-- Outward rounding in thousandths. Strict bounds must also cover the
-- case where an attainable ratio is exactly a multiple of 1/1000.
def extrema (old new : List Nat) (addends : Nat) : IO (Nat × Nat) := do
  let some smallA := old.min? | throw <| IO.userError "No baseline trials"
  let some bigA := old.max? | throw <| IO.userError "No baseline trials"
  let some smallB := new.min? | throw <| IO.userError "No candidate trials"
  let some bigB := new.max? | throw <| IO.userError "No candidate trials"
  unless 2*smallA > addends && 2*smallB > addends do throw <| IO.userError "Bad clock bounds"
  return (((2*smallA-addends)*1000-1)/(2*bigB+addends),
          ((2*bigA+addends)*1000)/(2*smallB-addends)+1)

def medians (label : String) (old new : List Nat) (work : Nat) : IO Unit := do
  let a := twiceMedian old
  let b := twiceMedian new
  unless old.length == new.length && work > 0 && a > 0 && b > 0 do
    throw <| IO.userError "Missing duration or work"
  let x := rounded (200 * work * 10^9) a
  let y := rounded (200 * work * 10^9) b
  let r := rounded (1000 * a) b
  emit label s!"MedianRates {old} {new} {work} {x} {y} {r} := by decide"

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
