import Speculative

/-!
The Qwen4 sampled verifier fetches candidate lists for every row at once.
The host draws only for the used prefix. Model the mask as a feature of
the causal state S and the target random generator as R. Candidate
construction cannot draw from R. A draw may leave R unchanged.
-/
namespace Graph
open Speculative

variable {T S C R : Type} [DecidableEq T]

def mark (m : T → Bool) (t : T) (i : T) := if t = i then true else m i

theorem mask (m : T → Bool) (drafts : List T) (i : T) :
    drafts.foldl mark m i = (m i || decide (i ∈ drafts)) := by
  induction drafts generalizing m with
  | nil => simp
  | cons d ds ih =>
    rw [List.foldl_cons, ih]
    by_cases eq : d = i
    · simp [eq, mark]
    · simp [mark, eq, Ne.symm eq]

theorem used_mask (stop : T → Bool) (p : T) (ds ps : List T) (m : T → Bool)
    (j : Nat) (h : j ≤ (scan stop p ds ps).accepted.length) :
    (ds.take j).foldl mark m = ((scan stop p ds ps).accepted.take j).foldl mark m := by
  obtain ⟨rest, eq⟩ := accepted_prefix stop p ds ps
  exact congrArg (fun xs => xs.foldl mark m)
    ((congrArg (List.take j) eq.symm).trans (List.take_append_of_le_length h))

variable (candidates : S → C) (push : S → T → S) (draw : C → R → T × R)
    (stop : T → Bool)

def predict (s : S × R) : T := (draw (candidates s.1) s.2).1

def advance (s : S × R) (d : T) := (push s.1 d, (draw (candidates s.1) s.2).2)

def fetch (s : S) : List T → List C
  | [] => []
  | d :: ds => candidates (push s d) :: fetch (push s d) ds

def consume (c : C) (r : R) : List T → List C → Block T × R
  | d :: ds, next :: cs =>
    let (t,r') := draw c r
    if stop t || t != d then (⟨[], t⟩, r')
    else
      let (b,last) := consume next r' ds cs
      (b.push d, last)
  | _, _ => (⟨[], (draw c r).1⟩, (draw c r).2)

-- The right side permits arbitrary hypothetical RNG draws in unused
-- rows. Only the committed decisions can contribute to the final RNG.
theorem consumed (s : S) (r : R) (ds : List T) :
    consume draw stop (candidates s) r ds (fetch candidates push s ds) =
      let step := advance candidates push draw
      let b := verify (predict candidates draw) step stop (s,r) ds
      (b, (commit step (s,r) b).2) := by
  induction ds generalizing s r with
  | nil => rfl
  | cons d ds ih =>
    simp only [fetch, rows, consume, verify, scan, predict, advance, commit, Block.push] at *
    split
    · rfl
    · rw [ih]
      rfl

-- With one parameter store per request, an active slot executes exactly
-- its subsequence of launches. Multiple inactive graph replays are no-ops.
variable {P : Type}
def launch (step : P → S → S) (state : S) : Option P → S
  | some p => step p state
  | none => state

theorem masked (step : P → S → S) (s : S) (events : List (Option P)) :
    events.foldl (launch step) s =
      (events.filterMap id).foldl (fun state p => step p state) s := by
  induction events generalizing s with
  | nil => rfl
  | cons x xs ih => cases x <;> simp [launch, ih]

theorem stale_parameter :
    [some 1, none, some 8].foldl (launch (fun p _ => p)) (0 : Nat) ≠
    [some 1, none, some 8].foldl (launch (fun (_ : Nat) _ => 1)) (0 : Nat) := by decide

end Graph
