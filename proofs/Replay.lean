import Speculative
import Trace

/-!
A forced sequence only tests prefixes on that path. This module connects
an exact choice on each *reachable* prefix to the output of generation.
The state may include a KV representation, penalties, RNG and draft state.
Neither the test nor the theorem infers prefix coverage from a sample.
-/
namespace Replay

open Speculative

variable {T S U : Type}
variable (pick : S → T) (advance : S → T → S)

-- Each choice uses the previous supplied tokens, up to but excluding
-- the current input. The input here is a list of proposed outputs.
def forced (s : S) : List T → List T
  | [] => []
  | t :: ts => pick s :: forced (advance s t) ts

def free (s : S) (n : Nat) :=
  (serial pick advance (fun _ => false) s n).1

theorem feedback (s : S) (ts : List T) :
    forced pick advance s ts = ts ↔ free pick advance s ts.length = ts := by
  induction ts generalizing s with
  | nil => simp [forced, free, serial]
  | cons t ts ih =>
    simp only [forced, free, List.length_cons, serial, Bool.false_eq_true, if_false,
               prepend, List.cons_append, List.nil_append, List.cons.injEq]
    by_cases h : pick s = t
    · rw [h]
      simpa [free] using ih (advance s t)
    · simp [h]

-- When the first n choices match, the next measured choice is the next
-- freely generated choice. The argument gives no such result for n+2.
theorem through_next (s : S) (ts : List T) (t candidate : T)
    (observed : forced pick advance s (ts ++ [t]) = ts ++ [candidate]) :
    free pick advance s (ts.length + 1) = ts ++ [candidate] := by
  have replace : ∀ (qs : List T) (state : S),
      forced pick advance state (qs ++ [candidate]) = forced pick advance state (qs ++ [t]) := by
    intro qs
    induction qs with
    | nil => simp [forced]
    | cons q qs ih => intro state; simp [forced, ih]
  simpa using (feedback pick advance s (ts ++ [candidate])).mp ((replace ts s).trans observed)

-- Matching all predictions under a fixed, unrelated teacher sequence
-- need not give even two matching choices when the models run freely.
theorem off_path :
    let a := fun _ : Bool => true
    let b := fun x : Bool => !x
    let step := fun _ t : Bool => t
    forced a step false [false, false] = forced b step false [false, false] ∧
    free a step false 2 ≠ free b step false 2 := by decide

-- Pass from a reference state to a different implementation. It suffices
-- to preserve the relation on the step actually taken, including a stop.
variable (other : U → T) (push : U → T → U) (stop : T → Bool)
variable (R : S → U → Prop)

def aligned (a : List T × S) (b : List T × U) : Prop :=
  a.1 = b.1 ∧ R a.2 b.2

theorem serial_preserved
    (agree : ∀ s u, R s u → pick s = other u)
    (step : ∀ s u, R s u → R (advance s (pick s)) (push u (pick s)))
    (s : S) (u : U) (init : R s u) (n : Nat) :
    aligned R (serial pick advance stop s n) (serial other push stop u n) := by
  induction n generalizing s u with
  | zero => exact ⟨rfl, init⟩
  | succ n ih =>
    have next := step s u init
    rw [serial, serial, ← agree s u init]
    split
    · exact ⟨rfl, next⟩
    · obtain ⟨out, states⟩ := ih _ _ next
      exact ⟨congrArg ([pick s] ++ ·) out, states⟩

-- No assumption about the quality of the drafter. The causal rows and
-- commit convention are those of Speculative.batched.
theorem accelerated [DecidableEq T] (propose : U → Nat → List T)
    (agree : ∀ s u, R s u → pick s = other u)
    (step : ∀ s u, R s u → R (advance s (pick s)) (push u (pick s)))
    (s : S) (u : U) (init : R s u) (n fuel : Nat) (enough : n ≤ fuel) :
    aligned R (serial pick advance stop s n)
      (batched other push stop propose fuel n u) := by
  rw [decode_exact _ _ _ _ _ _ _ enough]
  exact serial_preserved pick advance other push stop R agree step s u init n

-- Discharge the agreement condition even with shifted scores. Only the
-- range of score changes matters. Units are exact multiples of 2^-149.
theorem scores {a b : ByteArray} {x y runner width : Nat} {lo hi : Int}
    (source : Trace.strict a width x runner) (candidate : Trace.check b width y)
    (bounds : ∀ j, j < width →
      lo ≤ Trace.score b j - Trace.score a j ∧ Trace.score b j - Trace.score a j ≤ hi)
    (margin : hi - lo < Trace.score a x - Trace.score a runner) : x = y := by
  obtain ⟨best, _, _, _, others, _⟩ := Trace.strict_sound source
  have chosen := (Trace.checked _ _ _ candidate).2.2
  by_cases ne : x = y
  · exact ne
  have := others y chosen.1 (Ne.symm ne)
  have := chosen.2 x best.1
  have := bounds x best.1
  have := bounds y chosen.1
  omega

end Replay
