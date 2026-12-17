import Speculative

/-!
Qwen4 suffix cooldown and adaptive draft depth use feedback from the last
verification. Equal token histories need not imply equal proposal state.
Keep that state separate from the target, which can include its sampling
state. Account for real invocations even when a controller skips drafting.
-/
namespace Adaptive
open Speculative

structure Policy (S T C : Type) where
  propose : C → S → Nat → List T
  observe : C → List T → Block T → C

structure Result (S T : Type) where
  target : List T × S
  calls : Nat
  saved : Nat

variable {S T C : Type} [DecidableEq T]
variable (predict : S → T) (advance : S → T → S) (stop : T → Bool)
variable (p : Policy S T C)

def run : Nat → Nat → S → C → Result S T
  | 0, _, s, _ | _, 0, s, _ => ⟨([], s), 0, 0⟩
  | fuel+1, n+1, s, c =>
    let ds := (p.propose c s (n+1)).take n
    let b := verify predict advance stop s ds
    let next := commit advance s b
    if stop b.pending then ⟨(b.output, next), 1, b.accepted.length⟩
    else
      let rest := run fuel (n-b.accepted.length) next (p.observe c ds b)
      ⟨prepend b.output rest.target, rest.calls+1, rest.saved+b.accepted.length⟩

theorem correct (fuel budget : Nat) (s : S) (c : C) (h : budget ≤ fuel) :
    let r := run predict advance stop p fuel budget s c
    r.target = serial predict advance stop s budget ∧
      r.target.1.length = r.calls + r.saved := by
  induction fuel generalizing budget s c with
  | zero =>
    have : budget = 0 := by omega
    simp [this, run, serial]
  | succ fuel ih =>
    cases budget with
    | zero => simp [run, serial]
    | succ n =>
      let ds := (p.propose c s (n+1)).take n
      let b := verify predict advance stop s ds
      have le : b.accepted.length ≤ n :=
        Nat.le_trans (accepted_prefix stop (predict s) ds (rows predict advance s ds)).length_le
          (List.length_take_le _ _)
      have step := block_exact predict advance stop s ds (n - b.accepted.length)
      change serial predict advance stop s (n - b.accepted.length + b.accepted.length + 1) =
          _ at step
      rw [Nat.sub_add_cancel le] at step
      obtain ⟨eq, len⟩ := ih (n - b.accepted.length) (commit advance s b)
        (p.observe c ds b) (by omega)
      dsimp only [b, ds] at step len
      dsimp only
      rw [run, step]
      split
      · simp [Block.output, Nat.add_comm]
      · refine ⟨congrArg (prepend b.output) eq, ?_⟩
        simp only [prepend, List.length_append, Block.output, List.length_singleton, len]
        omega

-- The policies can have different internal representations, start states,
-- acceptance rates and invocation counts. Only the target result is shared.
theorem replace {D : Type} (q : Policy S T D) (n : Nat) (s : S) (c : C) (d : D) :
    (run predict advance stop p n n s c).target =
      (run predict advance stop q n n s d).target :=
  (correct predict advance stop p n n s c (Nat.le_refl n)).1.trans
    (correct predict advance stop q n n s d (Nat.le_refl n)).1.symm

-- External suffix proposals in http_server.cpp. A miss or one match
-- pauses verification for eight serial steps. No draft means a plain step.
def suffix (find : S → Nat → List T) : Policy S T Nat where
  propose cooldown s remaining :=
    if cooldown = 0 then find s (min 7 (remaining-1)) else []
  observe cooldown ds b :=
    if ds.isEmpty then cooldown-1 else if b.output.length < 3 then 8 else 0

theorem cooldown (find : S → Nat → List T) (s : S) (r c : Nat) (b : Block T) :
    (suffix find).propose (c+1) s r = [] ∧ (suffix find).observe (c+1) [] b = c := by
  simp [suffix]

theorem retry (find : S → Nat → List T) (d : T) (ds : List T) (b : Block T) :
    (suffix find).observe 0 (d :: ds) b = if b.accepted.length < 2 then 8 else 0 := by
  simp [suffix, Block.output, show b.accepted.length + 1 < 3 ↔ b.accepted.length < 2 by omega]

end Adaptive
