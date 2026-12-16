import Algebra

/-!
One output coordinate of split and online attention. Reuse the same
proof with value 1 for the partition function. The law on w is
exp(x - p) * exp(p - q) = exp(x - q) in exact arithmetic. In particular
the partial and global shifts may be local and global score maxima.
The CUDA branches which skip empty splits contribute zero and never
need to evaluate exp(-∞ - -∞). Floating point reassociation is separate.
-/
namespace Online
open Algebra Algebra.Exact

variable {R I S : Type} [Zero R] [OfNat R 1] [Add R] [Mul R] [Exact R]
variable (w : S → S → R) (score : I → S) (v : I → R)
variable (shift : ∀ x p q, w x p * w p q = w x q)

def total (atPeak : S) (ids : List I) : R :=
  dot ids (fun i => w (score i) atPeak) v

theorem append (p : S) (a b : List I) :
    total w score v p (a ++ b) = total w score v p a + total w score v p b := by
  unfold total
  induction a with
  | nil => exact (by rw [addComm, show dot [] _ v = (0:R) from rfl, addZero]; rfl)
  | cons i a ih => rw [List.cons_append, dot_cons, dot_cons, ih, addAssoc]

include shift in
theorem adjust (a : List I) (p q : S) :
    w p q * total w score v p a = total w score v q a := by
  unfold total
  induction a with
  | nil => exact mulZero _
  | cons i a ih =>
    rw [dot_cons, dot_cons, distrib, ih, ← mulAssoc, mulComm (w p q), shift]

include shift in
theorem online (a b : List I) (p r q : S) :
    w p q * total w score v p a + w r q * total w score v r b =
      total w score v q (a ++ b) := by
  rw [append, adjust w score v shift, adjust w score v shift]

def partialSum (p : List I → S) (q : S) : List I → R
  | [] => 0
  | i::xs => w (p (i::xs)) q * total w score v (p (i::xs)) (i::xs)

def merge (p : List I → S) (q : S) (chunks : List (List I)) : R :=
  (chunks.map (partialSum w score v p q)).sum

include shift in
theorem split (p : List I → S) (q : S) (chunks : List (List I)) :
    merge w score v p q chunks = total w score v q chunks.flatten := by
  induction chunks with
  | nil => rfl
  | cons a rest ih =>
    unfold merge at *
    rw [List.map_cons, List.sum_cons, ih, List.flatten_cons, append]
    cases a with
    | nil => rfl
    | cons i a => rw [partialSum, adjust w score v shift]

theorem permute {a b : List I} (q : S) (h : a.Perm b) :
    total w score v q a = total w score v q b := by
  unfold total
  induction h with
  | nil => rfl
  | cons i _ ih => rw [dot_cons, dot_cons, ih]
  | swap x y l => rw [dot_cons, dot_cons, dot_cons, dot_cons, ← addAssoc, addComm (_ * _), addAssoc]
  | trans _ _ ih jk => exact ih.trans jk

-- Any masked selection with the same multiplicities is allowed. The
-- finalizer may guard a zero denominator and use a fixed output gate.
include shift in
theorem output (p : List I → S) (q : S) (chunks : List (List I))
    (ids : List I) (cover : chunks.flatten.Perm ids) (finish : R → R → R) :
    finish (merge w score v p q chunks) (merge w score (fun _ => 1) p q chunks) =
    finish (total w score v q ids) (total w score (fun _ => 1) q ids) := by
  rw [split w score v shift, split w score _ shift,
      permute w score v q cover, permute w score _ q cover]

-- Stronger when each channel still sees the same ascending split order.
-- Pulling each channel out to a separate thread preserves even a rounded
-- FMA, provided the split inputs and the per-lane operation are unchanged.
omit [Zero R] [OfNat R 1] [Add R] [Mul R] [Exact R] in
theorem per_channel {C : Type} (acc : C → R) (step : R → I → C → R)
    (order : List I) (lane : C) :
    order.foldl (fun a i c => step (a c) i c) acc lane =
    order.foldl (fun x i => step x i lane) (acc lane) := by
  induction order generalizing acc with
  | nil => rfl
  | cons i order ih =>
    rw [List.foldl_cons, List.foldl_cons, ih]

end Online
