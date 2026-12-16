import Algebra

/-!
Gated DeltaNet, for one value column of one head. A row contains the
normalized key and the scaled query. Its gates have already been computed.
The 64-row chunk kernels use the triangular formulation. Lists here are
newest first so the tail is the strictly earlier, causal part of a chunk.
-/
namespace Gated
open Algebra Algebra.Exact

structure Row (K R : Type) where
  k : K → R
  q : K → R
  v : R
  beta : R
  decay : R

variable {K R : Type} [Zero R] [OfNat R 1] [Add R] [Mul R] [Sub R] [Exact R]
variable (dims : List K) (initial : K → R)

-- One proposed delta per row. The normalized keys span the state update.
abbrev History (K R : Type) := List (Row K R × R)

def decay : History K R → R
  | [] => 1
  | (r, _)::xs => r.decay * decay xs

def update (s : K → R) (r : Row K R) (delta : R) (j : K) :=
  r.decay * s j + delta * r.k j

def replay : History K R → K → R
  | [] => initial
  | (r, d)::xs => update (replay xs) r d

-- Lower triangular score matrix times the deltas. For each key, the
-- coefficient includes precisely the decay gates after that key.
def attend (query : K → R) : History K R → R
  | [] => 0
  | (r, d)::xs => r.decay * attend query xs + d * dot dims query r.k

def queryChunk (q : K → R) (xs : History K R) :=
  decay xs * dot dims q initial + attend dims q xs

omit [Sub R] in
theorem projection (xs : History K R) (q : K → R) :
    dot dims q (replay initial xs) = queryChunk dims initial q xs := by
  induction xs with
  | nil =>
    simp only [replay, queryChunk, decay, attend, addZero, mulComm (1:R), mulOne]
  | cons head tail ih =>
    obtain ⟨r, d⟩ := head
    rw [replay]
    unfold update
    rw [dot_add, dot_scale, dot_scale, ih]
    simp only [queryChunk, decay, attend]
    rw [distrib, mulAssoc, addAssoc]

-- A triangular solution must satisfy these equations. For each row the
-- right hand side uses only strictly earlier rows and the initial state.
def solves : History K R → Prop
  | [] => True
  | (r, d)::xs =>
    solves xs ∧ d = r.beta * (r.v - r.decay * queryChunk dims initial r.k xs)

-- Existence by forward substitution, independent of the stateful scan.
def substitute : List (Row K R) → History K R
  | [] => []
  | r::rs =>
    let xs := substitute rs
    (r, r.beta * (r.v - r.decay * queryChunk dims initial r.k xs)) :: xs

omit [Exact R] in
theorem substitution (rs : List (Row K R)) :
    solves dims initial (substitute dims initial rs) ∧
    (substitute dims initial rs).map Prod.fst = rs := by
  induction rs with
  | nil => exact ⟨trivial, rfl⟩
  | cons r rs ih => exact ⟨⟨ih.1, rfl⟩, congrArg (r :: ·) ih.2⟩

-- Serial implementation, including the independently computed post-update
-- state and the output associated with each query.
def serial : List (Row K R) → (K → R) × List R
  | [] => (initial, [])
  | r::rs =>
    let (s, out) := serial rs
    let d := r.beta * (r.v - dot dims r.k (fun j => r.decay * s j))
    let next := update s r d
    (next, dot dims r.q next :: out)

def outputs : History K R → List R
  | [] => []
  | (r, d)::xs => queryChunk dims initial r.q ((r,d)::xs) :: outputs xs

-- Neither the initial state nor any chunk size (including the tail)
-- is fixed. Both the outputs and the state passed to the next chunk agree.
theorem chunk (xs : History K R) (ok : solves dims initial xs) :
    serial dims initial (xs.map Prod.fst) = (replay initial xs, outputs dims initial xs) := by
  induction xs with
  | nil => rfl
  | cons head tail ih =>
    obtain ⟨r, d⟩ := head
    rw [solves] at ok
    simp only [List.map_cons, serial, ih ok.1, dot_scale, projection, ← ok.2, outputs]
    rw [← projection]
    rfl

theorem substituted_chunk (rs : List (Row K R)) :
    let xs := substitute dims initial rs
    serial dims initial rs = (replay initial xs, outputs dims initial xs) := by
  obtain ⟨ok, rows⟩ := substitution dims initial rs
  have result := chunk dims initial _ ok
  rwa [rows] at result

omit [OfNat R 1] [Exact R] in
theorem two_chunks (recent earlier : List (Row K R)) :
    let prev := serial dims initial earlier
    let next := serial dims prev.1 recent
    serial dims initial (recent ++ earlier) = (next.1, next.2 ++ prev.2) := by
  dsimp only
  induction recent with
  | nil => simp [serial]
  | cons r rs ih => simp only [List.cons_append, serial, ih]

omit [Exact R] in
theorem unique (a b : History K R) (ha : solves dims initial a) (hb : solves dims initial b)
    (same : a.map Prod.fst = b.map Prod.fst) : a = b := by
  induction a generalizing b with
  | nil => cases b <;> simp_all
  | cons h t ih =>
    obtain ⟨r, d⟩ := h
    cases b with
    | nil => simp at same
    | cons b bs =>
      obtain ⟨s, e⟩ := b
      simp only [List.map_cons, List.cons.injEq] at same
      rw [solves] at ha hb
      rw [ih bs ha.1 hb.1 same.2, ha.2, hb.2, same.1, ih bs ha.1 hb.1 same.2]

end Gated
