import Std

/-!
Independent reductions can exchange pairs at each XOR step. This preserves
each component's expression tree even for rounded, non-associative addition.
A separate result cell is necessary when the next call can write partials
before the last warp has read the old total.
-/
namespace Reduction

variable {A B : Type}
abbrev Lanes (X : Type) := Fin 32 → X

def stage (add : A → A → A) (v : Lanes A) (off : Fin 32) : Lanes A :=
  fun i => add (v i) (v (i ^^^ off))

def pair (x : Lanes A) (y : Lanes B) : Lanes (A × B) := fun i => (x i, y i)

def both (add : A → A → A) (plus : B → B → B) (x y : A × B) : A × B :=
  (add x.1 y.1, plus x.2 y.2)

theorem projected (add : A → A → A) (plus : B → B → B)
    (xs : Lanes A) (ys : Lanes B) (offsets : List (Fin 32)) :
    offsets.foldl (stage (both add plus)) (pair xs ys) =
    pair (offsets.foldl (stage add) xs) (offsets.foldl (stage plus) ys) := by
  induction offsets generalizing xs ys with
  | nil => rfl
  | cons j rest ih =>
    exact ih (stage add xs j) (stage plus ys j)

def warp (add : A → A → A) (v : Lanes A) :=
  [16, 8, 4, 2, 1].foldl (stage add) v 0

theorem warp_exact (add : A → A → A) (plus : B → B → B) (x : Lanes A) (y : Lanes B) :
    warp (both add plus) (pair x y) = (warp add x, warp plus y) := by
  unfold warp
  rw [projected]
  rfl

def partials (add : A → A → A) (zero : A) (n : Nat) (x : Nat → Lanes A) : Lanes A :=
  fun w => if w.val < n then warp add (x w.val) else zero

def block (add : A → A → A) (zero : A) (n : Nat) (x : Nat → Lanes A) :=
  warp add (partials add zero n x)

-- n = 4 for GDN and n = 8 for MTP, Inkling AttnRes and paired RMS.
theorem paired_block (add : A → A → A) (plus : B → B → B) (z : A) (u : B)
    (n : Nat) (xs : Nat → Lanes A) (ys : Nat → Lanes B) :
    block (both add plus) (z,u) n (fun w => pair (xs w) (ys w)) =
    (block add z n xs, block plus u n ys) := by
  have h : partials (both add plus) (z,u) n (fun w => pair (xs w) (ys w)) =
      pair (partials add z n xs) (partials plus u n ys) := by
    funext i
    simp only [partials, pair]
    split
    · exact warp_exact add plus (xs i.val) (ys i.val)
    · rfl
  unfold block
  rw [h, warp_exact]

theorem xor_address (i offset : Fin 32) :
    (i ^^^ offset).val = (i.val ^^^ offset.val) := by
  show (i.val ^^^ offset.val) % 32 = _
  exact Nat.mod_eq_of_lt (Nat.xor_lt_two_pow (n := 5) i.isLt offset.isLt)

-- Warp w publishes once, through its lane zero. All 32 lanes participate.
theorem writer {warps t : Nat} (bound : t < 32 * warps) (lane : t % 32 = 0) :
    t / 32 < warps ∧ t = 32 * (t / 32) := by omega

def write (mem : Nat → A) (k : Nat) (x : A) := fun i => if i = k then x else mem i

def nextPartials (warps : Nat) (mem : Nat → A) (writes : List (Fin warps × A)) :=
  writes.foldl (fun m w => write m w.1.val w.2) mem

-- Model the window from the publication barrier through the next partials
-- barrier. Every reader observes the same total under any interleaving
-- of subsequent partial writes. No scheduling order for warps is assumed.
theorem result_stable (warps : Nat) (mem : Nat → A) (writes : List (Fin warps × A)) :
    nextPartials warps mem writes warps = mem warps := by
  unfold nextPartials
  induction writes generalizing mem with
  | nil => rfl
  | cons p rest ih =>
    rw [List.foldl_cons, ih]
    exact if_neg (Nat.ne_of_gt p.1.isLt)

theorem published (n : Nat) (mem : Nat → A) (total : A) (writes : List (Fin n × A)) :
    nextPartials n (write mem n total) writes n = total := by
  rw [result_stable]
  exact if_pos rfl

-- The original alias permits a fourfold smaller squared norm. With
-- four warps of unit values the partial sum is 32 and the total 128.
theorem alias_fails :
    let old := write (fun _ => (0 : Nat)) 0 128
    old 0 = 128 ∧ nextPartials 4 old [(0,32)] 0 = 32 := by decide

-- One barrier after writing partials, one after publishing the result.
theorem barriers (iterations : Nat) (h : iterations > 0) :
    2 * iterations < (2 + 2) * iterations := by omega

end Reduction
