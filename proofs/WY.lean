import Gated

/-!
Exact arithmetic for gdn_chunk_prep_wy_kernel and gdn_chunk_recurrence_out_kernel
in qwen and qwen4. One head and one value column suffice. Rows are indexed in
time order starting at zero. The Gated history records the most recent first.

The inversion loop reads each row before overwriting its lower entries.
The model assumes both warp barriers work. Each step reads the previous
matrix and publishes all the new entries together.

`correct` relates both products, the outputs and the final state to Gated.serial
for given normalized keys, scaled queries, values and gates. `scan_factors`
connects the decay gates to the two 32-lane scans under the exponential law.
GPU execution, BF16 conversion, MMA rounding and the accuracy of normalization
and exponential evaluation are outside these results.
-/
namespace WY
open Algebra Algebra.Exact

-- Exact subtraction, in addition to the commutative arithmetic of Algebra.
class Difference (R : Type) [Add R] [Sub R] : Prop where
  restore (a b : R) : a - b + b = a

instance : Difference Int where
  restore := Int.sub_add_cancel

open Difference
variable {R K : Type}

section Linear
variable [Zero R] [OfNat R 1] [Add R] [Mul R] [Exact R]

theorem zero_add (x : R) : 0 + x = x := by rw [addComm, addZero]
theorem one_mul (x : R) : 1 * x = x := by rw [mulComm, mulOne]

omit [OfNat R 1] [Exact R] in
theorem congr_dot {is : List K} {x y u v : K → R}
    (hx : ∀ i ∈ is, x i = u i) (hy : ∀ i ∈ is, y i = v i) :
    dot is x y = dot is u v := by
  unfold dot
  congr 1
  apply List.map_congr_left
  intro i hi
  rw [hx i hi, hy i hi]

theorem flip_dot (is : List K) (x y : K → R) : dot is x y = dot is y x := by
  unfold dot
  simp only [mulComm (x _) (y _)]

theorem join_dot (as bs : List K) (x y : K → R) :
    dot (as ++ bs) x y = dot as x y + dot bs x y := by
  induction as with
  | nil => exact (zero_add _).symm
  | cons i as ih => rw [List.cons_append, dot_cons, ih, dot_cons, addAssoc]

theorem next_dot (n : Nat) (x y : Nat → R) :
    dot (List.range (n+1)) x y = dot (List.range n) x y + x n * y n := by
  rw [List.range_succ, join_dot, dot_cons]
  change _ + (_ + (0:R)) = _
  rw [addZero]

variable [Sub R] [Difference R]

theorem eq_sub {a b c : R} (e : a + c = b) : a = b - c := by
  have cancel (x : R) : x + c + (0 - c) = x := by
    rw [addAssoc, addComm c, restore, addZero]
  rw [← cancel a, e]
  exact (congrArg (· + (0 - c)) (restore b c).symm).trans (cancel _)

theorem mul_sub (a b c : R) : a * (b - c) = a*b - a*c := by
  apply eq_sub
  rw [← distrib, restore]

theorem sub_sub (a b c : R) : a - b - c = a - (b + c) := by
  apply eq_sub
  rw [addComm b, ← addAssoc, restore, restore]

theorem dot_sub (is : List K) (x y z : K → R) :
    dot is x (fun i => y i - z i) = dot is x y - dot is x z := by
  apply eq_sub
  rw [← dot_add]
  simp only [restore]

-- The two columns per lane cover [0,i) exactly once for every active
-- row, including the last row of a full chunk.
def column (lane : Fin 32) (upper : Bool) := lane.val + if upper then 32 else 0

theorem coverage {j i : Nat} (hj : j < i) (hi : i ≤ 64) :
    ∃ l : Fin 32, ∃ b : Bool, column l b = j := by
  by_cases h : j < 32
  · exact ⟨⟨j, h⟩, false, rfl⟩
  · exact ⟨⟨j - 32, by omega⟩, true, Nat.sub_add_cancel (by omega)⟩

theorem ownership {l r : Fin 32} {b c : Bool} (h : column l b = column r c) :
    l = r ∧ b = c := by
  cases b <;> cases c <;> simp [column] at h ⊢ <;> omega

abbrev Matrix (R : Type) := Nat → Nat → R

def identity (i j : Nat) : R := if i = j then 1 else 0

-- Only the strict lower entries of m are read. After n rows have
-- been processed, every still untouched row belongs to I + M.
def seed (m : Matrix R) (i j : Nat) : R := if j < i then m i j else identity i j

-- Step 6 subtracts T[i,r] * T[r,j] for r = j, ..., i-1. At this
-- point row i still contains its original Gram coefficients.
def cell (t : Matrix R) (i j : Nat) : R :=
  (List.range' j (i-j)).foldl (fun acc r => acc - t i r * t r j) 0

-- Updating row zero is a no-op, so the CUDA loop starts at one.
def invert (m : Matrix R) : Nat → Matrix R
  | 0 => seed m
  | n+1 =>
    let old := invert m n
    fun i j => if i = n ∧ j < n then cell old n j else old i j

section Shape
omit [Add R] [Exact R] [Difference R]

theorem untouched (m : Matrix R) {n i : Nat} (h : n ≤ i) (j : Nat) :
    invert m n i j = seed m i j := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [invert]; rw [if_neg (by omega), ih (by omega)]

theorem upper (m : Matrix R) (n : Nat) {i j : Nat} (h : i ≤ j) :
    invert m n i j = identity i j := by
  induction n with
  | zero => exact if_neg (by omega)
  | succ n ih => simp only [invert]; rw [if_neg (by omega), ih]

theorem saved (m : Matrix R) {n i : Nat} (h : i < n) (j : Nat) :
    invert m (n+1) i j = invert m n i j := by
  simp only [invert]; rw [if_neg (by omega)]

end Shape

theorem accumulate (rs : List Nat) (x y : Nat → R) (a : R) :
    rs.foldl (fun acc r => acc - x r * y r) a + dot rs x y = a := by
  induction rs generalizing a with
  | nil => exact addZero _
  | cons r rs ih =>
    rw [List.foldl_cons, dot_cons, addComm (x r * y r), ← addAssoc, ih, restore]

-- A column j starts its inner loop at r = j. Every earlier entry
-- vanishes because the previously inverted rows are lower triangular.
theorem row_step (m : Matrix R) (i j : Nat) :
    invert m (i+1) i j + dot (List.range i) (m i) (fun r => invert m i r j) = identity i j := by
  let t := invert m i
  have blank (k : Nat) (h : k ≤ j) : dot (List.range k) (m i) (fun r => t r j) = 0 := by
    refine (congr_dot (u := m i) (v := fun _ => 0) (fun _ _ => rfl) ?_).trans (dot_zero _ _)
    intro r hr
    rw [List.mem_range] at hr
    rw [show t r j = identity r j from upper m _ (by omega), identity, if_neg (by omega)]
  by_cases low : j < i
  · have split : List.range i = List.range j ++ List.range' j (i - j) := by
      simpa [List.range_eq_range', Nat.add_sub_of_le (Nat.le_of_lt low)] using
        (List.range'_append_1 (s := 0) (m := j) (n := i-j)).symm
    have same : dot (List.range' j (i-j)) (m i) (fun r => t r j) =
        dot (List.range' j (i-j)) (t i) (fun r => t r j) := by
      apply congr_dot _ (fun _ _ => rfl)
      intro r hr
      rw [List.mem_range'_1] at hr
      rw [show t i r = seed m i r from untouched m (Nat.le_refl _) r, seed, if_pos (by omega)]
    have entry : invert m (i+1) i j = cell t i j := by simp [invert, low, t]
    rw [entry, split, join_dot, blank j (by omega), zero_add, same, identity, if_neg (by omega)]
    exact accumulate _ _ _ 0
  · rw [upper m _ (by omega), blank i (by omega), addZero]

-- (I + M) T = I, one entry at a time. T is the actual result of
-- repeated row overwrites. Later writes do not revisit earlier rows.
theorem inverse (m : Matrix R) {n i : Nat} (hi : i < n) (j : Nat) :
    invert m n i j + dot (List.range i) (m i) (fun r => invert m n r j) = identity i j := by
  induction n with
  | zero => omega
  | succ n ih =>
    have prev : dot (List.range i) (m i) (fun r => invert m (n+1) r j) =
        dot (List.range i) (m i) (fun r => invert m n r j) := by
      apply congr_dot (fun _ _ => rfl)
      intro r hr
      rw [List.mem_range] at hr
      exact saved m (by omega) _
    rw [prev]
    by_cases e : i = n
    · subst n; exact row_step _ _ _
    · rw [saved m (by omega), ih (by omega)]

omit [Sub R] [Difference R] in
theorem pick (n i : Nat) (b : Nat → R) :
    dot (List.range n) b (identity i) = if i < n then b i else 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [next_dot, ih]
    rcases Nat.lt_trichotomy i n with h|h|h
    · rw [if_pos h, identity, if_neg (by omega), if_pos (by omega), mulZero, addZero]
    · subst n
      simp [identity, mulOne, zero_add]
    · rw [identity, if_neg (by omega), if_neg (by omega), if_neg (by omega), mulZero, addZero]

def product (n : Nat) (t : Matrix R) (b : Nat → R) (i : Nat) := dot (List.range n) (t i) b

-- Multiplication by T solves the triangular system for every right
-- hand side b. The inversion loop has no access to b.
theorem solve (m : Matrix R) (b : Nat → R) {n i : Nat} (hi : i < n) :
    let u := product n (invert m n) b
    u i + dot (List.range i) (m i) u = b i := by
  let t := invert m n
  have h : product n t b = fun r => dot (List.range n) b (t r) := by
    funext r
    exact flip_dot _ _ _
  dsimp only
  rw [h, interchange (List.range i) (List.range n) (m i) b (fun j r => t r j), ← dot_add]
  have e : (fun j => t i j + dot (List.range i) (m i) (fun r => t r j)) = identity i :=
    funext (inverse m hi)
  rw [e, pick, if_pos hi]

-- The other direction, T ((I + M) x) = x on the active rows.
theorem recover (m : Matrix R) (x : Nat → R) {n i : Nat} (hi : i < n) :
    product n (invert m n) (fun r => x r + dot (List.range r) (m r) x) i = x i := by
  let b := fun r => x r + dot (List.range r) (m r) x
  induction i using Nat.strongRecOn with
  | ind i ih =>
    have e := solve m b hi
    dsimp only at e
    have prior : dot (List.range i) (m i) (product n (invert m n) b) =
        dot (List.range i) (m i) x := by
      apply congr_dot (fun _ _ => rfl)
      intro j hj
      rw [List.mem_range] at hj
      exact ih j hj (by omega)
    rw [prior] at e
    exact (eq_sub e).trans (eq_sub rfl).symm

-- Keep the contraction width w independent of the active length n.
-- Both kernels use w = 64 and may have a shorter last chunk.
def pad (n : Nat) (x : Nat → R) (j : Nat) := if j < n then x j else 0

section ExactSums
omit [Sub R] [Difference R]

theorem padded_dot {n w : Nat} (h : n ≤ w) (x y : Nat → R) :
    dot (List.range w) x (pad n y) = dot (List.range n) x y := by
  induction h with
  | refl => exact congr_dot (fun _ _ => rfl) (fun _ hj => if_pos (List.mem_range.mp hj))
  | @step w hw ih =>
    have hz : pad n y w = 0 := if_neg (Nat.not_lt_of_ge hw)
    rw [next_dot, hz, mulZero, addZero, ih]

theorem padded_product {n w : Nat} (h : n ≤ w) (t : Matrix R) (b : Nat → R) :
    product w t (pad n b) = product n t b :=
  funext (fun i => padded_dot h (t i) b)

theorem columns (n : Nat) (t : Matrix R) (i : Nat) (dims : List K)
    (x : Nat → K → R) (s : K → R) :
    dot dims (fun k => product n t (fun j => x j k) i) s =
      product n t (fun j => dot dims (x j) s) i := by
  unfold product
  rw [flip_dot, interchange dims (List.range n) s (t i) x]
  exact congr_dot (fun _ _ => rfl) (fun _ _ => flip_dot _ _ _)

end ExactSums

end Linear

variable (row : Nat → Gated.Row K R)

-- Gated stores rows in reverse time order. The deltas u can be
-- arbitrary here. The proof that WY computes the right u comes later.
def recent {A : Type} (f : Nat → A) : Nat → List A
  | 0 => []
  | n+1 => f n :: recent f n

def history (u : Nat → R) := recent (fun i => (row i, u i))

theorem inputs (u : Nat → R) (n : Nat) :
    (history row u n).map Prod.fst = recent row n := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (row n :: ·) ih

variable [OfNat R 1] [Mul R]

-- Multiplicative decay from time a up to (but excluding) time n.
-- gates 0 (i+1) is exp(G[i]), gates (j+1) (i+1) is exp(G[i] - G[j]).
def gates (a : Nat) : Nat → R
  | 0 => 1
  | n+1 => if a ≤ n then (row n).decay * gates a n else 1

theorem gate_step {a n : Nat} (h : a ≤ n) :
    gates row a (n+1) = (row n).decay * gates row a n := by rw [gates, if_pos h]

theorem gate_empty (n : Nat) : gates row n n = 1 := by
  cases n with
  | zero => rfl
  | succ n => rw [gates, if_neg (by omega)]

theorem decay (u : Nat → R) (n : Nat) :
    Gated.decay (history row u n) = gates row 0 n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change (row n).decay * Gated.decay (history row u n) = _
    rw [ih, gate_step row (Nat.zero_le n)]

variable [Zero R] [Add R] [Exact R]

section Scan
variable [Sub R] [Difference R]

def scan (g : Nat → R) : Nat → R
  | 0 => 0
  | n+1 => g n + scan g n

-- Step 2 of the prep kernel scans two half tiles independently with
-- shuffle offsets 1, 2, 4, 8, 16, then broadcasts the first half's sum.
def shuffle (x : Nat → R) (d i : Nat) :=
  if d ≤ i then x i + x (i-d) else x i

def warp (g : Nat → R) (base : Nat) :=
  let x := fun i => g (base + i)
  shuffle (shuffle (shuffle (shuffle (shuffle x 1) 2) 4) 8) 16

def inclusive (g : Nat → R) (i : Nat) :=
  if i < 32 then warp g 0 i else warp g 32 (i-32) + warp g 0 31

def window (g : Nat → R) (base d i : Nat) :=
  scan g (base+i+1) - scan g (base+(i+1-d))

theorem start (g : Nat → R) (base : Nat) :
    (fun i => g (base+i)) = window g base 1 := by
  funext i
  unfold window
  rw [scan, Nat.add_sub_cancel]
  exact eq_sub rfl

theorem double (g : Nat → R) (base d : Nat) :
    shuffle (window g base d) d = window g base (d+d) := by
  funext i
  unfold shuffle window
  split
  · rw [show base+(i-d)+1 = base+(i+1-d) by omega,
        show base+(i-d+1-d) = base+(i+1-(d+d)) by omega]
    apply eq_sub
    rw [addAssoc, restore, restore]
  · rw [show i+1-d = 0 by omega, show i+1-(d+d) = 0 by omega]

theorem warp_sum (g : Nat → R) (base : Nat) {i : Nat} (hi : i < 32) :
    warp g base i = scan g (base+i+1) - scan g base := by
  unfold warp
  rw [start g base, double, double, double, double, double, window]
  rw [show i+1-(16+16) = 0 by omega, Nat.add_zero base]

theorem inclusive_sum (g : Nat → R) {i : Nat} (hi : i < 64) :
    inclusive g i = scan g (i+1) := by
  have low (j : Nat) (h : j < 32) : warp g 0 j = scan g (j+1) := by
    rw [warp_sum g 0 h, Nat.zero_add, show scan g 0 = 0 from rfl, ← eq_sub (addZero _)]
  unfold inclusive
  split
  · exact low i (by omega)
  · rw [low 31 (by decide), warp_sum g 32 (show i-32 < 32 by omega),
        show 32+(i-32)+1 = i+1 by omega, restore]

-- The only exponential identities needed from the inclusive log scan.
theorem scan_decay (exp : R → R) (logs : Nat → R)
    (zero : exp 0 = 1) (plus : ∀ x y, exp (x+y) = exp x * exp y)
    {a n : Nat} (h : a ≤ n) (same : ∀ i < n, exp (logs i) = (row i).decay) :
    exp (scan logs n - scan logs a) = gates row a n := by
  induction h with
  | refl =>
    rw [gate_empty, ← eq_sub (zero_add (scan logs a)), zero]
  | @step n hn ih =>
    have shift (x y z : R) : x + y - z = x + (y - z) := by
      symm
      apply eq_sub
      rw [addAssoc, restore]
    rw [scan, shift, plus, same n (by omega), ih (fun j hj => same j (by omega)), gate_step row hn]

-- Both exp(G[i]) and exp(G[i]-G[j]) used by the two kernels agree
-- with products of serial decay gates under these explicit assumptions.
theorem scan_factors (exp : R → R) (logs : Nat → R)
    (zero : exp 0 = 1) (plus : ∀ x y, exp (x+y) = exp x * exp y)
    {i : Nat} (hi : i < 64) (same : ∀ j < i+1, exp (logs j) = (row j).decay) :
    exp (inclusive logs i) = gates row 0 (i+1) ∧
    ∀ j, j ≤ i → exp (inclusive logs i - inclusive logs j) = gates row (j+1) (i+1) := by
  rw [inclusive_sum logs hi]
  constructor
  · have h := scan_decay row exp logs zero plus (Nat.zero_le (i+1)) same
    rwa [show scan logs 0 = 0 from rfl, ← eq_sub (addZero _)] at h
  · intro j hj
    rw [inclusive_sum logs (show j < 64 by omega)]
    exact scan_decay row exp logs zero plus (by omega) same

end Scan

-- A single coordinate of Uᵀ K_hat, or one causal row of A U.
def series (u v : Nat → R) (n : Nat) :=
  dot (List.range n) u (fun j => gates row (j+1) n * v j)

theorem series_step (u v : Nat → R) (n : Nat) :
    series row u v (n+1) = (row n).decay * series row u v n + u n * v n := by
  unfold series
  rw [next_dot, gate_empty, one_mul, ← dot_scale]
  apply congrArg (· + u n * v n)
  apply congr_dot (fun _ _ => rfl)
  intro j hj
  rw [List.mem_range] at hj
  rw [gate_step row (show j+1 ≤ n by omega), mulAssoc]

variable (dims : List K) (initial : K → R)

theorem attention (u : Nat → R) (n : Nat) (q : K → R) :
    Gated.attend dims q (history row u n) =
      series row u (fun j => dot dims q (row j).k) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change (row n).decay * Gated.attend dims q (history row u n) + u n * dot dims q (row n).k = _
    rw [ih, series_step]

theorem state (u : Nat → R) (n : Nat) (k : K) :
    Gated.replay initial (history row u n) k =
      gates row 0 n * initial k + series row u (fun j => (row j).k k) n := by
  induction n with
  | zero => exact ((addZero _).trans (one_mul _)).symm
  | succ n ih =>
    change (row n).decay * Gated.replay initial (history row u n) k + u n * (row n).k k = _
    rw [ih, series_step, gate_step row (Nat.zero_le n), distrib, mulAssoc, addAssoc]

section Preparation
variable [Sub R] [Difference R]

-- Step 5 of the prep kernel. seed supplies the strict lower mask and
-- unit diagonal. Inactive rows of the last chunk are identity rows.
def gram (n i j : Nat) : R :=
  if i < n then
    (row i).beta * gates row (j+1) (i+1) * dot dims (row i).k (row j).k
  else 0

def kDec (j : Nat) (k : K) := (row j).beta * gates row 0 (j+1) * (row j).k k
def bV (j : Nat) := (row j).beta * (row j).v

-- Step 8 prepares both products independently of the input state.
def W (n width i : Nat) (k : K) :=
  product width (invert (gram row dims n) n) (pad n (fun j => kDec row j k)) i

def uTilde (n width : Nat) :=
  product width (invert (gram row dims n) n) (pad n (bV row))

-- Step 2 of the recurrence kernel, for one column of S.
def U (n width i : Nat) :=
  uTilde row dims n width i - dot dims (W row dims n width i) initial

def rhs (i : Nat) := bV row i - dot dims (kDec row i) initial

-- The kernels explicitly write zeros to inactive W, U_tilde and U
-- rows. The matrix expressions already give zero there.
omit [Difference R] in
theorem inactive_product {n width i : Nat} (h : n ≤ width) (hi : n ≤ i) (b : Nat → R) :
    product width (invert (gram row dims n) n) (pad n b) i = 0 := by
  rw [padded_product h]
  unfold product
  rw [flip_dot]
  refine (congr_dot (u := b) (v := fun _ => 0) (fun _ _ => rfl) ?_).trans (dot_zero _ _)
  intro j hj
  rw [List.mem_range] at hj
  rw [untouched _ hi, seed, if_pos (by omega), gram, if_neg (by omega)]

theorem inactive {n width i : Nat} (h : n ≤ width) (hi : n ≤ i) :
    W row dims n width i = (fun _ => 0) ∧ uTilde row dims n width i = 0 ∧
    U row dims initial n width i = 0 := by
  have w : W row dims n width i = fun _ => 0 :=
    funext (fun _ => inactive_product row dims h hi _)
  have v : uTilde row dims n width i = 0 := inactive_product row dims h hi _
  refine ⟨w, v, ?_⟩
  rw [U, w, v, flip_dot, dot_zero, ← eq_sub (addZero _)]

-- Pull the state contraction through the two independently formed
-- products. U = T @ B_v - (T @ K_dec) @ S = T @ (B_v - K_dec @ S).
theorem factorization {n width : Nat} (h : n ≤ width) :
    U row dims initial n width =
      product n (invert (gram row dims n) n) (rhs row dims initial) := by
  let t := invert (gram row dims n) n
  funext i
  have w : W row dims n width i = fun k => product n t (fun j => kDec row j k) i := by
    funext k
    exact padded_dot h _ _
  unfold U uTilde
  rw [w, columns n t i dims (kDec row) initial, padded_product h]
  exact (dot_sub (List.range n) (t i) (bV row)
    (fun j => dot dims (kDec row j) initial)).symm

omit [Sub R] [Difference R] in
theorem gram_action (u : Nat → R) {n i : Nat} (hi : i < n) :
    dot (List.range i) (gram row dims n i) u =
      (row i).beta * ((row i).decay * Gated.attend dims (row i).k (history row u i)) := by
  rw [attention, flip_dot]
  unfold series
  rw [← dot_scale, ← dot_scale]
  apply congr_dot (fun _ _ => rfl)
  intro j hj
  rw [List.mem_range] at hj
  rw [gram, if_pos hi, gate_step row (show j+1 ≤ i by omega), mulAssoc, mulAssoc]

-- The two prep products and the contraction with S recover each
-- serial delta. No delta from the serial scan is an input to U.
theorem correction {n width i : Nat} (h : n ≤ width) (hi : i < n) :
    let u := U row dims initial n width
    u i = (row i).beta *
      ((row i).v - (row i).decay * Gated.queryChunk dims initial (row i).k (history row u i)) := by
  have sol := solve (gram row dims n) (rhs row dims initial) hi
  dsimp only at sol ⊢
  rw [← factorization row dims initial h, gram_action row dims _ hi] at sol
  have kd : dot dims (kDec row i) initial =
      (row i).beta * gates row 0 (i+1) * dot dims (row i).k initial := by
    rw [flip_dot, flip_dot dims (row i).k initial]
    exact dot_scale dims initial (row i).k _
  rw [eq_sub sol, rhs, kd, bV, sub_sub, Gated.queryChunk, decay, gate_step row (Nat.zero_le i),
      mul_sub, distrib (row i).decay, distrib (row i).beta, mulAssoc, mulAssoc]

theorem solves {n width : Nat} (h : n ≤ width) {k : Nat} (hk : k ≤ n) :
    Gated.solves dims initial (history row (U row dims initial n width) k) := by
  induction k with
  | zero => exact True.intro
  | succ k ih => exact ⟨ih (by omega), correction row dims initial h hk⟩

end Preparation

-- Steps 3 and 4 of the recurrence kernel. A_causal includes the
-- diagonal. K_hat extends every key to the end of the active chunk.
def qDec (i : Nat) (k : K) := (row i).q k * gates row 0 (i+1)

def causal (i : Nat) :=
  pad (i+1) (fun j => dot dims (row i).q (row j).k * gates row (j+1) (i+1))

def kHat (n : Nat) (k : K) :=
  pad n (fun j => (row j).k k * gates row (j+1) n)

def emit (u : Nat → R) (width i : Nat) :=
  dot dims (qDec row i) initial + dot (List.range width) (causal row dims i) u

def carry (u : Nat → R) (n width : Nat) (k : K) :=
  gates row 0 n * initial k + dot (List.range width) u (kHat row n k)

theorem contraction (u v : Nat → R) {n width : Nat} (h : n ≤ width) :
    dot (List.range width) u (pad n (fun j => v j * gates row (j+1) n)) =
      series row u v n := by
  rw [padded_dot h]
  exact congr_dot (fun _ _ => rfl) (fun _ _ => mulComm _ _)

theorem output (u : Nat → R) {i width : Nat} (hi : i < width) :
    Gated.queryChunk dims initial (row i).q (history row u (i+1)) =
      emit row dims initial u width i := by
  have q : qDec row i = fun k => gates row 0 (i+1) * (row i).q k :=
    funext (fun _ => mulComm _ _)
  rw [Gated.queryChunk, decay, attention, emit, flip_dot dims (qDec row i) initial,
      q, dot_scale, flip_dot dims initial, flip_dot (List.range width)]
  exact congrArg (_ + ·)
    (contraction row u (fun j => dot dims (row i).q (row j).k) hi).symm

theorem outputs (u : Nat → R) {n width : Nat} (h : n ≤ width) :
    Gated.outputs dims initial (history row u n) = recent (emit row dims initial u width) n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change Gated.queryChunk dims initial (row n).q (history row u (n+1)) ::
      Gated.outputs dims initial (history row u n) = _ :: _
    rw [output row dims initial u h, ih (by omega)]

theorem commit (u : Nat → R) {n width : Nat} (h : n ≤ width) :
    Gated.replay initial (history row u n) = carry row initial u n width := by
  funext k
  rw [state, carry]
  exact congrArg (_ + ·) (contraction row u (fun j => (row j).k k) h).symm

variable [Sub R] [Difference R]

def chunk (n width : Nat) :=
  let u := U row dims initial n width
  (carry row initial u n width, recent (emit row dims initial u width) n)

-- Equality with the independently computed serial scan, for every
-- state, every input sequence and every active length (including zero).
theorem correct {n width : Nat} (h : n ≤ width) :
    Gated.serial dims initial (recent row n) = chunk row dims initial n width := by
  have e := Gated.chunk dims initial _ (solves row dims initial h (Nat.le_refl n))
  rw [inputs, commit row initial _ h, outputs row dims initial _ h] at e
  exact e

end WY
