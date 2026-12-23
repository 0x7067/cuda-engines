import Std

/-!
Projection schedules in common/vision_linear.cuh and common/bf16_tile.cuh,
plus coordinates of Inkling vision_bidir_attn_kernel. Coordinates count
individual BF16 elements, including both halves of each packed store.
Assume valid aligned disjoint buffers, instruction semantics, converged
warps, completed async copies and barriers before slot reuse.
-/
namespace Tiles

-- The dispatch selects one of these shapes for both normal and fused
-- projections. Only Qwen's non-GELU path can use the middle shape.
inductive Shape | small | middle | wide

def bm : Shape → Nat | .small => 64 | .middle => 96 | .wide => 128
def bn : Shape → Nat | .small => 64 | _ => 128
def wn : Shape → Nat | .small => 16 | .middle => 32 | .wide => 64
def across (s : Shape) := bn s / wn s
def threads (s : Shape) := bm s / 32 * across s * 32

@[ext] structure Writer where
  warp : Nat
  lane : Nat
  mt : Nat
  nt : Nat
  part : Nat

def valid (s : Shape) (w : Writer) : Prop :=
  w.warp < threads s / 32 ∧ w.lane < 32 ∧ w.mt < 2 ∧ w.nt < wn s / 8 ∧ w.part < 4

def row (s : Shape) (w : Writer) :=
  w.warp / across s * 32 + w.mt * 16 + w.lane / 4 + w.part / 2 * 8

def col (s : Shape) (w : Writer) :=
  w.warp % across s * wn s + w.nt * 8 + w.lane % 4 * 2 + w.part % 2

theorem in_tile (s : Shape) (w : Writer) (ok : valid s w) :
    row s w < bm s ∧ col s w < bn s := by
  cases s <;> simp [valid, row, col, threads, across, bm, bn, wn] at * <;> omega

def writer (s : Shape) (r c : Nat) : Writer where
  warp := r / 32 * across s + c / wn s
  lane := r % 8 * 4 + c % 8 / 2
  mt := r % 32 / 16
  nt := c % wn s / 8
  part := r % 16 / 8 * 2 + c % 2

set_option maxHeartbeats 2000000 in
theorem covers_tile (s : Shape) (r c : Nat) (hr : r < bm s) (hc : c < bn s) :
    valid s (writer s r c) ∧ row s (writer s r c) = r ∧ col s (writer s r c) = c := by
  cases s <;> simp [valid, writer, row, col, threads, across, bm, bn, wn] at * <;> omega

set_option maxHeartbeats 2000000 in
theorem inverse (s : Shape) (w : Writer) (ok : valid s w) :
    writer s (row s w) (col s w) = w := by
  apply Writer.ext
  · have hr : row s w / 32 = w.warp / across s := by
      cases s <;> simp [valid, threads, row, across, bm, bn, wn] at * <;> omega
    have hc : col s w / wn s = w.warp % across s := by
      cases s <;> simp [valid, threads, col, across, bm, bn, wn] at ok ⊢ <;> omega
    simp only [writer, hr, hc]
    rw [Nat.mul_comm, Nat.div_add_mod]
  all_goals
    cases s <;> simp [writer, row, col, valid, threads, across, bm, bn, wn] at * <;> omega

theorem unique_writer (s : Shape) (a b : Writer) (ha : valid s a) (hb : valid s b)
    (hr : row s a = row s b) (hc : col s a = col s b) : a = b := by
  calc
    a = writer s (row s a) (col s a) := (inverse s a ha).symm
    _ = writer s (row s b) (col s b) := by rw [hr, hc]
    _ = b := inverse s b hb

-- For aligned K and N the first element's predicate protects every
-- element of a 16-byte load or a two-element bias read and output store.
theorem vector_load (tile tid : Nat) (j : Fin 8) {k : Nat} (aligned : k % 16 = 0) :
    let c8 := tid % 4 * 8
    c8 + j.val < 32 ∧ (tile * 32 + c8 < k ↔ tile * 32 + c8 + j.val < k) := by
  dsimp
  omega

theorem paired_store (s : Shape) (tile : Nat) (w : Writer) {n : Nat} (aligned : n % 16 = 0) :
    let start := tile * bn s + (col s w - w.part % 2)
    start < n ↔ tile * bn s + col s w < n := by
  cases s <;> simp [col, across, bn, wn] <;> omega

-- Cooperative copies use the same thread count for both operands, even
-- in the 96×128 schedule where only one of them needs a partial pass.
def height (s : Shape) (weight : Bool) := if weight then bn s else bm s

theorem load_owner (s : Shape) (weight : Bool) (r : Nat) (k : Fin 32) (hr : r < height s weight) :
    let idx := 4 * r + k.val / 8
    let tid := idx % threads s
    let base := idx / threads s * threads s
    tid < threads s ∧ base < height s weight * 4 ∧
      (base + tid) / 4 = r ∧ tid % 4 * 8 + k.val % 8 = k.val := by
  cases s <;> cases weight <;> simp [height, threads, across, bm, bn, wn] at * <;> omega

theorem load_inverse (s : Shape) (tid pass : Nat) (h : tid < threads s) (j : Fin 8) :
    let r := (tid + pass * threads s) / 4
    let k := tid % 4 * 8 + j.val
    let idx := 4 * r + k / 8
    idx % threads s = tid ∧ idx / threads s = pass ∧ k % 8 = j.val := by
  cases s <;> simp [threads, across, bm, bn, wn] at * <;> omega

-- Each shared tile has either padded rows or an XOR permutation of
-- the four vectors per row. Both preserve eight-element alignment.
def stride : Shape → Nat | .small => 40 | _ => 32
def mask (s : Shape) (r : Nat) : Fin 4 :=
  match s with
  | .small => 0
  | _ => ⟨r / 2 % 4, by omega⟩

def perm (s : Shape) (r : Nat) (v : Fin 4) := (v.val * 8) ^^^ ((mask s r).val * 8)
def address (s : Shape) (r : Nat) (v : Fin 4) := r * stride s + perm s r v

theorem permuted (s : Shape) (r : Nat) (v : Fin 4) :
    perm s r v < 32 ∧ perm s r v % 8 = 0 ∧
    (perm s r v ^^^ ((mask s r).val * 8)) = v.val * 8 := by
  have table : ∀ m i : Fin 4, (i.val * 8 ^^^ (m.val * 8)) < 32 ∧
      (i.val * 8 ^^^ (m.val * 8)) % 8 = 0 ∧
      ((i.val * 8 ^^^ (m.val * 8)) ^^^ (m.val * 8)) = i.val * 8 := by decide
  exact table (mask s r) v

theorem shared_bounds (s : Shape) (weight : Bool) (r : Nat) (v : Fin 4)
    (hr : r < height s weight) :
    address s r v % 8 = 0 ∧ address s r v + 8 ≤ height s weight * stride s ∧
      3 * (bm s + bn s) * stride s * 2 ≤ 48 * 1024 := by
  have h := permuted s r v
  cases s <;> simp only [address, stride, bm, bn] <;> omega

theorem shared_disjoint (s : Shape) (r u : Nat) (a b : Fin 4) (i j : Fin 8)
    (same : address s r a + i.val = address s u b + j.val) :
    r = u ∧ a = b ∧ i = j := by
  have h₁ := permuted s r a
  have h₂ := permuted s u b
  unfold address at same
  have eq : r = u := by cases s <;> simp only [stride] at same <;> omega
  subst u
  have veq : perm s r a = perm s r b := by omega
  have h := h₁.2.2
  rw [veq, h₂.2.2] at h
  omega

-- ldmatrix computes the permutation before adding a 16-row multiple.
theorem matrix_load (s : Shape) (base r : Nat) (v : Fin 4) :
    address s (16 * base + r) v = (16 * base) * stride s + address s r v := by
  have hs : mask s (16 * base + r) = mask s r := by
    apply Fin.ext
    cases s <;> simp [mask] <;> omega
  simp only [address, perm, hs, Nat.add_mul, Nat.add_assoc]

-- For ldmatrix.x4 register f, lane l takes a pair from the row
-- addressed by lane 8*f + l/4. Registers 0,2 feed the even B fragment
-- and 1,3 the odd one. These are also the four original A coordinates.
theorem matrix_word (lane : Fin 32) (f : Fin 4) (half bit : Fin 2) :
    let src := 8 * f.val + lane.val / 4
    let k := half.val * 16 + src / 16 * 8 + lane.val % 4 * 2 + bit.val
    src < 32 ∧ src % 16 = lane.val / 4 + f.val % 2 * 8 ∧
      k = half.val * 16 + f.val / 2 * 8 + lane.val % 4 * 2 + bit.val ∧ k < 32 := by
  dsimp
  omega

-- Prefetch i+2 into 'next'. The slot read on this iteration becomes
-- the destination for i+3, after the next iteration's barrier.
theorem stage_slots (i : Nat) :
    i % 3 ≠ (i+2) % 3 ∧ (i+1) % 3 ≠ (i+2) % 3 ∧
    (i+3) % 3 = i % 3 ∧
    (if i % 3 + 1 = 3 then 0 else i % 3 + 1) = (i+1) % 3 := by
  split <;> omega

-- Compare the old 16-wide WMMA loop to two ordered 16-wide steps
-- per 32-wide tile. An operation is allowed to round after every step.
-- Only the padded half-tile (e.g. K=4304) must preserve the accumulator.
variable {A : Type} (step : Nat → A → A) (init : A)

def steps : Nat → A
  | 0 => init
  | n+1 => step n (steps n)

def pairs : Nat → A
  | 0 => init
  | n+1 => step (2*n+1) (step (2*n) (pairs n))

theorem same_order (n : Nat) :
    pairs step init n = steps step init (2*n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ, pairs, ih, steps, steps]

theorem same_projection (k : Nat) (aligned : k % 16 = 0)
    (pad : k % 32 = 16 → step (k / 16) (steps step init (k / 16)) = steps step init (k / 16)) :
    pairs step init ((k + 31) / 32) = steps step init (k / 16) := by
  rw [same_order]
  by_cases full : k % 32 = 0
  · rw [show 2 * ((k + 31) / 32) = k / 16 by omega]
  · rw [show 2 * ((k + 31) / 32) = k / 16 + 1 by omega, steps, pad (by omega)]

-- A is FP32 and B is BF16. Conversion, addition and GELU are arbitrary
-- fixed operations, with no assumption that a round trip is an identity.
inductive Output | qwen | qwenMLP | inkling | inklingV | inklingMLP
variable {B : Type} (toBF : A → B) (fromBF : B → A) (add : A → A → A)
  (tanhGelu erfGelu : A → A)

def separate (mode : Output) (acc bias : A) : B :=
  let stored := match mode with
    | .qwen | .qwenMLP => toBF (add acc bias)
    | _ => toBF acc
  match mode with
  | .qwenMLP => toBF (tanhGelu (fromBF stored))
  | .inklingV => toBF (add (fromBF stored) bias)
  | .inklingMLP => toBF (erfGelu (add (fromBF stored) bias))
  | _ => stored

def fused (mode : Output) (acc bias : A) : B :=
  match mode with
  | .qwen => toBF (add acc bias)
  | .qwenMLP => toBF (tanhGelu (fromBF (toBF (add acc bias))))
  | .inkling => toBF acc
  | .inklingV => toBF (add (fromBF (toBF acc)) bias)
  | .inklingMLP => toBF (erfGelu (add (fromBF (toBF acc)) bias))

theorem same_output (mode : Output) (k : Nat) (bias : A) (aligned : k % 16 = 0)
    (pad : k % 32 = 16 → step (k / 16) (steps step init (k / 16)) = steps step init (k / 16)) :
    fused toBF fromBF add tanhGelu erfGelu mode (pairs step init ((k + 31) / 32)) bias =
    separate toBF fromBF add tanhGelu erfGelu mode (steps step init (k / 16)) bias := by
  rw [same_projection step init k aligned pad]
  cases mode <;> rfl

-- Inkling uses the same MMA fragment layout with one 16×64 output
-- per warp. This proves coverage of Q and V coordinates. The online
-- softmax changes the probability precision and reduction order.
theorem attention_owner (r d : Fin 64) :
    let warp := r.val / 16
    let lane := r.val % 8 * 4 + d.val % 8 / 2
    let nt := d.val / 8
    let part := r.val % 16 / 8 * 2 + d.val % 2
    warp < 4 ∧ lane < 32 ∧ nt < 8 ∧ part < 4 ∧
    warp * 16 + lane / 4 + part / 2 * 8 = r.val ∧
    nt * 8 + lane % 4 * 2 + part % 2 = d.val := by
  dsimp
  omega

-- Every key is present once. All lanes beyond S in the last 32-key block
-- are masked. S includes the class token, hence even 1024 patches have a tail.
theorem attention_mask (s k : Nat) :
    (∃ tile : Nat, tile < (s + 31) / 32 ∧
      ∃ nt tp : Fin 4, ∃ bit : Fin 2,
        tile * 32 + nt.val * 8 + tp.val * 2 + bit.val = k ∧ k < s) ↔ k < s := by
  constructor
  · rintro ⟨_, _, _, _, _, _, h⟩
    exact h
  · intro h
    exact ⟨k / 32, by omega, ⟨k % 32 / 8, by omega⟩, ⟨k % 8 / 2, by omega⟩,
      ⟨k % 2, by omega⟩, by dsimp; omega, h⟩

theorem key_owner (tile : Nat) (nt tp : Fin 4) (bit : Fin 2) :
    let k := tile * 32 + nt.val * 8 + tp.val * 2 + bit.val
    k / 32 = tile ∧ k % 32 / 8 = nt.val ∧ k % 8 / 2 = tp.val ∧ k % 2 = bit.val := by
  dsimp
  omega

end Tiles
