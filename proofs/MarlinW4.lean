import Std

/-!
Qwen3.8 W4A16 decode and short verification. The original 64-output
tile computes an activation sum and stages BF16 values for every K group.
The prepared path assigns one warp per row and K group across the grid.

Assume valid disjoint, aligned buffers, converged shuffles and completion
of preparation before the projection on the same stream. Both paths use
the same loaded weight and scale bits, correction, FMA, final split
reduction and conversion. The transposed path also assumes equality of
one rounded MMA dot product when exchanging its operands. The device
test checks this assumption on SM86. No FP reassociation.
-/
namespace MarlinW4

def eligible (n k splits : Nat) : Prop :=
    (k = 5120 ∧ n = 34816 ∧ splits = 1) ∨
    (k = 5120 ∧ (n = 16384 ∨ n = 14336) ∧ splits = 2) ∨
    (k = 6144 ∧ n = 5120 ∧ splits = 6) ∨
    (k = 17408 ∧ n = 5120 ∧ splits = 8)

theorem sizes {n k splits : Nat} (h : eligible n k splits) :
    n % 64 = 0 ∧ k % 128 = 0 ∧ k / 128 ≤ 136 ∧
    0 < splits ∧ 0 < k / 128 / splits ∧ k / 128 % splits = 0 := by
  rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, nh, rfl⟩ | ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  · decide
  · rcases nh with rfl | rfl <;> decide
  · decide
  · decide

-- The old interval is [floor(sk G / splits), floor((sk+1) G / splits)).
theorem partitions {n k splits sk : Nat} (h : eligible n k splits) (part : sk < splits) :
    let groups := k / 128
    let width := groups / splits
    sk * width = sk * groups / splits ∧
    sk * width + width = (sk + 1) * groups / splits ∧
    sk * width + width ≤ groups := by
  rcases h with ⟨rfl, _, rfl⟩ | ⟨rfl, _, rfl⟩ | ⟨rfl, _, rfl⟩ | ⟨rfl, _, rfl⟩ <;>
    dsimp <;> omega

-- Even cp writes the two words it owns and two from cp+1. A sum is
-- written by lane zero. Addresses below count 32-bit words.
def slot (g i lane : Nat) := 136 * 8 + g * 512 + i * 128 + lane * 4

theorem bounds (g : Fin 136) (i : Fin 4) (lane : Fin 32) :
    g.val * 8 + lane.val / 4 < 136 * 8 ∧
    136 * 8 ≤ slot g i lane ∧ slot g i lane % 4 = 0 ∧ slot g i lane + 4 ≤ 70720 := by
  unfold slot
  omega

theorem workspace_capacity : 136 * 8 + 136 * 4 * 32 * 4 = 70720 ∧
    70720 ≤ 8 * 24 * 32 * 258 := by decide

theorem disjoint (g h : Fin 136) (i j : Fin 4) (l r : Fin 32) (a b : Fin 4)
    (eq : slot g i l + a.val = slot h j r + b.val) :
    g = h ∧ i = j ∧ l = r ∧ a = b := by
  unfold slot at eq
  omega

theorem writer (g : Nat) (i : Fin 4) (lane : Fin 32) :
    let row := lane.val / 4
    let block := g * 2 + row / 4
    let tid := row % 4 * 32 + i.val * 8 + lane.val % 4
    tid < 128 ∧ block / 2 = g ∧ block % 2 * 4 + tid / 32 = row ∧
    tid / 4 % 8 % 2 = 0 ∧ tid / 4 % 8 / 2 = i.val ∧
    row * 4 + tid % 4 = lane.val ∧
    (∀ b t : Nat, t < 128 → b / 2 = g → b % 2 * 4 + t / 32 = row →
      t / 4 % 8 % 2 = 0 → t / 4 % 8 / 2 = i.val → row * 4 + t % 4 = lane.val →
      b = block ∧ t = tid) := by
  dsimp
  have q : (lane.val / 4 % 4 * 32 + i.val * 8 + lane.val % 4) / 32 =
      lane.val / 4 % 4 := by omega
  rw [q]
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, ?_⟩
  intro b t ht hb hr he hi hl
  have hrow : t / 32 = lane.val / 4 % 4 := by omega
  have hcp : t / 4 = t / 32 * 8 + i.val * 2 := by
    rw [show t / 32 = t / 4 / 8 by omega]
    omega
  omega

theorem partner : ∀ i j : Fin 4,
    ((8 * i.val + j.val) ^^^ 4) = 8 * i.val + 4 + j.val := by decide

-- A fragment's row comes from lane/4. Its four words correspond to
-- k = 0,1 and pair = 0,1. The lower eight matrix rows are zero on both
-- paths. The two BF16 values inside each word keep their little-endian order.
def preparedCol (i j k pair e : Nat) :=
    (2 * i + k) * 16 + j * 2 + pair * 8 + e

def originalCol (i j k pair e : Nat) :=
    i * 32 + k * 16 + pair * 8 + j * 2 + e

theorem column (i j : Fin 4) (k pair e : Fin 2) :
    preparedCol i j k pair e = originalCol i j k pair e ∧
    preparedCol i j k pair e < 128 := by
  unfold preparedCol originalCol
  omega

theorem x_bounds {g r m k : Nat} (rg : g < k / 128) (rr : r < m)
    (aligned : k % 128 = 0) (cp : Fin 8) (j : Fin 4) :
    let base := r * k + g * 128 + cp.val * 16 + j.val * 2
    base % 2 = 0 ∧ base + 9 < m * k := by
  have upper := Nat.mul_le_mul_right k rr
  rw [Nat.succ_mul] at upper
  have even : r * k % 2 = 0 := by
    rw [Nat.mul_mod, show k % 2 = 0 by omega, Nat.mul_zero]
  dsimp
  omega

-- Weight addresses count uint4s and scale addresses count half2s. The
-- original two stages per K group are now addressed with stride 64.
theorem loads (tile groups g : Nat) (lane : Fin 32) (stage : Fin 2) :
    tile * (groups * 64) + lane.val + g * 64 + stage.val * 32 =
      tile * (groups * 2) * 32 + lane.val + (g * 2 + stage.val) * 32 ∧
    tile * (groups * 8) + (lane.val % 4) + g * 8 + stage.val * 4 =
      tile * groups * 8 + (lane.val % 4) + (g * 8 + stage.val * 4) := by
  simp only [← Nat.mul_assoc]
  omega

variable {A F B : Type}

def part (add : F → F → F) (x : Nat → F) (cp j : Nat) :=
  let start := cp * 16 + j * 2
  add (add (add (x start) (x (start+1))) (x (start+8))) (x (start+9))

-- Each thread of the old CTA accumulates four ordered terms. Only
-- lane zero of each eight-lane subgroup stores the XOR result.
def originalSum (add : F → F → F) (zero : F) (x : Nat → F) :=
  let initial := fun (cp : Fin 8) =>
    [0,1,2,3].foldl (fun s j => add s (part add x cp j)) zero
  ([4,2,1].foldl (fun v (d : Fin 8) i => add (v i) (v (i ^^^ d))) initial) 0

-- Lane 4*cp+j computes one ordered term. Four-lane shuffles collect the
-- same terms before the XOR stages. This is a literal FP expression tree.
def preparedSum (add : F → F → F) (zero : F) (x : Nat → F) :=
  let lanePart := fun (lane : Nat) => part add x (lane/4) (lane%4)
  let initial := fun (lane : Fin 32) =>
    [0,1,2,3].foldl (fun s j => add s (lanePart (lane.val/4*4+j))) zero
  ([16,8,4].foldl (fun v (d : Fin 32) i => add (v i) (v (i ^^^ d))) initial) 0

theorem correction (add : F → F → F) (zero : F) (x : Nat → F) :
    preparedSum add zero x = originalSum add zero x := by
  rfl

-- The old padding path skipped the row arithmetic and reduced zeros.
-- The new path runs that arithmetic on positive zero pairs.
theorem padding (add : F → F → F) (zero : F) (z : add zero zero = zero) :
    preparedSum add zero (fun _ => zero) = zero := by
  rw [correction]
  simp only [originalSum, part, List.foldl_cons, List.foldl_nil, z]

-- The former 64-column CTA acquired these activation operands anew for
-- each group. The kernel's common ordered MMA, scale and FMA computation
-- for group g is parameterized by all these operands, including sums.
structure Operands (A F : Type) where
  data : Fin 32 → Fin 4 → Fin 2 → Fin 2 → Fin 2 → A
  sum : Fin 8 → F

def operands (x : Nat → Nat → Nat → A) (decode : A → F) (add : F → F → F)
    (zero : F) (prepared : Bool) (g : Nat) : Operands A F where
  data := fun lane i k pair e =>
    let col := if prepared then preparedCol else originalCol
    x g (lane.val / 4) (col i (lane.val % 4) k pair e)
  sum := fun r =>
    let values := fun c => decode (x g r c)
    if prepared then preparedSum add zero values else originalSum add zero values

theorem input_eq (x : Nat → Nat → Nat → A) (decode : A → F) (add : F → F → F)
    (zero : F) (g : Nat) :
    operands x decode add zero true g = operands x decode add zero false g := by
  unfold operands
  simp only [correction]
  congr 1
  · funext lane i k pair e
    dsimp
    rw [(column i ⟨lane.val % 4, by omega⟩ k pair e).1]

-- Unsplit gate-up has one pending group in registers. Fetching the
-- following group first never reverses the order of the updates.
def pending (read : Nat → A) (step : B → A → B) (cur : A) (acc : B) : List Nat → B
  | [] => step acc cur
  | g :: rest => pending read step (read g) (step acc cur) rest

theorem stream (read : Nat → A) (step : B → A → B) (cur : A) (acc : B) (rest : List Nat) :
    pending read step cur acc rest = rest.foldl (fun b g => step b (read g)) (step acc cur) := by
  induction rest generalizing cur acc with
  | nil => rfl
  | cons g rest ih => exact ih _ _

def run (read : Nat → A) (step : B → A → B) (acc : B) (prefetch : Bool) (groups : List Nat) :=
  match prefetch, groups with
  | true, g :: rest => pending read step (read g) acc rest
  | _, gs => gs.foldl (fun b g => step b (read g)) acc

theorem recurrence (x : Nat → Nat → Nat → A) (decode : A → F) (add : F → F → F)
    (zero : F) (step : B → (Nat × Operands A F) → B) (acc : B)
    (prefetch : Bool) (groups : List Nat) :
    run (fun g => (g, operands x decode add zero true g)) step acc prefetch groups =
    groups.foldl (fun b g => step b (g, operands x decode add zero false g)) acc := by
  simp only [input_eq]
  cases prefetch <;> cases groups <;> simp only [run, stream, List.foldl_cons, List.foldl_nil]

-- One 64-layer model pass. Each term counts 64-column CTAs times groups.
-- Inactive rows in the new path also compute their zero padding sums.
def originalGroups :=
    48 * (16384/64 * 40) + 16 * (14336/64 * 40) +
    64 * (5120/64 * 48 + 34816/64 * 40 + 5120/64 * 136)

theorem work (m : Nat) (positive : 0 < m) :
    let prepared := 64 * 8 * (40 + 48 + 40 + 136)
    prepared = 135168 ∧ prepared + 2834432 ≤ m * originalGroups ∧
    2 * originalGroups = 5939200 := by
  have count : originalGroups = 2969600 := by decide
  rw [count]
  dsimp
  omega

-- The transposed m16n8k16 uses weights as A and the eight prepared rows as B.
-- In producer lane 4*r+j, activation word f moves from A[2*p] to B[p].
-- Old B[p] of half h moves to A[2*p+h]. Its uint4 is selected by i/2
-- (see loads), word d by h and i%2. Field u is the nibble selected by
-- the shift and 0x000F000F mask, counting e=0,1 from the low half.
theorem transposed_pairs (lane : Fin 32) (i : Fin 4) (k p h e : Fin 2) :
    let f := 2*k.val + p.val
    let a := 2*p.val + h.val
    let d := 2*h.val + i.val%2
    let u := (8*k.val + 4*p.val + 16*e.val)/4
    let c := i.val/2*64 + d%2*32 + u%4*8 + lane.val%4*2 + u/4
    f < 4 ∧ f/2 = k.val ∧ f%2 = p.val ∧
    a < 4 ∧ a/2 = p.val ∧ a%2 = h.val ∧
    d < 4 ∧ lane.val/4 + d/2*8 = lane.val/4 + a%2*8 ∧
    u < 8 ∧ u/4 = e.val ∧ c = preparedCol i (lane.val%4) k p e := by
  dsimp [preparedCol]
  omega

-- For each logical row and column in an 8 by 16 tile, invert the MMA
-- accumulator coordinates. The row < M guard simply restricts this map.
theorem transposed_owner (m : Fin 8) (n : Fin 16) :
    let lane := n.val%8*4 + m.val/2
    let reg := n.val/8*2 + m.val%2
    lane < 32 ∧ reg < 4 ∧ lane%4*2 + reg%2 = m.val ∧ lane/4 + reg/2*8 = n.val ∧
    (∀ l : Fin 32, ∀ q : Fin 4, l.val%4*2 + q.val%2 = m.val →
      l.val/4 + q.val/2*8 = n.val → l.val = lane ∧ q.val = reg) := by
  dsimp
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro l q hm hn
  omega

-- Compare scalar addresses with the old float2/half2 lanes. The scale
-- base counts half2s. rowBase r is r*N or (sk*M+r)*N, so this covers both
-- BF16 stores and FP32 partials. The sum indexed here is covered by correction.
theorem transposed_addresses (lane : Fin 32) (q : Fin 4) (g scaleBase tile : Nat)
    (rowBase : Nat → Nat) :
    let h := q.val/2
    let m := lane.val%4*2 + q.val%2
    let c := lane.val/4
    let old := m*4 + c/2
    let side := c%2
    m < 8 ∧ c + h*8 < 16 ∧ old < 32 ∧ old/4 = m ∧
    (g*4 + lane.val%4)*2 + q.val%2 = g*8 + old/4 ∧
    (scaleBase + g*8)*2 + c + h*8 = (scaleBase + old%4 + g*8 + h*4)*2 + side ∧
    rowBase m + tile*16 + c + h*8 = rowBase (old/4) + tile*16 + old%4*2 + h*8 + side := by
  dsimp
  have same : ((lane.val%4*2 + q.val%2)*4 + lane.val/4/2)/4 =
      lane.val%4*2 + q.val%2 := by omega
  rw [same]
  omega

-- The former 16 instructions interleaved the two independent halves.
-- Each result still receives the same eight K slices within each group.
def halfOffsets (h : Fin 2) :=
  ((List.range 16).filter fun pc => pc%2 == h.val).map fun pc => pc/4*32 + pc/2%2*16

def transposedOffsets := (List.range 4).flatMap fun i => [i*32, i*32+16]

theorem transposed_order : ∀ h : Fin 2,
    halfOffsets h = transposedOffsets ∧ transposedOffsets = [0,16,32,48,64,80,96,112] := by
  decide

-- Equal rounded results when exchanging the two 16-element operands are
-- a hardware assumption tested by qwen/tests/test_marlin_w4.cu. Only this
-- last implication needs that assumption. No reassociation is used.
theorem transposed_mma (h : Fin 2) (x w : Nat → Fin 16 → A)
    (mma : F → (Fin 16 → A) → (Fin 16 → A) → F) (initial : F)
    (hardware : ∀ acc k, mma acc (w k) (x k) = mma acc (x k) (w k)) :
    transposedOffsets.foldl (fun acc k => mma acc (w k) (x k)) initial =
    (halfOffsets h).foldl (fun acc k => mma acc (x k) (w k)) initial := by
  rw [(transposed_order h).1]
  simp only [hardware]

end MarlinW4
