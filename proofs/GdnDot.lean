import Reduction

/-!
Qwen3.8 GDN single-token and verification kernels. For one value row
of a head, 16 lanes each hold four pairs of state cells. The old dot reduced each
quarter with a full warp, then added its four lane-zero results in order.
The new assignment performs the first two and last XOR stages inside a lane.

Assume all lanes participate, valid disjoint buffers, and identical rounded
operations (including a separate multiply before each reduction). No
associativity, commutativity or exact-real model is needed.
-/
namespace GdnDot

open Reduction
abbrev Worker := Fin 16 × Fin 4 × Fin 2

def column (w : Worker) : Nat :=
  w.1.val / 4 * 32 + w.1.val % 4 * 2 + 8 * w.2.1.val + w.2.2.val

def owner (i : Fin 128) : Worker :=
  (⟨i.val / 32 * 4 + i.val / 2 % 4, by omega⟩,
   ⟨i.val / 8 % 4, by omega⟩, ⟨i.val % 2, by omega⟩)

theorem inside (w : Worker) : column w < 128 := by unfold column; omega

theorem coverage (i : Fin 128) : column (owner i) = i.val := by
  unfold owner column
  dsimp
  omega

theorem unique (w : Worker) : owner ⟨column w, inside w⟩ = w := by
  apply Prod.ext
  · apply Fin.ext; simp only [owner, column]; omega
  · apply Prod.ext <;> apply Fin.ext <;> simp only [owner, column] <;> omega

-- Once the dispatcher has checked the base pointers, every state,
-- workspace and compact key vector starts at an even float and fits.
theorem aligned (lane : Fin 16) (j : Fin 4) (t h v : Nat) :
    let c := column (lane, j, 0)
    ((h * 128 + v) * 128 + c) % 2 = 0 ∧
    (t * 4192 + h/3 * 128 + c) % 2 = 0 ∧
    (t * 4192 + 2048 + h/3 * 128 + c) % 2 = 0 ∧
    ((t * 16 + h/3) * 128 + c) % 2 = 0 ∧
    c % 2 = 0 ∧ c + 1 = column (lane, j, 1) ∧ c + 1 < 128 := by
  dsimp [column]
  omega

-- The two XOR masks select lanes in the same half of the physical warp.
theorem subgroup :
    ∀ lane : Fin 32, ∀ off : Fin 3,
      (lane.val ^^^ off.val) = lane.val / 16 * 16 + ((lane.val % 16 ^^^ off.val) % 16) := by
  decide

variable {F B : Type}

def pack (x : Nat → F) (w : Worker) := x (column w)

-- Includes the compact normalized-key writes and the noncompact state
-- writeback. Every destination has exactly one writer by coverage/unique.
theorem store (x : Nat → F) (i : Fin 128) : pack x (owner i) = x i.val := by
  rw [pack, coverage]

def four (add : F → F → F) (x₀ x₁ x₂ x₃ : F) := add (add (add x₀ x₁) x₂) x₃

def original (add : F → F → F) (x : Nat → F) : F :=
  let part := fun (k : Nat) => warp add (fun lane => x (32*k + lane.val))
  four add (part 0) (part 1) (part 2) (part 3)

def groups (add : F → F → F) (x : Worker → F) : Fin 16 → F :=
  let localSum := fun (c : Fin 2) (lane : Fin 16) =>
    add (add (x (lane, 0, c)) (x (lane, 2, c))) (add (x (lane, 1, c)) (x (lane, 3, c)))
  let gather := fun c =>
    [2, 1].foldl (fun v (off : Fin 16) i => add (v i) (v (i ^^^ off))) (localSum c)
  fun lane => add (gather 0 lane) (gather 1 lane)

def parallel (add : F → F → F) (x : Worker → F) : F :=
  let part := groups add x
  four add (part 0) (part 4) (part 8) (part 12)

-- Reduce the concrete addresses and XORs, leaving add completely opaque.
set_option maxHeartbeats 2000000 in
theorem dot (add : F → F → F) (x : Nat → F) :
    parallel add (pack x) = original add x := by rfl

-- Single-token query and key norms use a different second level. The
-- reference reduces four warp sums and 28 zeros with XOR 16,8,4,2,1.
def squareSum (add : F → F → F) (x : Worker → F) (z₁ z₂ z₄ : F) : F :=
  let p := groups add x
  let padded := fun i => add (add (add (p i) z₁) z₂) z₄
  add (add (padded 0) (padded 8)) (add (padded 4) (padded 12))

set_option maxHeartbeats 2000000 in
theorem norm (add : F → F → F) (z : F) (zz : add z z = z) (squares : Nat → F) :
    squareSum add (pack squares) z z z =
      block add z 4 (fun k lane => squares (32*k + lane.val)) := by
  have h : squareSum add (pack squares) z (add z z) (add (add z z) (add z z)) =
      block add z 4 (fun k lane => squares (32*k + lane.val)) := by rfl
  simpa only [zz] using h

structure Ops (F B : Type) where
  add : F → F → F
  sub : F → F → F
  mul : F → F → F
  fma : F → F → F → F
  cast : F → B

-- Already prepared by gdn_prepare_decode_kernel, plus a value from QKV.
structure Row (F : Type) where
  key : Nat → F
  query : Nat → F
  value : F
  decay : F
  beta : F

variable (op : Ops F B)

-- Include the state, BF16 outputs and the FP32 delta used for rollback.
-- The other two rollback records are the input decay and normalized key.
def run {I : Type} (col : I → Nat) (sum : (I → F) → F) :
    (I → F) → List (Row F) → (I → F) × List (B × F)
  | state, [] => (state, [])
  | state, r :: rest =>
    let aged := fun j => op.mul (state j) r.decay
    let projection := sum (fun j => op.mul (aged j) (r.key (col j)))
    let delta := op.mul (op.sub r.value projection) r.beta
    let next := fun j => op.fma delta (r.key (col j)) (aged j)
    let y := op.cast (sum (fun j => op.mul (next j) (r.query (col j))))
    let result := run col sum next rest
    (result.1, (y, delta) :: result.2)

-- Reindexing commutes with each pointwise state update. Both the projection
-- onto the key and the updated state's projection onto the query are exact.
theorem recurrence (rows : List (Row F)) (s : Nat → F) :
    run op column (parallel op.add) (pack s) rows =
      Prod.map pack id (run op id (original op.add) s rows) := by
  induction rows generalizing s with
  | nil => rfl
  | cons r rs ih =>
    let aged := fun j => op.mul (s j) r.decay
    let delta := op.mul (op.sub r.value (original op.add (fun j => op.mul (aged j) (r.key j)))) r.beta
    let next := fun j => op.fma delta (r.key j) (aged j)
    simp only [run, id_eq]
    have memory : parallel op.add (fun j => op.mul (op.mul (pack s j) r.decay) (r.key (column j))) =
        original op.add (fun j => op.mul (aged j) (r.key j)) :=
      dot op.add (fun j => op.mul (aged j) (r.key j))
    rw [memory]
    have core : parallel op.add (fun j => op.mul (pack next j) (r.query (column j))) =
        original op.add (fun j => op.mul (next j) (r.query j)) :=
      dot op.add (fun j => op.mul (next j) (r.query j))
    change ((run op column (parallel op.add) (pack next) rs).1,
        (op.cast (parallel op.add (fun j => op.mul (pack next j) (r.query (column j)))), delta) ::
        (run op column (parallel op.add) (pack next) rs).2) = _
    rw [ih, core]
    rfl

-- A direct T=1 launch prepares its own row. The unchanged gates and
-- value are parameters, as are the FP32 rsqrt, epsilon and query scale.
def prepare (reduce : (Nat → F) → F) (q k : Nat → F) (rsqrt : F → F)
    (eps scale value decay beta : F) : Row F :=
  let inv := fun x : Nat → F => rsqrt (op.add (reduce (fun j => op.mul (x j) (x j))) eps)
  ⟨fun j => op.mul (k j) (inv k), fun j => op.mul (op.mul (q j) (inv q)) scale, value, decay, beta⟩

theorem fused (s q k : Nat → F) (rsqrt : F → F)
    (eps scale value decay beta z : F) (zz : op.add z z = z) :
    let inlineSum := fun x => squareSum op.add (pack x) z z z
    let cta := fun x : Nat → F => block op.add z 4 (fun i lane => x (32*i + lane.val))
    let row := fun reduce => prepare op reduce q k rsqrt eps scale value decay beta
    run op column (parallel op.add) (pack s) [row inlineSum] =
      Prod.map pack id (run op id (original op.add) s [row cta]) := by
  intro inlineSum cta row
  have eq : inlineSum = cta := funext (norm op.add z zz)
  rw [eq, recurrence]

-- Source-level warp shuffles in the verification kernel, excluding the
-- unchanged preparation kernel. The old warp did four full XOR trees per
-- dot, plus one broadcast for memory. Each new dot processes two values
-- at once with four XOR shuffles and four broadcasts. No timing model.
theorem shuffles (rows : Nat) (positive : 0 < rows) :
    let warps := 48 * 128 / 4 * rows
    let before := warps * 4 * ((4 * 5 + 1) + 4 * 5)
    let after := warps * 2 * 2 * (2 * 2 + 4)
    after < before ∧ before - after = 202752 * rows := by
  dsimp only
  omega

-- Each half-warp covers two value rows. The quotient and remainder
-- recover the owning block, half-warp and value register for every row.
theorem row_owner (v : Fin 128) :
    v.val / 16 < 8 ∧ v.val / 2 % 8 < 8 ∧ v.val % 2 < 2 ∧
      v.val / 16 * 16 + v.val / 2 % 8 * 2 + v.val % 2 = v.val := by omega

theorem row_unique {block group reg : Nat} (b : block < 8) (w : group < 8) (r : reg < 2) :
    let v := block * 16 + group * 2 + reg
    v < 128 ∧ v / 16 = block ∧ v / 2 % 8 = group ∧ v % 2 = reg := by
  dsimp only
  omega

-- A call with at most eight verification or short-prefill rows fits in
-- the separately allocated gate/up scratch. Every read is within the
-- prepared prefix, including the normalized keys used by compact replay.
theorem workspace_bounds {rows t head : Nat} (size : rows ≤ 8)
    (step : t < rows) (hv : head < 48) (w : Worker) :
    let query := t * 4192 + head / 3 * 128 + column w
    let key := query + 2048
    let decay := t * 4192 + 4096 + head
    let beta := t * 4192 + 4144 + head
    t * 4192 ≤ query ∧ query < t * 4192 + 2048 ∧ key < t * 4192 + 4096 ∧
    decay < t * 4192 + 4144 ∧ beta < rows * 4192 ∧
    rows * 4192 * 4 ≤ 1024 * 34816 * 2 := by
  have := inside w
  dsimp only
  omega

-- gdn_prepare_decode_kernel assigns each query/key cell to thread i in
-- exactly one of three value heads. Thread zero of every head writes its
-- own decay and beta. Slots can start with arbitrary stale MLP results.
theorem prepared_cell {offset : Nat} (inRow : offset < 4192) :
    (∃ h i, h < 48 ∧ h % 3 = 0 ∧ i < 128 ∧
      (offset = h/3 * 128 + i ∨ offset = 2048 + h/3 * 128 + i)) ∨
    (∃ h, h < 48 ∧ (offset = 4096 + h ∨ offset = 4144 + h)) := by
  by_cases h : offset < 4096
  · exact .inl ⟨offset % 2048 / 128 * 3, offset % 128, by omega⟩
  · exact .inr ⟨(offset - 4096) % 48, by omega⟩

theorem writer {h i : Nat} (head : h < 48) (owns : h % 3 = 0) (col : i < 128) :
    let q := h / 3 * 128 + i
    q < 2048 ∧ q / 128 * 3 = h ∧ q % 128 = i ∧
    2048 + q < 4096 ∧ 4096 + h < 4144 ∧ 4144 + h < 4192 := by
  dsimp only
  omega

-- Each producer overwrites the prefix that its immediate consumer sees.
-- The launches use one CUDA stream. In stream order the consumer finishes
-- before the next slot, gate/up projection or spill transfer can reuse it.
-- A job is a byte count and a function providing the new contents.
abbrev Job (A : Type) := Nat × (Nat → A)

def staged (consume : (n : Nat) → (Fin n → F) → B) :
    (Nat → F) → List (Job F) → List B
  | _, [] => []
  | scratch, (n, write) :: jobs =>
    let filled := fun i => if i < n then write i else scratch i
    consume n (fun i => filled i.val) :: staged consume filled jobs

theorem reuse (consume : (n : Nat) → (Fin n → F) → B)
    (jobs : List (Job F)) (scratch : Nat → F) :
    staged consume scratch jobs = jobs.map (fun j => consume j.1 (fun i => j.2 i.val)) := by
  induction jobs generalizing scratch with
  | nil => rfl
  | cons j js ih =>
    obtain ⟨n, write⟩ := j
    simp only [staged, ih, List.map_cons, Fin.isLt, if_true]

end GdnDot
