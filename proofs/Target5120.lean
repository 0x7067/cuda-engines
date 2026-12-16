import Reduction

/-!
Two changes to Qwen3.8 run_target_layers, ffc24ed → 3f00280.
The register cache applies to each 5120-wide row of Gemma RMSNorm and
fused residual-add RMSNorm. The paired gate proof concerns T=1, where
the original launches both used bf16_linear_kernel.

Assume valid aligned buffers, no address overflow, nonaliasing input,
weight and output buffers, and the designated in-place residual. All
warps participate, both block barriers complete, and the next kernel
sees the writes. Use the same deterministic arithmetic operations in
both builds, including FMA contraction, division, rsqrt and BF16 casts.
These are source-level proofs. Compiler choices, dynamic memory traffic,
register spills, GPU time and other dispatch paths are outside the model.
-/
namespace Target5120

-- The strided loop in the original kernels, with an explicit stop test.
def walk (stride stop i : Nat) : List Nat :=
  if 0 < stride ∧ i < stop then i :: walk stride stop (i + stride) else []
termination_by stop - i
decreasing_by omega

-- Preserve order, including for non-associative floating-point updates.
theorem unroll {tid stride : Nat} (valid : tid < stride) (n : Nat) :
    walk stride (n * stride) tid = (List.range n).map (fun j => tid + j * stride) := by
  suffices ∀ count start, walk stride ((start+count)*stride) (tid + start*stride) =
      (List.range' start count).map (fun j => tid + j*stride) by
    simpa only [Nat.zero_add, Nat.zero_mul, Nat.add_zero, ← List.range_eq_range'] using this n 0
  intro count
  induction count with
  | zero =>
    intro start
    rw [Nat.add_zero start, walk, if_neg (by omega)]
    rfl
  | succ count ih =>
    intro start
    have hi := Nat.mul_le_mul_right stride (show start+1 ≤ start+(count+1) by omega)
    rw [Nat.succ_mul] at hi
    rw [walk, if_pos ⟨by omega, by omega⟩, List.range'_succ, List.map_cons,
        show start + (count+1) = start+1+count by omega,
        show tid + start*stride + stride = tid + (start+1)*stride by rw [Nat.succ_mul]; omega,
        ih]

def col (tid j : Nat) := tid + j * 256

theorem rms_loop {tid : Nat} (valid : tid < 256) :
    walk 256 5120 tid = (List.range 20).map (col tid) := unroll valid 20

-- Unique thread, register and token row for every element. Weights
-- have only a column index, irrespective of the token row.
theorem rms_index {t rows tid j : Nat} (token : t < rows) (thread : tid < 256) (reg : j < 20) :
    let i := t * 5120 + col tid j
    i < rows * 5120 ∧ i / 5120 = t ∧ i % 5120 = col tid j ∧
      i % 256 = tid ∧ i % 5120 / 256 = j := by
  dsimp [col]
  omega

theorem rms_cover {i : Nat} (inside : i < 5120) :
    i % 256 < 256 ∧ i / 256 < 20 ∧ col (i%256) (i/256) = i := by unfold col; omega

-- Flatten the worker assignments into one canonical issue order.
-- In the fused proof either kernel may interleave the threads arbitrarily.
def schedule := (List.range 256).flatMap (fun tid => (List.range 20).map (col tid))

theorem same_schedule : (List.range 256).flatMap (walk 256 5120) = schedule := by
  unfold schedule
  rw [List.flatMap_def, List.flatMap_def]
  exact congrArg List.flatten (List.map_congr_left fun _ m => rms_loop (List.mem_range.mp m))

theorem assigned : schedule.Nodup ∧ ∀ i, i ∈ schedule ↔ i < 5120 := by
  unfold schedule
  constructor
  · refine List.pairwise_flatMap.mpr ⟨?_, ?_⟩
    · intro t _
      refine List.pairwise_map.mpr (List.Pairwise.imp ?_ List.pairwise_lt_range)
      intro i j h
      unfold col
      omega
    · refine List.Pairwise.imp_of_mem ?_ List.pairwise_lt_range
      intro a b ha hb lt x hx y hy
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨k, _, rfl⟩ := List.mem_map.mp hy
      have va := List.mem_range.mp ha
      have vb := List.mem_range.mp hb
      unfold col
      omega
  · intro i
    simp only [List.mem_flatMap, List.mem_map, List.mem_range]
    constructor
    · rintro ⟨t, h, j, g, rfl⟩
      unfold col
      omega
    · intro h
      obtain ⟨a, b, c⟩ := rms_cover h
      exact ⟨_, a, _, b, c⟩

-- B can store BF16 bits and F binary32 bits. lift and bits model
-- __bfloat162float and bf16_bits_to_f32, respectively.
structure Ops (B F : Type) where
  lift : B → F
  bits : B → F
  round : F → B
  scalar : Nat → F
  add : F → F → F
  mul : F → F → F
  fma : F → F → F → F
  div : F → F → F
  rsqrt : F → F
  eps : F
  contract : Bool

variable {B F : Type} (o : Ops B F)

def accumulate (sum v : F) :=
  if o.contract then o.fma v v sum else o.add sum (o.mul v v)

def factor (weight : B) := o.add (o.bits weight) (o.scalar 1)

def originalSum (row : Nat → B) (tid : Nat) :=
  (walk 256 5120 tid).foldl (fun s i => accumulate o s (o.lift (row i))) (o.scalar 0)

-- The two local arrays values[20] and weights[20] paired by index.
def registers (row weight : Nat → B) (tid : Nat) :=
  (List.range 20).map fun j =>
    (o.lift (row (col tid j)), factor o (weight (col tid j)))

def cachedSum (row weight : Nat → B) (tid : Nat) :=
  (registers o row weight tid).foldl (fun s pair => accumulate o s pair.1) (o.scalar 0)

variable (row weight : Nat → B)

theorem lane_sum {tid : Nat} (valid : tid < 256) :
    originalSum o row tid = cachedSum o row weight tid := by
  rw [originalSum, rms_loop valid, cachedSum, registers, List.foldl_map, List.foldl_map]

-- Two levels of XOR shuffles (16,8,4,2,1). Lane zero of each of
-- eight warps publishes one sum. The remaining 24 lanes contribute zero.
def inverse (sums : Nat → F) :=
  let total := Reduction.block o.add (o.scalar 0) 8 (fun w lane => sums (32*w + lane.val))
  o.rsqrt (o.add (o.div total (o.scalar 5120)) o.eps)

theorem inverse_same :
    inverse o (originalSum o row) = inverse o (cachedSum o row weight) := by
  have eq : Reduction.partials o.add (o.scalar 0) 8
      (fun w lane => originalSum o row (32*w + lane.val)) =
      Reduction.partials o.add (o.scalar 0) 8
      (fun w lane => cachedSum o row weight (32*w + lane.val)) := by
    funext w
    unfold Reduction.partials
    split
    · apply congrArg (Reduction.warp o.add)
      funext lane
      exact lane_sum o row weight (by omega)
    · rfl
  unfold inverse Reduction.block
  rw [eq]

-- Multiplication is left-associated, with a single output cast.
def finish (v inv scale : F) := o.round (o.mul (o.mul v inv) scale)

-- The old second loop reads x or the updated residual from memory.
def originalNorm (post : Nat → B) (i : Nat) :=
  finish o (o.lift (post i)) (inverse o (originalSum o row)) (factor o (weight i))

def cachedNorm (tid : Nat) (j : Fin 20) :=
  let cache := registers o row weight tid
  let value := cache[j.val]'(by simp [cache, registers])
  finish o value.1 (inverse o (cachedSum o row weight)) value.2

theorem second_pass (post : Nat → B) {tid : Nat} (thread : tid < 256) (j : Fin 20)
    (same : ∀ i < 5120, post i = row i) :
    originalNorm o row weight post (col tid j.val) = cachedNorm o row weight tid j := by
  simp only [originalNorm, same (col tid j.val) (by unfold col; omega),
             inverse_same o row weight, cachedNorm, registers,
             List.getElem_map, List.getElem_range]

theorem plain {tid : Nat} (thread : tid < 256) (j : Fin 20) :
    originalNorm o row weight row (col tid j.val) = cachedNorm o row weight tid j :=
  second_pass o row weight row thread j (fun _ _ => rfl)

-- The value consumed by both sum and output is rounded to BF16 before
-- converting back to float. Retaining the unrounded sum would change it.
def combined (x residual : Nat → B) (i : Nat) :=
  o.round (o.add (o.lift (residual i)) (o.lift (x i)))

def store (x mem : Nat → B) (i : Nat) :=
  Reduction.write mem i (combined o x mem i)

-- Each in-place update reads the old residual at its own coordinate.
theorem once (x residual : Nat → B) (order : List Nat) (one : order.Nodup) (i : Nat) :
    order.foldl (store o x) residual i =
      if i ∈ order then combined o x residual i else residual i := by
  induction order generalizing residual with
  | nil => simp
  | cons j rest ih =>
    obtain ⟨fresh, distinct⟩ := List.nodup_cons.mp one
    rw [List.foldl_cons, ih _ distinct]
    by_cases eq : i = j
    · subst j
      simp [store, Reduction.write, fresh]
    · simp [store, Reduction.write, combined, eq]

theorem fused (x residual : Nat → B) {first second : List Nat}
    (a : first.Perm schedule) (b : second.Perm schedule)
    {tid : Nat} (thread : tid < 256) (j : Fin 20) :
    let value := combined o x residual
    let updated := first.foldl (store o x) residual
    updated = second.foldl (store o x) residual ∧
    originalNorm o value weight updated (col tid j.val) = cachedNorm o value weight tid j := by
  have post (order : List Nat) (p : order.Perm schedule) (i : Nat) :
      order.foldl (store o x) residual i =
        if i < 5120 then combined o x residual i else residual i := by
    rw [once o x residual _ (p.nodup_iff.mpr assigned.1)]
    simp only [p.mem_iff, assigned.2]
  constructor
  · funext i
    exact (post first a i).trans (post second b i).symm
  · apply second_pass o _ _ _ thread j
    intro i hi
    rw [post first a, if_pos hi]

-- GDN gate A is false, B is true. Four warps per CTA, 24 CTAs.
-- The paired kernel subtracts 48 when selecting the second matrix.
def route (cta warp : Nat) : Bool × Nat :=
  let raw := cta*4 + warp
  if raw ≥ 48 then (true, raw - 48) else (false, raw)

def gateCTA (side : Bool) (r : Nat) := (if side then 12 else 0) + r/4
def gateThread (r lane : Nat) := r%4*32 + lane

theorem gate_thread {cta tid : Nat} (block : cta < 24) (thread : tid < 128) :
    let key := route cta (tid/32)
    key.2 < 48 ∧ gateCTA key.1 key.2 = cta ∧ gateThread key.2 (tid%32) = tid := by
  dsimp only [route]
  split <;> simp [gateCTA, gateThread] <;> omega

-- In particular lane zero is a unique writer for all 96 outputs.
theorem gate_cover (side : Bool) {r lane : Nat} (valid : r < 48) (hl : lane < 32) :
    let cta := gateCTA side r
    let tid := gateThread r lane
    cta < 24 ∧ tid < 128 ∧ tid % 32 = lane ∧ route cta (tid/32) = (side, r) := by
  cases side <;> simp [route, gateCTA, gateThread] <;> split <;> simp <;> omega

-- One uint4 holds four BF16 pairs. Each lane visits 20 uint4 indices
-- in ascending steps of 32. The x component precedes y in the FMAs.
def kcol (lane q pair half : Nat) := (lane + q*32)*8 + pair*2 + half

theorem gate_loop (lane : Fin 32) :
    walk 32 (5120/8) lane.val = (List.range 20).map (fun q => lane.val + q*32) :=
  unroll lane.isLt 20

theorem gate_index {lane q pair half r : Nat} (hl : lane < 32) (hq : q < 20)
    (hp : pair < 4) (hh : half < 2) (hr : r < 48) :
    let k := kcol lane q pair half
    k < 5120 ∧ r*5120 + k < 48*5120 ∧ k/8%32 = lane ∧
      k/256 = q ∧ k/2%4 = pair ∧ k%2 = half := by
  dsimp [kcol]
  omega

theorem gate_k_cover {k : Nat} (valid : k < 5120) :
    k/8%32 < 32 ∧ k/256 < 20 ∧ k/2%4 < 4 ∧ k%2 < 2 ∧
      kcol (k/8%32) (k/256) (k/2%4) (k%2) = k := by
  unfold kcol
  omega

-- The original and paired cases share this exact bf16_linear_kernel
-- body at M=1. The row offset applies only to the selected weight.
def packet (x w : Nat → B) (r : Nat) (sum : F) (i : Nat) :=
  (List.range 4).foldl (fun acc j =>
    let k := i*8 + j*2
    let first := o.fma (o.lift (x k)) (o.lift (w (r*5120 + k))) acc
    o.fma (o.lift (x (k+1))) (o.lift (w (r*5120 + k+1))) first) sum

def gate (x w : Nat → B) (r : Nat) :=
  o.round (Reduction.warp o.add fun lane =>
    (walk 32 (5120/8) lane.val).foldl (packet o x w r) (o.scalar 0))

-- List the (destination, BF16 value) stores in grid and warp order.
-- Physical CTA issue order is irrelevant because the writers are unique.
variable (x : Nat → B) (weights : Bool → Nat → B)

def emit (dst : Bool × Nat) := (dst, gate o x (weights dst.1) dst.2)

def single (side : Bool) :=
  (List.range ((48+3)/4)).map fun cta =>
    (List.range 4).map fun warp => emit o x weights (side, cta*4+warp)

def paired :=
  (List.range 24).map fun cta =>
    (List.range 4).map fun warp => emit o x weights (route cta warp)

theorem gdn_exact :
    paired o x weights = single o x weights false ++ single o x weights true := by
  unfold paired single
  rw [show 24 = 12 + 12 by rfl, List.range_add, List.map_append, List.map_map]
  have append_eq {A : Type} {a b c d : List A} (e : a = c) (f : b = d) : a ++ b = c ++ d := by
    rw [e, f]
  apply append_eq
  · apply List.map_congr_left
    intro cta hc
    apply List.map_congr_left
    intro warp hw
    have block := List.mem_range.mp hc
    have localWarp := List.mem_range.mp hw
    rw [route, if_neg (by omega)]
  · apply List.map_congr_left
    intro cta _
    apply List.map_congr_left
    intro warp _
    simp only [Function.comp_apply, route, if_pos (by omega : (12+cta)*4 + warp ≥ 48)]
    rw [show (12+cta)*4 + warp - 48 = cta*4 + warp by omega]

-- Source-level global loads per thread. The first pass reads x and
-- optionally the residual. The generic second pass reads the weight
-- and x (or the updated residual). Caching moves the weight read into
-- the first pass and eliminates only the reread of the value.
def loads (cached fused : Bool) (visits : Nat) :=
  let inputs := if fused then 2 else 1
  if cached then visits * (inputs + 1) else visits * inputs + visits * 2

theorem fewer_loads {tid : Nat} (thread : tid < 256) (addResidual : Bool) :
    loads false addResidual (walk 256 5120 tid).length =
      loads true addResidual (registers o row weight tid).length + 20 := by
  rw [rms_loop thread]
  cases addResidual <;> simp [loads, registers]

-- run_target_layers has 64 input norms (the first plain), 64 fused
-- post norms and one fused final norm. Counts exclude draft layers.
def normLoads (cached : Bool) (tokens : Nat) :=
  tokens * 256 * (loads cached false 20 + (63+64+1) * loads cached true 20)

theorem target_loads (tokens : Nat) :
    normLoads false tokens = tokens * 2636800 ∧ normLoads true tokens = tokens * 1976320 ∧
    2 * normLoads false tokens = 2 * normLoads true tokens + tokens * 1320960 := by
  simp only [normLoads, loads, Bool.false_eq_true, if_false, if_true]
  omega

-- Each of 48 GDN layers issues one paired projection kernel in place of
-- two singles, or one node instead of two in a captured graph. Each lane
-- still reads two uint4s (input and weight) on each of its 20 visits.
def gateGrids (together : Bool) :=
  if together then [(paired o x weights).length]
  else [(single o x weights false).length, (single o x weights true).length]

def gateBytes (together : Bool) (lane : Fin 32) :=
  48 * (gateGrids o x weights together).sum * 128 * (walk 32 (5120/8) lane.val).length * 2 * 16

theorem gate_work (lane : Fin 32) :
    let grids := gateGrids o x weights
    let bytes := fun flag => gateBytes o x weights flag lane
    48 * (grids false).length = 96 ∧ 48 * (grids true).length = 48 ∧
    48 * (grids false).sum = 1152 ∧ 48 * (grids true).sum = 1152 ∧
    bytes false = 94371840 ∧ bytes true = bytes false := by
  simp [gateBytes, gateGrids, gate_loop lane, paired, single]

end Target5120
