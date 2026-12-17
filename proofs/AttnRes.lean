import Std

/-!
Inkling attn_res_kernel, H = 2304, 256 threads, two to five sources.
Each row fixes one token and one query. The unchanged block reductions,
inverse RMS and softmax are deterministic functions of all lane inputs.
No associativity, real-number identities or rounding assumptions are used.
Assume stable inputs, valid strides, disjoint output, complete barriers and
the same operation semantics in both builds. The counts below are at source
level. Register allocation, DRAM traffic and elapsed time require measurement.
-/
namespace AttnRes

abbrev Lane := Fin 256

def walk (d : Nat) : List Nat :=
  if d < 2304 then d :: walk (d + 256) else []
termination_by 2304 - d

def col (t : Lane) (j : Nat) := t.val + 256 * j

theorem unroll (t : Lane) :
    walk t.val = (List.range 9).map (col t) := by
  iterate 9 rw [walk, if_pos (by omega)]
  rw [walk, if_neg (by omega)]
  rfl

theorem index (t : Lane) {j : Nat} (hj : j < 9) :
    col t j < 2304 ∧ col t j % 256 = t.val ∧ col t j / 256 = j := by
  unfold col
  omega

theorem cover {d : Nat} (hd : d < 2304) :
    d / 256 < 9 ∧ col ⟨d % 256, by omega⟩ (d / 256) = d := by
  simp only [col]
  omega

-- B and F can be the raw BF16 and FP32 bit patterns, respectively.
structure Ops (B F : Type) where
  zero : F
  lift : B → F
  cast : F → B
  add : F → F → F
  mul : F → F → F
  fma : F → F → F → F
  probs : (Lane → List (F × F)) → Nat → F
  invRms : (Lane → F) → F

structure Row (B F : Type) where
  nStack : Nat
  stack : Nat → Nat → B
  last : Nat → B
  addend : Option (Nat → B)
  query : Nat → F

variable {B F : Type} (o : Ops B F) (r : Row B F)

def tailValue (d : Nat) :=
  let x := o.lift (r.last d)
  match r.addend with
  | none => x
  | some a => o.add x (o.lift (a d))

def read (n d : Nat) :=
  if n < r.nStack then o.lift (r.stack n d) else tailValue o r d

-- cache[n][j] retains the FP32 value, including an optional last-row add.
def cache (t : Lane) (n j : Nat) :=
  let d := col t j
  if n + 1 < r.nStack + 1 then o.lift (r.stack n d) else tailValue o r d

theorem load_exact (t : Lane) (n j : Nat) :
    cache o r t n j = read o r n (col t j) := by
  simp [cache, read]

def score (q x : Nat → F) (ds : List Nat) :=
  ds.foldl (fun acc d => (o.fma (x d) (x d) acc.1, o.fma (q d) (x d) acc.2))
    (o.zero, o.zero)

def oldScores (t : Lane) := (List.range (r.nStack + 1)).map fun n =>
  score o r.query (read o r n) (walk t.val)

def savedScores (t : Lane) := (List.range (r.nStack + 1)).map fun n =>
  score o (r.query ∘ col t) (cache o r t n) (List.range 9)

theorem scores : oldScores o r = savedScores o r := by
  funext t
  simp only [oldScores, savedScores, score, unroll, List.foldl_map, Function.comp_apply,
    load_exact]

def mix (count : Nat) (p x : Nat → F) :=
  (List.range count).foldl (fun a n => o.fma (p n) (x n) a) o.zero

def original (d : Nat) :=
  mix o (r.nStack + 1) (o.probs (oldScores o r)) (fun n => read o r n d)

-- The list keeps (column, mixture), in register order, for one thread.
def registers (t : Lane) := (List.range 9).map fun j =>
  (col t j, mix o (r.nStack + 1) (o.probs (savedScores o r)) (fun n => cache o r t n j))

def raw (t : Lane) := (walk t.val).map (fun d => (d, original o r d))

theorem raw_exact : raw o r = registers o r := by
  funext t
  simp only [raw, original, registers, unroll, scores, load_exact, List.map_map,
    Function.comp_def]

-- The original kernel recomputes the entire mixture after this RMS pass.
def originalSq (t : Lane) :=
  (walk t.val).foldl (fun a d => o.fma (original o r d) (original o r d) a) o.zero

def savedSq (t : Lane) :=
  (registers o r t).foldl (fun a p => o.fma p.2 p.2 a) o.zero

theorem squared_exact : originalSq o r = savedSq o r := by
  funext t
  rw [savedSq, ← raw_exact, raw, List.foldl_map]
  rfl

def write (w : Nat → B) (s : Lane → F) (xs : Lane → List (Nat × F)) (t : Lane) :=
  (xs t).map fun (d, x) => (d, o.cast (o.mul (o.mul x (o.invRms s)) (o.lift (w d))))

theorem normalized_exact (w : Nat → B) :
    write o w (originalSq o r) (raw o r) = write o w (savedSq o r) (registers o r) := by
  rw [squared_exact, raw_exact]

-- Count accesses to stack/last/addend and FMAs for the mixture only.
-- Scoring, square accumulation and final conversion are unchanged.
structure Call where
  sources : Nat
  queries : Nat
  addend : Bool
  norm : Bool

def reads (cached : Bool) (c : Call) :=
  2304 * c.queries * (c.sources + c.addend.toNat) * (if cached then 1 else 2 + c.norm.toNat)

def fmas (cached : Bool) (c : Call) :=
  2304 * c.queries * c.sources * (if cached then 1 else 1 + c.norm.toNat)

-- Visit order 0..5, three passes through 6..17, 18..23. The last
-- visit writes a single normalized query. The first visit of pass 1
-- also computes the reusable prelude destination.
def calls (v : Nat) : List Call :=
  let loop := 18 ≤ v && v < 42
  let i := if loop then 6 + (v - 18) % 12 else if v < 18 then v else v - 24
  let n := 2 + i / 6
  let q := if i % 6 = 4 then 3 else 1
  (if v = 18 then [⟨2, 1, false, false⟩] else []) ++
  (if loop then [⟨2, 4, false, false⟩] else []) ++
  [⟨n, 1, i % 6 != 0, !loop⟩] ++
  (if v = 17 ∨ v = 29 then [] else [⟨n, q, false, v < 18 || 41 ≤ v⟩])

def schedule := (List.range 48).flatMap calls

set_option maxRecDepth 4096 in
theorem target_work :
    schedule.length = 119 ∧ schedule.all (fun c => 2 ≤ c.sources && c.sources ≤ 5) = true ∧
    (schedule.map (reads false)).sum - (schedule.map (reads true)).sum = 1921536 ∧
    (schedule.map (fmas false)).sum - (schedule.map (fmas true)).sum = 451584 := by decide

end AttnRes
