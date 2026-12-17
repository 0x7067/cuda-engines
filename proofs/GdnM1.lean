import Reduction

/-!
Qwen4 gated_deltanet_recurrent_m1_norm_fast_kernel. The old launch split
each value head into four CTAs. The last CTA read the BF16 intermediate
from global memory. The replacement keeps one column per thread and
passes the same BF16 round-trip through shared memory within one CTA.

Assume the same normalized Q/K, gates, rounded scalar operations, valid
disjoint buffers, and synchronization of producers with readers. F and B
can be FP32 and BF16 bit patterns. The proof never reassociates a sum or
reorders the operands of a multiply-add.
-/
namespace GdnM1

abbrev Index := Fin 128
abbrev Vec (X : Type) := Index → X

def channel (slice : Fin 4) (lane : Fin 32) : Index :=
  ⟨slice.val * 32 + lane.val, by omega⟩

def split (i : Index) : Fin 4 × Fin 32 :=
  (⟨i.val / 32, by omega⟩, ⟨i.val % 32, by omega⟩)

theorem coverage (i : Index) : channel (split i).1 (split i).2 = i := by
  apply Fin.ext
  simp only [channel, split]
  omega

theorem unique (slice : Fin 4) (lane : Fin 32) :
    split (channel slice lane) = (slice, lane) := by
  apply Prod.ext <;> apply Fin.ext <;> simp only [channel, split] <;> omega

-- Old warp w loaded and updated k = w, w+4, ... in a 128×32 tile.
-- Its lane l mapped to column slice*32+l. Thread i owns that entire
-- column now. Quotient and remainder recover every physical writer.
theorem state_address (head : Fin 32) (k i : Index) :
    let oldK := k.val % 4 + 4 * (k.val / 4)
    let oldV := (split i).1.val * 32 + (split i).2.val
    let offset := head.val * 16384 + k.val * 128 + i.val
    head.val * 16384 + oldV + oldK * 128 = offset ∧
    offset < 32 * 16384 ∧ offset / 16384 = head.val ∧
    offset / 128 % 128 = k.val ∧ offset % 128 = i.val := by
  dsimp only [split]
  omega

structure Ops (F B : Type) where
  zero : F
  mul : F → F → F
  sub : F → F → F
  add : F → F → F
  fma : F → F → F → F
  narrow : F → B
  widen : B → F
  invRms : F → F

structure Cell (F : Type) where
  state : F
  key : F
  query : F

variable {F B : Type} (op : Ops F B)

-- A streaming pass updates each cell immediately before its FMA.
def stream (update : Cell F → Cell F) (weight : Cell F → F) :
    List (Cell F) → F → List (Cell F) × F
  | [], acc => ([], acc)
  | c :: cs, acc =>
    let next := update c
    let rest := stream update weight cs (op.fma next.state (weight next) acc)
    (next :: rest.1, rest.2)

def dot (weight : Cell F → F) (cells : List (Cell F)) (acc : F) :=
  cells.foldl (fun s c => op.fma c.state (weight c) s) acc

-- Staging an entire shared tile before the dot gives exactly the same
-- cells and accumulator for arbitrary initial values and lengths.
theorem pass (update : Cell F → Cell F) (weight : Cell F → F)
    (cells : List (Cell F)) (acc : F) :
    stream op update weight cells acc =
      (cells.map update, dot op weight (cells.map update) acc) := by
  induction cells generalizing acc with
  | nil => rfl
  | cons c cs ih => rw [stream, ih]; rfl

def age (decay : F) (c : Cell F) := { c with state := op.mul c.state decay }
def correct (delta : F) (c : Cell F) := { c with state := op.fma c.key delta c.state }

def staged (decay beta value : F) (cells : List (Cell F)) : List F × B :=
  let aged := cells.map (age op decay)
  let mem := dot op Cell.key aged op.zero
  let delta := op.mul (op.sub value mem) beta
  let next := aged.map (correct op delta)
  (next.map Cell.state, op.narrow (dot op Cell.query next op.zero))

-- Preload rows 0..63, fetch 64..127 in the first pass. The second
-- half's stores can wait until after normalization because only the
-- accumulated output is read until the kernel returns.
def registers (decay beta value : F) (cells : List (Cell F)) : List F × B :=
  let loaded := cells.take 64 ++ cells.drop 64
  let (aged, mem) := stream op (age op decay) Cell.key loaded op.zero
  let delta := op.mul (op.sub value mem) beta
  let (next, out) := stream op (correct op delta) Cell.query aged op.zero
  let stores := next.map Cell.state
  (stores.take 64 ++ stores.drop 64, op.narrow out)

theorem column (decay beta value : F) (cells : List (Cell F)) :
    registers op decay beta value cells = staged op decay beta value cells := by
  simp only [registers, List.take_append_drop, pass, staged]

structure Head (F : Type) where
  state : Index → Vec F
  key : Vec F
  query : Vec F
  value : Vec F
  weight : Vec F
  gate : Vec F
  decay : F
  beta : F

def cells (h : Head F) (i : Index) : List (Cell F) :=
  (List.finRange 128).map fun k => ⟨h.state k i, h.key k, h.query k⟩

-- Preserve the lane's four sequential squares, the XOR reduction ending
-- at lane zero and the explicit BF16 conversion before multiplication.
def finish (h : Head F) (x : Vec F) : Vec B :=
  let sq := Reduction.warp op.add fun lane =>
    ([0, 1, 2, 3] : List (Fin 4)).foldl (fun acc j =>
      let v := x (channel j lane)
      op.fma v v acc) op.zero
  let inv := op.invRms sq
  fun i =>
    let wv := op.mul (h.weight i) (op.widen (op.narrow (op.mul (x i) inv)))
    op.narrow (op.mul wv (h.gate i))

def fourBlocks (h : Head F) :=
  let slice := fun (b : Fin 4) (lane : Fin 32) =>
    let i := channel b lane
    staged op h.decay h.beta (h.value i) (cells h i)
  let gather := fun i => slice (split i).1 (split i).2
  (fun i => (gather i).1, finish op h (fun i => op.widen (gather i).2))

def oneBlock (h : Head F) :=
  let thread := fun i => registers op h.decay h.beta (h.value i) (cells h i)
  (fun i => (thread i).1, finish op h (fun i => op.widen (thread i).2))

theorem head (h : Head F) : oneBlock op h = fourBlocks op h := by
  simp only [oneBlock, fourBlocks, coverage, column]

-- Per 30-layer token, count eliminated CTA launches within the grids,
-- completion atomics and the intermediate BF16 write plus reload. The
-- final output and the global FP32 state traffic are unchanged.
theorem work :
    let heads := 30 * 32
    heads * 4 - heads = 2880 ∧ heads * 4 = 3840 ∧
    heads * 128 * (2 + 2) = 491520 := by decide

end GdnM1
