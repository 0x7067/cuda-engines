import Std

/-!
Qwen4 QSA indexer rollback, per full-attention layer. K is a raw key
vector and V a compressed key. The compressor receives the four keys in
order and the M-RoPE coordinates of the first row. The argument works
for any deterministic compressor, including a rounded implementation.
Positions use mathematical integers, assuming the device indices and
offsets fit. The live state excludes unfinished compressed blocks and
tail slots past the current remainder.
-/
namespace Position

abbrev Coord := Int × Int × Int
abbrev Row (K : Type) := K × Coord
abbrev Block (K : Type) := Coord × K × K × K × K

structure Cache (K V : Type) where
  compressed : Nat → V
  tail : Nat → Row K

variable {K V : Type}

-- resolve_token_pos in decode mode. The image prefix itself may contain
-- arbitrary triples with different temporal, height and width components.
def resolve (start offset : Nat) (delta : Int) : Coord :=
  let p := (start : Int) + (offset : Int) + delta
  (p, p, p)

theorem shift (start offset n : Nat) (delta : Int) :
    resolve (start + offset) n delta = resolve start (offset + n) delta := by
  simp [resolve, Int.add_assoc]

def extend (prior : Nat → Row K) (start : Nat) (keys : Nat → K) (delta : Int) :
    Nat → Row K :=
  fun p => if p < start then prior p else (keys (p - start), resolve p 0 delta)

def group (rows : Nat → Row K) (b : Nat) : Block K :=
  ((rows (4*b)).2, (rows (4*b)).1, (rows (4*b+1)).1,
   (rows (4*b+2)).1, (rows (4*b+3)).1)

theorem group_eq {x y : Nat → Row K} (b : Nat)
    (h : ∀ p, 4*b ≤ p → p < 4*b + 4 → x p = y p) : group x b = group y b := by
  unfold group
  rw [h (4*b) (by omega) (by omega), h (4*b+1) (by omega) (by omega),
      h (4*b+2) (by omega) (by omega), h (4*b+3) (by omega) (by omega)]

def Valid (compress : Block K → V) (rows : Nat → Row K) (n : Nat) (c : Cache K V) : Prop :=
  (∀ b, b < n / 4 → c.compressed b = compress (group rows b)) ∧
  (∀ j, j < n % 4 → c.tail j = rows (4*(n/4) + j))

-- One independent serial decode step. The fourth key closes a block
-- using the position saved with its first key, even across an image edge.
def step (compress : Block K → V) (c : Cache K V) (p : Nat) (x : Row K) : Cache K V :=
  { compressed := fun b =>
      if p % 4 = 3 ∧ b = p / 4 then
        compress ((c.tail 0).2, (c.tail 0).1, (c.tail 1).1, (c.tail 2).1, x.1)
      else c.compressed b
    tail := fun j => if p % 4 < 3 ∧ j = p % 4 then x else c.tail j }

def serial (compress : Block K → V) (rows : Nat → Row K) (start : Nat)
    (c : Cache K V) : Nat → Cache K V
  | 0 => c
  | n+1 => step compress (serial compress rows start c n) (start+n) (rows (start+n))

variable {f : Block K → V} {prior : Nat → Row K} {s : Nat} {c : Cache K V}

theorem step_valid (h : Valid f prior s c) :
    Valid f prior (s+1) (step f c s (prior s)) := by
  constructor
  · intro b hb
    simp only [step]
    split
    · next eq =>
      rw [eq.2, h.2 0 (by omega), h.2 1 (by omega), h.2 2 (by omega)]
      unfold group
      rw [Nat.add_zero, show 4*(s/4)+3 = s by omega]
    · exact h.1 b (by omega)
  · intro j hj
    simp only [step]
    split
    · congr 1
      omega
    · rw [h.2 j (by omega)]
      congr 1
      omega

theorem serial_valid (h : Valid f prior s c) (n : Nat) :
    Valid f prior (s+n) (serial f prior s c n) := by
  induction n with
  | zero => exact h
  | succ n ih => exact step_valid ih

theorem from_zero (compress : Block K → V) (rows : Nat → Row K) (initial : Cache K V)
    (n : Nat) : Valid compress rows n (serial compress rows 0 initial n) := by
  have empty : Valid compress rows 0 initial := by simp [Valid]
  simpa using serial_valid empty n

-- load_k and get_pos3 in qsa_indexer_k_compress_kernel. A group that
-- straddles the start of this call reads the old tail by physical slot.
def load (c : Cache K V) (s : Nat) (raw : Nat → K) (d : Int) (p : Nat) : Row K :=
  if p < s then c.tail (p % 4) else (raw (p-s), resolve s (p-s) d)

-- The kernel produces blocks [s/4, (s+n)/4) from its input state, then
-- commits the new tail rows. Slots carried over from the input stay put.
def kernel (compress : Block K → V) (c : Cache K V) (s n : Nat)
    (raw : Nat → K) (d : Int) : Cache K V :=
  { compressed := fun b =>
      if s/4 ≤ b ∧ b < (s+n)/4 then compress (group (load c s raw d) b)
      else c.compressed b
    tail := fun j =>
      let p := 4*((s+n)/4) + j
      if j < (s+n)%4 ∧ s ≤ p then load c s raw d p else c.tail j }

variable {raw keys : Nat → K} {n : Nat}

theorem load_eq (h : Valid f prior s c) (d : Int) (same : ∀ i, i < n → raw i = keys i)
    (p : Nat) (lo : 4*(s/4) ≤ p) (hi : p < s+n) :
    load c s raw d p = extend prior s keys d p := by
  by_cases old : p < s
  · simp only [load, extend, if_pos old]
    rw [h.2 (p%4) (by omega), show 4*(s/4) + p%4 = p by omega]
  · simp only [load, extend, if_neg old, same (p-s) (by omega)]
    rw [← Nat.add_zero (p-s), ← shift, show s + (p-s) = p by omega]

theorem extend_valid (h : Valid f prior s c) (target : Nat → K) (d : Int) :
    Valid f (extend prior s target d) s c := by
  constructor
  · intro b hb
    rw [h.1 b hb]
    congr 1
    apply group_eq
    intro p _ hp
    simp [extend, show p < s by omega]
  · intro j hj
    simp [extend, show 4*(s/4) + j < s by omega, h.2 j hj]

theorem kernel_valid (h : Valid f prior s c) (d : Int) (same : ∀ i, i < n → raw i = keys i) :
    Valid f (extend prior s keys d) (s+n) (kernel f c s n raw d) := by
  constructor
  · intro b hb
    simp only [kernel]
    split
    · congr 1
      apply group_eq
      intro p lo hi
      exact load_eq h d same p (by omega) (by omega)
    · exact (extend_valid h keys d).1 b (by omega)
  · intro j hj
    simp only [kernel]
    split
    · exact load_eq h d same _ (by omega) (by omega)
    · rw [(extend_valid h keys d).2 j (by omega)]
      congr 1
      omega

-- The old verifier restored the saved tail before replay. Compressing
-- with commit_tail=false produces exactly this intermediate state.
-- Writes start at s/4, so the original complete groups are still live.
def restore (compress : Block K → V) (c : Cache K V) (s tested : Nat)
    (raw : Nat → K) (d : Int) : Cache K V :=
  { kernel compress c s tested raw d with tail := c.tail }

theorem restore_valid (h : Valid f prior s c) (tested : Nat) (captured : Nat → K) (d : Int) :
    Valid f prior s (restore f c s tested captured d) := by
  refine ⟨?_, h.2⟩
  intro b hb
  simp only [restore, kernel, if_neg (by omega : ¬ (s/4 ≤ b ∧ b < (s+tested)/4))]
  exact h.1 b hb

-- launch_commit_qsa_indexer_tail dispatches one warp per new live slot.
-- Warp y writes slot tail-count+y from row n-count+y. The accepted length
-- n includes the anchor. Each layer uses an independent fixed-stride slice.
def commitTail (saved : Cache K V) (s n : Nat) (raw : Nat → K) (d : Int) : Cache K V :=
  let tail := (s+n)%4
  let count := min tail n
  { saved with tail := fun j =>
      if tail-count ≤ j ∧ j < tail then
        let t := n-count + (j-(tail-count))
        (raw t, resolve s t d)
      else saved.tail j }

theorem commit_slot (s n j : Nat) :
    let tail := (s+n)%4
    let count := min tail n
    let p := 4*((s+n)/4) + j
    let y := j-(tail-count)
    (tail-count ≤ j ∧ j < tail ↔ j < tail ∧ s ≤ p) ∧
    (j < tail ∧ s ≤ p → y < count ∧ tail-count+y = j ∧ n-count+y = p-s ∧ p-s < n) := by
  dsimp only
  omega

-- Each launched lane copies a uint2 (four BF16 values) from the last
-- 128 elements of a 640-wide row. Check the actual stride of eight rows
-- per layer, including short verifications, in both flattened addresses.
theorem commit_access (s n tested layer y lane : Nat) (le : n ≤ tested)
    (limit : tested ≤ 8) (warp : y < min ((s+n)%4) n) (thread : lane < 32) :
    let tail := (s+n)%4
    let count := min tail n
    let t := n-count + y
    let j := tail-count + y
    let src := (layer*8 + t)*640 + 512 + 4*lane
    let dst := (layer*4 + j)*128 + 4*lane
    t < n ∧ t < 8 ∧ j < tail ∧ j < 4 ∧ s+t = 4*((s+n)/4)+j ∧
      src/640 = layer*8+t ∧ (src+3)/640 = layer*8+t ∧
      dst/128 = layer*4+j ∧ (dst+3)/128 = layer*4+j := by
  dsimp only
  omega

theorem commit_tail_eq (compress : Block K → V) (saved : Cache K V)
    (s n : Nat) (raw : Nat → K) (d : Int) :
    (commitTail saved s n raw d).tail = (kernel compress saved s n raw d).tail := by
  funext j
  simp only [commitTail, kernel, (commit_slot s n j).1]
  split
  · next h =>
    rw [((commit_slot s n j).2 h).2.2.1]
    simp only [load, if_neg (Nat.not_lt.mpr h.2)]
  · rfl

-- The same block inputs (old tail, raw keys and M-RoPE coordinates)
-- were compressed during verification. Even the unused slots and stale
-- later blocks match the old restore-and-replay path, without assuming
-- anything about the values of the rejected rows.
theorem commit_eq_replay (compress : Block K → V) (cache : Cache K V)
    (s n tested : Nat) (le : n ≤ tested) (raw : Nat → K) (d : Int) :
    let saved := restore compress cache s tested raw d
    commitTail saved s n raw d = kernel compress saved s n raw d := by
  simp only [commitTail, kernel, Cache.mk.injEq]
  constructor
  · funext b
    by_cases hit : s/4 ≤ b ∧ b < (s+n)/4
    · have larger : s/4 ≤ b ∧ b < (s+tested)/4 := by omega
      simp only [commitTail, restore, kernel, if_pos hit, if_pos larger]
      rfl
    · simp only [commitTail, kernel, if_neg hit]
  · exact commit_tail_eq compress _ s n raw d

-- When every row is accepted the old verifier skipped replay entirely.
theorem commit_eq_full (compress : Block K → V) (cache : Cache K V)
    (s n : Nat) (raw : Nat → K) (d : Int) :
    commitTail (restore compress cache s n raw d) s n raw d =
      kernel compress cache s n raw d := by
  exact congrArg (Cache.mk (kernel compress cache s n raw d).compressed)
    (commit_tail_eq compress cache s n raw d)

-- Ten full layers. Count only changed CUDA copies and kernel launches,
-- including graph nodes. Previously: two backups, ten raw QK copies,
-- plus two restores and two replay kernels per layer on rejection.
-- Bound the new payload even against the raw QK copies alone, excluding
-- old tail writes and restore traffic. Neither count measures elapsed time.
theorem commit_work (s n tested : Nat) (pos : 0 < n) (le : n ≤ tested) :
    let count := min ((s+n)%4) n
    let before := 2 + 10 + if n < tested then 10*(2+2) else 0
    let after := if count = 0 then 0 else 1
    (if n < tested then 51 else 11) ≤ before - after ∧
    10*count*(128*2+3*4) < 10*tested*(640*2) := by
  dsimp only
  split <;> split <;> omega

def LiveEq (n : Nat) (a b : Cache K V) : Prop :=
  (∀ i, i < n/4 → a.compressed i = b.compressed i) ∧
  (∀ j, j < n%4 → a.tail j = b.tail j)

theorem live_eq {other : Cache K V} (h : Valid f prior s c) (g : Valid f prior s other) :
    LiveEq s c other :=
  ⟨fun i hi => (h.1 i hi).trans (g.1 i hi).symm,
   fun j hj => (h.2 j hj).trans (g.2 j hj).symm⟩

theorem commit_serial (h : Valid f prior s c) (d : Int)
    (same : ∀ i, i < n → raw i = keys i) (tested more : Nat) (le : n ≤ tested) :
    let rows := extend prior s keys d
    let saved := restore f c s tested raw d
    LiveEq (s+n+more)
      (serial f rows (s+n) (commitTail saved s n raw d) more)
      (serial f rows s c (n+more)) := by
  dsimp only
  rw [commit_eq_replay f c s n tested le raw d]
  apply live_eq (serial_valid (kernel_valid (restore_valid h tested raw d) d same) more)
  rw [Nat.add_assoc]
  exact serial_valid (extend_valid h keys d) (n+more)

-- Verify n accepted inputs plus one or more rejected inputs, restore
-- the saved tail, replay n raw rows and continue serially. The sole key
-- comparison concerns the accepted prefix. The rejected raw keys may
-- differ arbitrarily from the actual future. Set more = 0 to compare
-- immediately after rejection, or continue through later block closures.
theorem partial_rejection (h : Valid f prior s c) (d : Int)
    (same : ∀ i, i < n → raw i = keys i) (extra more : Nat) :
    let rows := extend prior s keys d
    let saved := restore f c s (n+1+extra) raw d
    let replay := kernel f saved s n raw d
    LiveEq (s+n+more)
      (serial f rows (s+n) replay more)
      (serial f rows s c (n+more)) := by
  have saved := restore_valid h (n+1+extra) raw d
  have replay := kernel_valid saved d same
  apply live_eq (serial_valid replay more)
  rw [Nat.add_assoc]
  exact serial_valid (extend_valid h keys d) (n+more)

-- Expose the compressor's inputs with id. An omitted nonzero delta
-- changes the first live tail position and the position argument for
-- a directly replayed whole group, independently of the key values.
theorem omitted_delta (cache : Cache K (Block K)) (b : Nat) (captured : Nat → K)
    (d : Int) (nz : d ≠ 0) :
    ((kernel id cache (4*b) 1 captured d).tail 0).2 ≠
      ((kernel id cache (4*b) 1 captured 0).tail 0).2 ∧
    ((kernel id cache (4*b) 4 captured d).compressed b).1 ≠
      ((kernel id cache (4*b) 4 captured 0).compressed b).1 := by
  have diff : resolve (4*b) 0 d ≠ resolve (4*b) 0 0 := by
    intro eq
    have e := congrArg Prod.fst eq
    simp only [resolve] at e
    omega
  have tail : (4*b+1)/4 = b := by omega
  have len : (4*b+1)%4 = 1 := by omega
  have beginBlock : 4*b/4 = b := by omega
  have endBlock : (4*b+4)/4 = b+1 := by omega
  simp [kernel, group, load, tail, len, beginBlock, endBlock, diff]

-- test_serving uses a 4x8 image grid. The 32 rows advance M-RoPE by
-- eight positions, so the first decode row at logical 2052 uses 2028.
theorem image_grid :
    resolve 2052 0 (8-32) = (2028, 2028, 2028) ∧
    resolve 2052 0 0 = (2052, 2052, 2052) ∧
    2052 / 4 = 513 ∧ 2052 % 4 = 0 := by decide

end Position
