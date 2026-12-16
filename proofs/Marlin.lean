import Packing

/-!
Repacking an already quantized N × K matrix in qwen/src/marlin_layout.cpp.
Offsets below count codes (one nibble or byte), words, or 16-bit scales
as indicated. Assume little-endian, correctly sized, aligned, disjoint
buffers, no integer overflow and successful launch and completion of workers.
This covers the layout and per-element arithmetic. Floating-point GEMM
accumulation and conversion of original model weights are separate.
-/
namespace Marlin

-- parallel_n_tiles uses workers = 1 for the serial path. A successful
-- launch of each worker schedules each of the N / 16 row tiles once.
def boundary (tiles workers w : Nat) := tiles * w / workers

def assigned (tiles workers t w : Nat) :=
  w < workers ∧ boundary tiles workers w ≤ t ∧ t < boundary tiles workers (w+1)

theorem boundary_mono {tiles workers a b : Nat} (pos : 0 < workers) (h : a ≤ b) :
    boundary tiles workers a ≤ boundary tiles workers b :=
  (Nat.div_le_iff_le_mul pos).2 (Nat.le_trans (Nat.mul_le_mul_left tiles h)
    ((Nat.div_le_iff_le_mul pos).1 (Nat.le_refl _)))

theorem assigned_lt {tiles workers t w : Nat} (a : assigned tiles workers t w) : t < tiles := by
  have pos : 0 < workers := Nat.zero_lt_of_lt a.1
  have top := Nat.lt_of_lt_of_le a.2.2 (boundary_mono pos (Nat.succ_le_of_lt a.1))
  simpa [boundary, Nat.mul_div_cancel _ pos] using top

theorem worker_partition {workers tiles t : Nat} (pos : 0 < workers) (valid : t < tiles) :
    ∃ w, assigned tiles workers t w ∧ ∀ v, assigned tiles workers t v → w = v := by
  have seek : ∀ n, t < boundary tiles workers n →
      ∃ w, w < n ∧ boundary tiles workers w ≤ t ∧ t < boundary tiles workers (w+1) := by
    intro n
    induction n with
    | zero => simp [boundary]
    | succ n ih =>
      intro top
      by_cases e : t < boundary tiles workers n
      · obtain ⟨w, h, a, b⟩ := ih e
        exact ⟨w, by omega, a, b⟩
      · exact ⟨n, by omega, by omega, top⟩
  obtain ⟨w, h, a, b⟩ := seek workers (by simpa [boundary, Nat.mul_div_cancel _ pos] using valid)
  refine ⟨w, ⟨h, a, b⟩, ?_⟩
  rintro v ⟨_, c, d⟩
  by_cases lt : w < v
  · exact False.elim ((Nat.not_lt_of_le c) (Nat.lt_of_lt_of_le b (boundary_mono pos lt)))
  by_cases gt : v < w
  · exact False.elim ((Nat.not_lt_of_le a) (Nat.lt_of_lt_of_le d (boundary_mono pos gt)))
  omega

def stage (K n k : Nat) := n / 16 * (K / 64) + k / 64

-- Four 32-bit words per uint4. W4 uses 32 uint4s in each stage. W8
-- uses a second set of 32 for the upper eight rows.
def word4 (K n k : Nat) :=
  (stage K n k * 32 + Packing.lane (n % 16) (k % 64)) * 4 +
    2 * (n % 16 / 8) + (k % 64) / 32

def word8 (K n k : Nat) :=
  (stage K n k * 64 + 32 * (n % 16 / 8) + Packing.lane (n % 16) (k % 64)) * 4 +
    (k % 64) / 16

def index4 (K n k : Nat) := word4 K n k * 8 + Packing.nibble (k % 64)
def index8 (K n k : Nat) := word8 K n k * 4 + Packing.byte (k % 64)
def scaleIndex (K n g : Nat) := (n / 16 * (K / 128) + g) * 16 + n % 16

-- Generic row-major outer index. A valid column implies a nonzero stride.
theorem linear {rows cols i j : Nat} (row : i < rows) (col : j < cols) :
    i*cols + j < rows*cols ∧ (i*cols+j) / cols = i ∧ (i*cols+j) % cols = j := by
  have upper := Nat.mul_le_mul_right cols row
  rw [Nat.succ_mul] at upper
  refine ⟨by omega, ?_, ?_⟩
  · rw [Nat.mul_comm i, Nat.mul_add_div (by omega : 0 < cols), Nat.div_eq_of_lt col, Nat.add_zero]
  · rw [Nat.mul_comm i, Nat.mul_add_mod, Nat.mod_eq_of_lt col]

def expand (K tile : Nat) (rc : Nat × Nat) :=
  (tile / (K / 64) * 16 + rc.1, tile % (K / 64) * 64 + rc.2)

def from4 (K word slot : Nat) :=
  expand K (word / 128) (Packing.unpack4 (word % 128) slot)

def from8 (K word slot : Nat) :=
  expand K (word / 256) (Packing.unpack8 (word % 256) slot)

def unpack4 (K i : Nat) := from4 K (i / 8) (i % 8)
def unpack8 (K i : Nat) := from8 K (i / 4) (i % 4)
def unscale (K i : Nat) :=
  (i / 16 / (K / 128) * 16 + i % 16, i / 16 % (K / 128))

variable {N K n k g : Nat}

structure Shape (N K : Nat) : Prop where
  rows : N % 16 = 0
  cols : K % 128 = 0

theorem stageExtent (s : Shape N K) : 1024 * (N/16 * (K/64)) = N*K := by
  obtain ⟨hn,hk⟩ := s
  calc
    _ = (N/16*16) * (K/64*64) := by
      rw [show (1024 : Nat) = 16 * 64 by rfl]
      ac_rfl
    _ = _ := by rw [show N/16*16 = N by omega, show K/64*64 = K by omega]

theorem scaleExtent (s : Shape N K) : N*(K/128) = N/16 * (K/128) * 16 := by
  have := s.rows
  calc
    _ = (N/16*16) * (K/128) := by rw [show N/16*16 = N by omega]
    _ = _ := by ac_rfl

theorem ordinal4 (K n k : Nat) :
    index4 K n k = 1024 * stage K n k +
      8 * Packing.word4 (n%16) (k%64) + Packing.nibble (k%64) := by
  unfold index4 word4 Packing.word4
  omega

theorem ordinal8 (K n k : Nat) :
    index8 K n k = 1024 * stage K n k +
      4 * Packing.word8 (n%16) (k%64) + Packing.byte (k%64) := by
  unfold index8 word8 Packing.word8
  omega

theorem outer (s : Shape N K) (row : n < N) (col : k < K) :
    1024 * stage K n k + 1024 ≤ N*K ∧
    expand K (stage K n k) (n % 16, k % 64) = (n,k) := by
  have size := stageExtent s
  obtain ⟨nr, kc⟩ := s
  obtain ⟨lt, qr, rem⟩ := linear (by omega : n/16 < N/16) (by omega : k/64 < K/64)
  constructor
  · unfold stage
    omega
  · simp only [expand, stage, qr, rem, Prod.mk.injEq]
    omega

theorem address4 (s : Shape N K) (row : n < N) (col : k < K) :
    index4 K n k < N*K ∧ unpack4 K (index4 K n k) = (n,k) := by
  obtain ⟨bound, tile⟩ := outer s row col
  obtain ⟨w, b, localEq⟩ := Packing.marlin4 ⟨n%16, by omega⟩ ⟨k%64, by omega⟩
  dsimp only at w b localEq
  have idx := ordinal4 K n k
  constructor
  · omega
  · unfold unpack4 from4
    rw [show index4 K n k / 8 / 128 = stage K n k by omega,
        show index4 K n k / 8 % 128 = Packing.word4 (n%16) (k%64) by omega,
        show index4 K n k % 8 = Packing.nibble (k%64) by omega, localEq]
    exact tile

theorem address8 (s : Shape N K) (row : n < N) (col : k < K) :
    index8 K n k < N*K ∧ unpack8 K (index8 K n k) = (n,k) := by
  obtain ⟨bound, tile⟩ := outer s row col
  obtain ⟨w, b, localEq⟩ := Packing.marlin8 ⟨n%16, by omega⟩ ⟨k%64, by omega⟩
  dsimp only at w b localEq
  have idx := ordinal8 K n k
  constructor
  · omega
  · unfold unpack8 from8
    rw [show index8 K n k / 4 / 256 = stage K n k by omega,
        show index8 K n k / 4 % 256 = Packing.word8 (n%16) (k%64) by omega,
        show index8 K n k % 4 = Packing.byte (k%64) by omega, localEq]
    exact tile

theorem scales (s : Shape N K) (row : n < N) (group : g < K/128) :
    scaleIndex K n g < N*(K/128) ∧ unscale K (scaleIndex K n g) = (n,g) := by
  have h := s.rows
  obtain ⟨lt, qr, rem⟩ := linear (by omega : n/16 < N/16) group
  have loc : scaleIndex K n g = Packing.scaleIndex (n%16) (n/16 * (K/128) + g) := by
    unfold scaleIndex Packing.scaleIndex
    omega
  have size := scaleExtent s
  constructor
  · unfold scaleIndex
    omega
  · obtain ⟨a,b⟩ := Packing.scale (n%16) (n/16 * (K/128) + g) (by omega)
    rw [unscale, loc, a, b, qr, rem]
    exact Prod.ext (show n/16*16+n%16 = n by omega) rfl

-- The converse covers every field emitted by the C++ loops. In particular,
-- decoding an arbitrary destination cannot index outside the source.
theorem split_index {rows cols : Nat} (bound : i < rows*cols) :
    i/cols < rows ∧ i%cols < cols ∧ i/cols*cols + i%cols = i := by
  have pos : 0 < cols := by
    by_cases zero : cols = 0
    · simp [zero] at bound
    · omega
  exact ⟨(Nat.div_lt_iff_lt_mul pos).mpr bound, Nat.mod_lt _ pos,
    by rw [Nat.mul_comm (i/cols), Nat.div_add_mod]⟩

theorem expand_stage {t r c : Nat} (bound : t < N/16 * (K/64)) (row : r < 16) (col : c < 64) :
    let p := expand K t (r,c)
    p.1 < N ∧ p.2 < K ∧ stage K p.1 p.2 = t ∧ p.1%16 = r ∧ p.2%64 = c := by
  obtain ⟨nt,ks,both⟩ := split_index bound
  simp only [expand, stage]
  rw [show (t/(K/64)*16 + r)/16 = t/(K/64) by omega,
      show (t%(K/64)*64 + c)/64 = t%(K/64) by omega]
  omega

set_option maxHeartbeats 3000000 in
theorem local4 : ∀ w : Fin 128, ∀ j : Fin 8,
    let p := Packing.unpack4 w j
    p.1 < 16 ∧ p.2 < 64 ∧ Packing.word4 p.1 p.2 = w ∧ Packing.nibble p.2 = j := by
  decide +kernel

set_option maxHeartbeats 3000000 in
theorem local8 : ∀ w : Fin 256, ∀ j : Fin 4,
    let p := Packing.unpack8 w j
    p.1 < 16 ∧ p.2 < 64 ∧ Packing.word8 p.1 p.2 = w ∧ Packing.byte p.2 = j := by
  decide +kernel

theorem reverse4 (s : Shape N K) (bound : i < N*K) :
    let p := unpack4 K i
    p.1 < N ∧ p.2 < K ∧ index4 K p.1 p.2 = i := by
  have := stageExtent s
  have fit : i/8/128 < N/16 * (K/64) := by omega
  obtain ⟨r,c,w,j⟩ := local4 ⟨i/8%128, by omega⟩ ⟨i%8, by omega⟩
  dsimp only at r c w j
  obtain ⟨row,col,st,rm,cm⟩ := expand_stage fit r c
  refine ⟨row,col,?_⟩
  simp only [ordinal4, unpack4, from4, st, rm, cm, w, j]
  omega

theorem reverse8 (s : Shape N K) (bound : i < N*K) :
    let p := unpack8 K i
    p.1 < N ∧ p.2 < K ∧ index8 K p.1 p.2 = i := by
  have := stageExtent s
  have fit : i/4/256 < N/16 * (K/64) := by omega
  obtain ⟨r,c,w,j⟩ := local8 ⟨i/4%256, by omega⟩ ⟨i%4, by omega⟩
  dsimp only at r c w j
  obtain ⟨row,col,st,rm,cm⟩ := expand_stage fit r c
  refine ⟨row,col,?_⟩
  simp only [ordinal8, unpack8, from8, st, rm, cm, w, j]
  omega

theorem reverse_scale (s : Shape N K) (bound : i < N*(K/128)) :
    let p := unscale K i
    p.1 < N ∧ p.2 < K/128 ∧ scaleIndex K p.1 p.2 = i := by
  have := scaleExtent s
  have fit : i/16 < N/16 * (K/128) := by omega
  obtain ⟨nt,g,both⟩ := split_index fit
  simp only [unscale, scaleIndex]
  rw [show (i/16/(K/128)*16 + i%16)/16 = i/16/(K/128) by omega, both]
  omega

-- The source W4 rows and the destination both fit in N * (K/8)
-- words. The W8 arrays contain N*K bytes. Scales are 16-bit values.
theorem bounds (s : Shape N K) (row : n < N) (col : k < K) :
    n * (K/8) + k/8 < N*(K/8) ∧ word4 K n k < N*(K/8) ∧
    index4 K n k / 2 < N*(K/2) ∧
    n*K+k < N*K ∧ word8 K n k < N*(K/4) ∧ index8 K n k < N*K ∧
    n*(K/128) + k/128 < N*(K/128) ∧ 2 * scaleIndex K n (k/128) + 1 < N*(K/128)*2 := by
  have c := s.cols
  have A := (address4 s row col).1
  have B := (address8 s row col).1
  have G : k/128 < K/128 := by omega
  have S := (scales s row G).1
  have words : N*(K/8)*8 = N*K := by rw [Nat.mul_assoc, show K/8*8 = K by omega]
  have bytes : N*(K/2)*2 = N*K := by rw [Nat.mul_assoc, show K/2*2 = K by omega]
  have u32 : N*(K/4)*4 = N*K := by rw [Nat.mul_assoc, show K/4*4 = K by omega]
  refine ⟨(linear row (by omega : k/8 < K/8)).1, ?_, ?_,
    (linear row col).1, ?_, B, (linear row G).1, ?_⟩
  · unfold index4 at A
    omega
  · omega
  · unfold index8 at B
    omega
  · omega

-- Bits are inserted in increasing field order with the ORs and shifts of
-- pack_w4_32k_lane and pack_w8_16k_lane. No precondition on code values.
def fields {bits : Nat} (f : Nat → BitVec bits) : Nat → BitVec 32
  | 0 => 0
  | m+1 => fields f m ||| ((f m).setWidth 32 <<< (bits*m))

theorem clear_high {bits : Nat} (f : Nat → BitVec bits) (m i : Nat)
    (high : bits*m ≤ i) : (fields f m).getLsbD i = false := by
  induction m with
  | zero => simp [fields]
  | succ m ih =>
    rw [Nat.mul_succ] at high
    have outside : bits ≤ i - bits*m := by omega
    simp only [fields, BitVec.getLsbD_or, ih (by omega), BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_setWidth, BitVec.getLsbD_ge (f m) _ outside, Bool.and_false, Bool.false_or]

theorem get_field {bits : Nat} (f : Nat → BitVec bits) (m j : Nat)
    (fits : bits*m ≤ 32) (inside : j < m) :
    (fields f m).extractLsb' (bits*j) bits = f j := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_extractLsb']
  simp only [hi, decide_true, Bool.true_and]
  induction m with
  | zero => omega
  | succ m ih =>
    rw [Nat.mul_succ] at fits
    rw [fields, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft]
    by_cases last : j = m
    · subst j
      have pos : bits*m + i < 32 := by omega
      have ai : i < 32 := by omega
      rw [clear_high _ _ _ (by omega), BitVec.getLsbD_setWidth]
      simp only [pos, show ¬ bits*m+i < bits*m by omega, Nat.add_sub_cancel_left,
        ai, decide_true, decide_false, Bool.not_false, Bool.true_and, Bool.false_or]
    · have earlier := Nat.mul_le_mul_left bits (by omega : j+1 ≤ m)
      rw [Nat.mul_succ] at earlier
      have below : bits*j + i < bits*m := by omega
      simp [below, ih (by omega) (by omega)]

-- The recovered coordinate describes the actual read in a packer's
-- lane. A W4 slot selects one of four source words and nibble parity.
-- For W8, a slot selects one of the byte offsets 0, 1, 8, 9.
theorem lane4 (K w j : Nat) (valid : j < 8) :
    let block := w / 128
    let lane := w / 4 % 32
    let base := block % (K / 64) * 64 + (w % 2) * 32
    let rc := from4 K w j
    rc.1 = block / (K / 64) * 16 + lane / 4 + w % 4 / 2 * 8 ∧
    rc.2 / 8 = base / 8 + j % 4 ∧ 4 * (rc.2 % 8) = 8 * (lane % 4) + 4 * (j / 4) := by
  simp only [from4, expand, Packing.unpack4]
  rw [show w%128/4 = w/4%32 from Nat.mod_mul_right_div_self w 4 32,
      show w%128%2 = w%2 from Nat.mod_mul_right_mod w 2 64,
      show w%128%4 = w%4 from Nat.mod_mul_right_mod w 4 32]
  omega

theorem lane8 (K w j : Nat) (valid : j < 4) :
    let block := w / 256
    let lane := w / 4 % 32
    let rc := from8 K w j
    rc.1 = block / (K / 64) * 16 + lane / 4 + w % 256 / 128 * 8 ∧
    rc.2 = block % (K / 64) * 64 + w % 4 * 16 + 2 * (lane % 4) + j % 2 + 8 * (j / 2) ∧
    2 * (lane % 4) + j % 2 + 8 * (j / 2) < 16 := by
  simp only [from8, expand, Packing.unpack8]
  omega

def source4 (src : Nat → BitVec 32) (K n k : Nat) :=
  (src (n * (K/8) + k/8)).extractLsb' (4 * (k%8)) 4

def repack4 (src : Nat → BitVec 32) (K w : Nat) :=
  fields (fun j =>
    let rc := from4 K w j
    source4 src K rc.1 rc.2) 8

def repack8 (src : Nat → BitVec 8) (K w : Nat) :=
  fields (fun j =>
    let rc := from8 K w j
    src (rc.1 * K + rc.2) ^^^ 0x80) 4

def repackScale (src : Nat → BitVec 16) (K i : Nat) :=
  let ng := unscale K i
  src (ng.1 * (K/128) + ng.2)

def read4 (packed : Nat → BitVec 32) (i : Nat) :=
  (packed (i/8)).extractLsb' (4 * (i%8)) 4

def read8 (packed : Nat → BitVec 32) (i : Nat) :=
  (packed (i/4)).extractLsb' (8 * (i%4)) 8 ^^^ 0x80

theorem code4 (s : Shape N K) (row : n < N) (col : k < K) (src : Nat → BitVec 32) :
    read4 (repack4 src K) (index4 K n k) = source4 src K n k := by
  unfold read4 repack4
  rw [get_field _ _ _ (by decide) (by omega)]
  change source4 src K (unpack4 K (index4 K n k)).1 (unpack4 K (index4 K n k)).2 = _
  rw [(address4 s row col).2]

theorem code8 (s : Shape N K) (row : n < N) (col : k < K) (src : Nat → BitVec 8) :
    read8 (repack8 src K) (index8 K n k) = src (n*K + k) := by
  unfold read8 repack8
  rw [get_field _ _ _ (by decide) (by omega), Packing.signed8]
  change src ((unpack8 K (index8 K n k)).1 * K + (unpack8 K (index8 K n k)).2) = _
  rw [(address8 s row col).2]

theorem scale (s : Shape N K) (row : n < N) (group : g < K/128) (src : Nat → BitVec 16) :
    repackScale src K (scaleIndex K n g) = src (n*(K/128) + g) := by
  unfold repackScale
  rw [(scales s row group).2]

-- Arbitrary identical arithmetic on the recovered code and scale bits
-- includes rounding, signedness conventions, and any fixed lookup table.
theorem dequant4 {α : Type} (s : Shape N K) (row : n < N) (col : k < K)
    (src : Nat → BitVec 32) (sc : Nat → BitVec 16) (apply4 : BitVec 4 → BitVec 16 → α) :
    apply4 (read4 (repack4 src K) (index4 K n k)) (repackScale sc K (scaleIndex K n (k/128))) =
      apply4 (source4 src K n k) (sc (n*(K/128) + k/128)) := by
  have := s.cols
  rw [code4 s row col, scale s row (by omega)]

theorem dequant8 {α : Type} (s : Shape N K) (row : n < N) (col : k < K)
    (src : Nat → BitVec 8) (sc : Nat → BitVec 16) (apply8 : BitVec 8 → BitVec 16 → α) :
    apply8 (read8 (repack8 src K) (index8 K n k)) (repackScale sc K (scaleIndex K n (k/128))) =
      apply8 (src (n*K + k)) (sc (n*(K/128) + k/128)) := by
  have := s.cols
  rw [code8 s row col, scale s row (by omega)]

end Marlin
