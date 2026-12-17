import Trace
import Binary32

/-!
Exact replacement for Trace.check. The UInt32 rank reverses negative
magnitudes and joins the two zeros. Subtraction wraps for negative NaNs
and infinity, putting every nonfinite word *above* all finite ones.
Once the proposed winner passes the finite test, one unsigned comparison
per challenger checks both finiteness and the appropriate tie rule.
-/
namespace FastScores

-- Keep this small helper for the C compiler to inline as a conditional move.
@[noinline] def rank (w : UInt32) : UInt32 :=
  if w < 0x80000000 then w + 0x7f7fffff else 0xff7fffff - w

private theorem rank_eq (w : UInt32) : (rank w).toNat =
    if w.toNat < 2^31 then (w.toNat + 0x7f7fffff) % 2^32
    else (2^32 - w.toNat + 0xff7fffff) % 2^32 := by
  simp only [rank, UInt32.lt_iff_toNat_lt, show (0x80000000 : UInt32).toNat = 2^31 from rfl]
  split
  · rw [UInt32.toNat_add]; rfl
  · rw [UInt32.toNat_sub]; rfl

theorem finite (w : UInt32) :
    (rank w).toNat < 0xfeffffff ↔ Reference.expField w.toNat < 255 := by
  have hw : w.toNat < 2^32 := w.toNat_lt_size
  rw [rank_eq]; unfold Reference.expField
  split <;> omega

private theorem negative (w : UInt32) (h : 2^31 ≤ w.toNat) :
    Reference.units w.toNat = -Reference.units (w.toNat - 2^31) := by
  have hw : w.toNat < 2^32 := w.toNat_lt_size
  have e : Reference.expField w.toNat = Reference.expField (w.toNat - 2^31) := by
    unfold Reference.expField; omega
  simp only [Reference.units, e, if_neg (Nat.not_lt_of_le h),
    if_pos (show w.toNat - 2^31 < 0x80000000 by omega),
    show w.toNat % 8388608 = (w.toNat - 2^31) % 8388608 by omega]

theorem ordered (x y : UInt32) (hx : Reference.expField x.toNat < 255)
    (hy : Reference.expField y.toNat < 255) :
    (rank x).toNat < (rank y).toNat ↔ Reference.units x.toNat < Reference.units y.toNat := by
  have mono {a b : Nat} (ha : a < 2^31) (hb : b < 2^31) :
      Reference.units a < Reference.units b ↔ a < b := by
    rcases Nat.lt_trichotomy a b with lt | eq | gt
    · have := Binary32.positive_order a b lt hb; omega
    · rw [eq]; simp
    · have := Binary32.positive_order b a gt ha; omega
  have nz {a : Nat} (ha : a < 2^31) :
      0 ≤ Reference.units a ∧ (0 < Reference.units a ↔ 0 < a) := by
    have := mono (a := 0) (by decide) ha
    rw [show Reference.units 0 = 0 by decide] at this
    by_cases h : a = 0
    · subst a; decide
    · omega
  have bx : x.toNat < 2^32 := x.toNat_lt_size
  have by' : y.toNat < 2^32 := y.toNat_lt_size
  rw [rank_eq, rank_eq]
  unfold Reference.expField at hx hy
  split <;> split
  · rw [mono (by omega) (by omega)]; omega
  · rw [negative y (by omega)]
    have := nz (a := x.toNat) (by omega)
    have := nz (a := y.toNat - 2^31) (by omega)
    omega
  · rw [negative x (by omega)]
    have := nz (a := y.toNat) (by omega)
    have := nz (a := x.toNat - 2^31) (by omega)
    omega
  · rw [negative x (by omega), negative y (by omega), Int.neg_lt_neg_iff,
      mono (by omega) (by omega)]
    omega

private theorem offset (i k : USize) (h : 4*i.toNat + k.toNat < USize.size) :
    (4*i+k).toNat = 4*i.toNat + k.toNat := by
  rw [USize.toNat_add, USize.toNat_mul, show USize.toNat 4 = 4 by simp,
    Nat.mod_eq_of_lt (show 4*i.toNat < USize.size by omega), Nat.mod_eq_of_lt h]

@[inline] private def byte (row : ByteArray) (i k : USize)
    (fit : row.size < USize.size) (h : 4*i.toNat + k.toNat < row.size) : UInt32 :=
  (row.uget (4*i+k) (by rw [offset i k (Nat.lt_trans h fit)]; exact h)).toUInt32

private theorem byte_eq (row : ByteArray) (i k : USize)
    (fit : row.size < USize.size) (h : 4*i.toNat + k.toNat < row.size) :
    (byte row i k fit h).toNat = row[4*i.toNat+k.toNat]!.toNat := by
  rw [← offset i k (Nat.lt_trans h fit), getElem!_pos _ _ (by rw [offset i k (Nat.lt_trans h fit)]; exact h)]
  cases row; rfl

@[inline] private def load (row : ByteArray) (i : USize)
    (fit : row.size < USize.size) (h : 4*i.toNat + 4 ≤ row.size) : UInt32 :=
  byte row i 0 fit (by simp; omega) + 256 * byte row i 1 fit (by simp; omega) +
  65536 * byte row i 2 fit (by simp; omega) + 16777216 * byte row i 3 fit (by simp; omega)

private theorem word_lt (row : ByteArray) (i : Nat) : Reference.word row i < 2^32 := by
  have h (j : Nat) : row[j]!.toNat < 256 := UInt8.toNat_lt_size _
  have := h (4*i)
  have := h (4*i+1)
  have := h (4*i+2)
  have := h (4*i+3)
  simp only [Reference.word]
  omega

private theorem load_eq (row : ByteArray) (i : USize)
    (fit : row.size < USize.size) (h : 4*i.toNat + 4 ≤ row.size) :
    (load row i fit h).toNat = Reference.word row i.toNat := by
  have := word_lt row i.toNat
  simp [load, Reference.word, byte_eq] at *
  omega

private theorem prev {lo n : USize} (h : lo < n) : (n-1).toNat + 1 = n.toNat := by
  have := USize.lt_iff_toNat_lt.mp h
  rw [USize.toNat_sub_of_le _ _ (USize.le_iff_toNat_le.mpr (by rw [USize.toNat_one]; omega)),
    USize.toNat_one]
  omega

-- USize indices, proof-guarded byte reads, unsigned arithmetic, tail recursion.
private def below (row : @& ByteArray) (cut : UInt32) (lo n : USize)
    (fit : row.size < USize.size) (h : 4*n.toNat ≤ row.size) : Bool :=
  if lt : lo < n then
    have := prev lt
    rank (load row (n-1) fit (by omega)) < cut && below row cut lo (n-1) fit (by omega)
  else true
termination_by n.toNat
decreasing_by have := prev lt; omega

def check (row : ByteArray) (width index : Nat) : Bool :=
  if shape : row.size = 4*width ∧ index < width then
    if fit : row.size < USize.size then
      let i := USize.ofNatLT index (by omega)
      let n := USize.ofNatLT width (by omega)
      have ei : i.toNat = index := rfl
      have en : n.toNat = width := rfl
      let best := rank (load row i fit (by omega))
      best < 0xfeffffff &&
        below row best 0 i fit (by omega) && below row (best+1) i n fit (by omega)
    else Trace.check row width index
  else false

private def code (row : ByteArray) (j : Nat) :=
  (rank (Reference.word row j).toUInt32).toNat

private theorem trunc (row : ByteArray) (j : Nat) :
    (Reference.word row j).toUInt32.toNat = Reference.word row j :=
  Nat.mod_eq_of_lt (word_lt row j)

private theorem code_eq (row : ByteArray) (i : USize) (fit : row.size < USize.size)
    (h : 4*i.toNat + 4 ≤ row.size) : (rank (load row i fit h)).toNat = code row i.toNat := by
  have eq : load row i fit h = (Reference.word row i.toNat).toUInt32 := by
    apply UInt32.toNat.inj; rw [load_eq, trunc]
  rw [eq]; rfl

private theorem below_iff (row : ByteArray) (cut : UInt32) (lo n : USize)
    (fit : row.size < USize.size) (h : 4*n.toNat ≤ row.size) :
    below row cut lo n fit h ↔ ∀ j, lo.toNat ≤ j → j < n.toNat → code row j < cut.toNat := by
  rw [below]
  split
  · rename_i lt
    have step := prev lt
    have ih := below_iff row cut lo (n-1) fit (by omega)
    have := USize.lt_iff_toNat_lt.mp lt
    simp only [Bool.and_eq_true, decide_eq_true_eq, UInt32.lt_iff_toNat_lt, code_eq, ih]
    constructor
    · rintro ⟨last, earlier⟩ j hj hj'
      by_cases e : j = (n-1).toNat
      · exact e.symm ▸ last
      · exact earlier j hj (by omega)
    · intro all
      exact ⟨all _ (by omega) (by omega), fun j hj hj' => all j hj (by omega)⟩
  · rename_i h
    simp only [USize.lt_iff_toNat_lt] at h
    exact ⟨fun _ j _ _ => by omega, fun _ => rfl⟩
termination_by n.toNat
decreasing_by omega

private theorem good (row : ByteArray) (j : Nat) :
    code row j < 0xfeffffff ↔ Reference.expField (Reference.word row j) < 255 := by
  rw [code, finite, trunc]

private theorem score_lt (row : ByteArray) (j k : Nat)
    (a : code row j < 0xfeffffff) (b : code row k < 0xfeffffff) :
    code row j < code row k ↔ Trace.score row j < Trace.score row k := by
  simp only [code, finite] at a b
  simp only [code, ordered _ _ a b, trunc, Trace.score]

private theorem all_iff (p : Nat → Bool) (n : Nat) :
    Trace.allBelow p n ↔ ∀ i, i < n → p i := by
  refine ⟨Trace.all_sound p n, ?_⟩
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro h
    rw [Trace.allBelow, if_pos (h n (by omega))]
    exact ih (fun i hi => h i (by omega))

theorem check_eq (row : ByteArray) (width index : Nat) :
    check row width index = Trace.check row width index := by
  rw [Bool.eq_iff_iff]
  unfold check
  split
  · rename_i shape
    split
    · rename_i fit
      simp only [Bool.and_eq_true, decide_eq_true_eq, UInt32.lt_iff_toNat_lt, below_iff,
        USize.toNat_ofNatLT, USize.toNat_zero, UInt32.toNat_add, code_eq,
        show (0xfeffffff : UInt32).toNat = 0xfeffffff from rfl, UInt32.toNat_one]
      simp only [Trace.check, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq, all_iff,
        shape.1, shape.2, true_and, ← good,
        show ∀ i, Reference.units (Reference.word row i) = Trace.score row i from fun _ => rfl]
      constructor
      · rintro ⟨⟨best, lower⟩, upper⟩ j hj
        have val : code row j < 0xfeffffff := by
          by_cases h : j < index
          · exact Nat.lt_trans (lower _ (by omega) h) best
          · have := upper j (by omega) hj; omega
        have := score_lt row j index val best
        have := score_lt row index j best val
        refine ⟨val, ?_⟩
        by_cases h : j < index
        · have := lower j (by omega) h; omega
        · have := upper j (by omega) hj; omega
      · intro all
        have best := (all index shape.2).1
        refine ⟨⟨best, ?_⟩, ?_⟩
        · intro j _ hj
          obtain ⟨val, sel⟩ := all j (by omega)
          have := score_lt row j index val best
          omega
        · intro j _ hj
          obtain ⟨val, sel⟩ := all j hj
          have := score_lt row index j best val
          omega
    · rfl
  · rename_i bad
    simp only [Trace.check, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq,
      bad, false_and, Bool.false_eq_true]

-- Walk the two arrays with machine indices and proof-guarded loads.
private def equalPrefix (x y : @& ByteArray) (n : USize)
    (a : n.toNat ≤ x.size) (b : n.toNat ≤ y.size) : Bool :=
  if lt : 0 < n then
    have := prev lt
    if x.uget (n-1) (by omega) == y.uget (n-1) (by omega) then
      equalPrefix x y (n-1) (by omega) (by omega)
    else false
  else true
termination_by n.toNat
decreasing_by have := prev lt; omega

private theorem equalPrefix_eq (x y : ByteArray) (n : USize)
    (a : n.toNat ≤ x.size) (b : n.toNat ≤ y.size) :
    equalPrefix x y n a b = Trace.allBelow (fun i => x[i]! == y[i]!) n.toNat := by
  rw [equalPrefix]
  split
  · rename_i lt
    have step := prev lt
    dsimp only
    rw [equalPrefix_eq x y (n-1), ← step, Trace.allBelow, getElem!_pos x _ (by omega),
      getElem!_pos y _ (by omega)]
    rfl
  · rename_i empty
    simp only [USize.lt_iff_toNat_lt, USize.toNat_zero] at empty
    rw [show n.toNat = 0 by omega, Trace.allBelow]
termination_by n.toNat
decreasing_by omega

def sameBytes (x y : ByteArray) : Bool :=
  if h : x.size = y.size ∧ x.size < USize.size then
    equalPrefix x y (USize.ofNatLT x.size h.2) (by simp) (by simp [h.1])
  else Trace.sameBytes x y

theorem sameBytes_eq (x y : ByteArray) : sameBytes x y = Trace.sameBytes x y := by
  unfold sameBytes
  split
  · rename_i h
    rw [equalPrefix_eq, USize.toNat_ofNatLT, Trace.sameBytes, beq_iff_eq.mpr h.1]
    rfl
  · rfl

end FastScores
