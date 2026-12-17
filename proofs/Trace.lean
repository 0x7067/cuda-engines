import Reference

/-!
An argmax index is an untrusted suggestion. Check it against all finite
binary32 scores, including ties, in the captured little-endian row. The
proof relates the Boolean executed by the runner to a unique winner.
-/
namespace Trace

@[specialize] def allBelow (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | n+1 => if p n then allBelow p n else false

theorem all_sound (p : Nat → Bool) (n : Nat) (h : allBelow p n) :
    ∀ i, i < n → p i := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    rw [allBelow] at h
    split at h
    · rename_i last
      intro i hi
      by_cases e : i = n
      · exact e.symm ▸ last
      · exact ih h i (by omega)
    · contradiction

def score (row : ByteArray) (index : Nat) := Reference.units (Reference.word row index)

def Winner (row : ByteArray) (width index : Nat) : Prop :=
  index < width ∧ ∀ j, j < width →
    score row j < score row index ∨ (score row j = score row index ∧ index ≤ j)

def check (row : ByteArray) (width index : Nat) : Bool :=
  row.size == 4 * width && index < width &&
    (let best := score row index
     allBelow (fun j =>
       let w := Reference.word row j
       let value := Reference.units w
       Reference.expField w < 255 && (value < best || (value == best && index ≤ j))) width)

theorem checked (row : ByteArray) (width index : Nat) (h : check row width index) :
    row.size = 4 * width ∧ (∀ j, j < width → Reference.expField (Reference.word row j) < 255) ∧
    Winner row width index := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  have all := all_sound _ _ h.2
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at all
  exact ⟨h.1.1, fun j hj => (all j hj).1, h.1.2, fun j hj => (all j hj).2⟩

theorem unique {row : ByteArray} {width a b : Nat}
    (ha : Winner row width a) (hb : Winner row width b) : a = b := by
  have := ha.2 b hb.1
  have := hb.2 a ha.1
  omega

theorem agreement {left right : ByteArray} {width a b : Nat}
    (ha : check left width a) (hb : check right width b) :
    a = b ↔ ∃ i, Winner left width i ∧ Winner right width i := by
  have wa := (checked _ _ _ ha).2.2
  have wb := (checked _ _ _ hb).2.2
  constructor
  · rintro rfl
    exact ⟨_, wa, wb⟩
  · rintro ⟨i, hi, hj⟩
    exact (unique wa hi).trans (unique hj wb)

-- Check a strict winner and an attained runner-up. Using a second actual
-- index lets the checker validate both sides of each reported margin.
def strict (row : ByteArray) (width first second : Nat) : Bool :=
  row.size == 4 * width && first < width && second < width && second != first &&
    score row second < score row first &&
    allBelow (fun j => Reference.expField (Reference.word row j) < 255 &&
      (j == first || score row j ≤ score row second)) width

theorem strict_sound {row : ByteArray} {width first second : Nat}
    (ok : strict row width first second) :
    Winner row width first ∧ second < width ∧ second ≠ first ∧
    score row second < score row first ∧
    (∀ j, j < width → j ≠ first → score row j ≤ score row second) ∧
    (∀ j, j < width → Reference.expField (Reference.word row j) < 255) := by
  simp only [strict, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, decide_eq_true_eq] at ok
  have all := all_sound _ _ ok.2
  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at all
  refine ⟨⟨ok.1.1.1.1.2, ?_⟩, ok.1.1.1.2, ok.1.1.2, ok.1.2, ?_, fun j hj => (all j hj).1⟩
  · intro j hj
    rcases (all j hj).2 with rfl | h
    · exact Or.inr ⟨rfl, Nat.le_refl _⟩
    · exact Or.inl (Int.lt_of_le_of_lt h ok.1.2)
  · exact fun j hj ne => (all j hj).2.resolve_left ne

theorem different {left right : ByteArray} {width a b u v : Nat}
    (l : strict left width a u) (r : strict right width b v) (diff : a ≠ b) :
    ¬ ∃ i, Winner left width i ∧ Winner right width i := by
  rintro ⟨i, x, y⟩
  exact diff ((unique (strict_sound l).1 x).trans (unique y (strict_sound r).1))

-- A checked corpus has exactly one proposed winner for every scored row.
def certified (width : Nat) : List ByteArray → List Nat → Prop
  | [], [] => True
  | r::rs, i::is => check r width i ∧ certified width rs is
  | _, _ => False

def matchCount (xs ys : List Nat) := (xs.zip ys).countP fun (x, y) => x == y

noncomputable def common (width : Nat) (rows : ByteArray × ByteArray) : Bool := by
  classical
  exact decide (∃ i, Winner rows.1 width i ∧ Winner rows.2 width i)

-- The same statistic can be recomputed from the small ID files. It agrees
-- with the true winner count whenever both complete raw checks have passed.
theorem matchCount_sound {width : Nat} {a b : List ByteArray} {x y : List Nat}
    (ha : certified width a x) (hb : certified width b y) (len : a.length = b.length) :
    matchCount x y = (a.zip b).countP (common width) := by
  induction a generalizing b x y with
  | nil =>
    cases b <;> cases x <;> cases y <;> simp_all [certified, matchCount]
  | cons row rows ih =>
    cases b with
    | nil => simp at len
    | cons col cols =>
      cases x with
      | nil => contradiction
      | cons i is =>
        cases y with
        | nil => contradiction
        | cons j js =>
          simp only [certified] at ha hb
          have eq : common width (row, col) = true ↔ (i == j) = true := by
            simp only [common, decide_eq_true_eq, beq_iff_eq]
            exact (agreement ha.1 hb.1).symm
          have rest := ih ha.2 hb.2 (by simpa using len)
          simp only [matchCount, List.zip_cons_cons, List.countP_cons, eq] at *
          exact congrArg (· + if (i == j) then 1 else 0) rest


/-- Compare raw little-endian bytes, preserving signed zero and every mantissa bit. -/
def sameBytes (x y : ByteArray) : Bool :=
  x.size == y.size && allBelow (fun i => x[i]! == y[i]!) x.size

theorem bytes_sound (x y : ByteArray) (h : sameBytes x y) : x = y := by
  simp only [sameBytes, Bool.and_eq_true, beq_iff_eq] at h
  have equal : x.data = y.data := by
    apply Array.ext h.1
    intro i hx hy
    have e := all_sound _ _ h.2 i hx
    rw [getElem!_pos x i hx, getElem!_pos y i hy, beq_iff_eq] at e
    exact e
  exact congrArg ByteArray.mk equal

theorem same_winner {x y : ByteArray} {width a b : Nat} (h : sameBytes x y)
    (hx : check x width a) (hy : check y width b) : a = b := by
  cases bytes_sound x y h
  exact unique (checked _ _ _ hx).2.2 (checked _ _ _ hy).2.2

-- Once the two proposed IDs agree, scanning both identical rows for the
-- winner and scanning just the first one accept precisely the same pairs.
theorem paired_check (x y : ByteArray) (width id : Nat) :
    (check x width id && sameBytes x y) =
    (check x width id && check y width id && sameBytes x y) := by
  cases h : sameBytes x y with
  | false => simp
  | true => rw [bytes_sound x y h]; simp

end Trace
