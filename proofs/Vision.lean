import Algebra
import Trace

/-!
Each finite BF16 coordinate is an integer multiple of a common scale.
Integer inner products therefore suffice for exact cosine comparisons.
The final bound rules out passing both reference encoders on some rows,
regardless of the implementation used to generate a third vector.
-/
namespace Vision

open Algebra

/-- An integer upper bound of the nonnegative square root via *all*
    rational lower bounds. This works even when the norm product
    has no rational square root. -/
def upper (a x : Int) : Prop :=
  ∀ p q : Int, 0 ≤ p → 0 < q → p*p ≤ a*(q*q) → p ≤ x*q

theorem square_mul (x y : Int) : x*y*(x*y) = x*x*(y*y) := by
  rw [Int.mul_assoc, Int.mul_left_comm y x y, ← Int.mul_assoc]

theorem upper_iff {a x : Int} (ha : 0 ≤ a) :
    upper a x ↔ 0 ≤ x ∧ a ≤ x*x := by
  constructor
  · intro h
    have pos := h 0 1 (by decide) (by decide) (by simpa)
    simp only [Int.mul_one] at pos
    refine ⟨pos, ?_⟩
    by_cases e : a ≤ x*x
    · exact e
    -- If the squared comparison fails, x + 1/(2x+1) witnesses the gap.
    let q := x+x+1
    have hq : 0 < q := by omega
    have xpos := Int.mul_nonneg pos (Int.le_of_lt hq)
    have eq : q*q = x*q+x*q+q := by
      change (x+x+1)*q = _
      rw [Int.add_mul, Int.add_mul, Int.one_mul]
    have limit := Int.mul_le_mul_of_nonneg_right
      (show x*x+1 ≤ a by omega) (Int.le_of_lt (Int.mul_pos hq hq))
    rw [Int.add_mul, Int.one_mul] at limit
    have hp : (x*q+1)*(x*q+1) ≤ a*(q*q) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_one, Int.one_mul, square_mul]
      omega
    have := h (x*q+1) q (by omega) hq hp
    omega
  · rintro ⟨hx,hs⟩ p q hp hq h
    have hprod := Int.mul_le_mul_of_nonneg_right hs (Int.le_of_lt (Int.mul_pos hq hq))
    rw [← square_mul] at hprod
    exact Int.le_of_not_gt fun gt => (Int.not_lt.mpr (Int.le_trans h hprod))
      (Int.mul_self_lt_mul_self (Int.mul_nonneg hx (Int.le_of_lt hq)) gt)

-- Equality is independent of cosine, e.g. the two signed zeros.
theorem bytes_iff (x y : ByteArray) : Trace.sameBytes x y ↔ x = y := by
  constructor
  · exact Trace.bytes_sound _ _
  · rintro rfl
    have h (n : Nat) : Trace.allBelow (fun _ => true) n := by
      induction n with
      | zero => rfl
      | succ n ih => simp [Trace.allBelow, ih]
    simp [Trace.sameBytes, h]

-- BF16 units of 2^-133, with the hidden leading bit absent for subnormals.
def bf16 (w : Nat) : Int :=
  let frac := w % 128
  let e := w / 128 % 256
  let mag := if e = 0 then frac else (128+frac) <<< (e-1)
  if w < 32768 then (mag : Int) else -(mag : Int)

theorem widening (w : Nat) :
    Reference.expField (w*65536) = w/128%256 ∧
    Reference.units (w*65536) = bf16 w * 65536 := by
  have e : Reference.expField (w*65536) = w/128%256 := by
    unfold Reference.expField
    omega
  have f : w*65536%8388608 = w%128*65536 := by omega
  have s : w*65536 < 2147483648 ↔ w < 32768 := by omega
  have m : 8388608 + w%128*65536 = (128+w%128)*65536 := by omega
  refine ⟨e, ?_⟩
  simp only [Reference.units, e, f, m, s, bf16, Nat.shiftLeft_eq]
  split <;> split <;>
    simp [Int.mul_neg, Int.neg_mul, Int.mul_left_comm, Int.mul_comm, Int.mul_assoc]

-- BF16 with 16 low zero bits is an exact widening to binary32.
def word (a : ByteArray) (j : Nat) : Nat :=
  (a[2*j]!.toNat + 256*a[2*j+1]!.toNat) * 65536

def capture (a : ByteArray) (n : Nat) : Bool :=
  a.size == 2*n && Trace.allBelow (fun j => Reference.expField (word a j) < 255) n

theorem capture_sound {a : ByteArray} {n : Nat} (h : capture a n) :
    a.size = 2*n ∧ ∀ j, j < n → Reference.expField (word a j) < 255 := by
  simp only [capture, Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1, fun j hj => of_decide_eq_true (Trace.all_sound _ _ h.2 j hj)⟩

def coordinate (a : ByteArray) (width row j : Nat) :=
  Reference.units (word a (row*width+j))

theorem coordinate_ok {a : ByteArray} {width rows row j : Nat} (h : capture a (rows*width))
    (i : row < rows) (v : j < width) :
    2*(row*width+j)+1 < a.size ∧ Reference.expField (word a (row*width+j)) < 255 := by
  have t := Nat.mul_le_mul_right width i
  rw [Nat.succ_mul] at t
  obtain ⟨size, finite⟩ := capture_sound h
  exact ⟨by omega, finite _ (by omega)⟩

structure Stats where
  xx : Int
  yy : Int
  xy : Int

def sample (keys : List Nat) (x y : Nat → Int) : Stats :=
  ⟨dot keys x x, dot keys y y, dot keys x y⟩

-- Keep one integer sum for each norm and one for the inner product.
def collect (x y : Nat → Int) : List Nat → Stats → Stats
  | [], s => s
  | i::ks, s =>
    let a := x i
    let b := y i
    collect x y ks ⟨s.xx + a*a, s.yy + b*b, s.xy + a*b⟩

theorem collect_eq (x y : Nat → Int) (ks : List Nat) (s : Stats) :
    collect x y ks s = ⟨s.xx + dot ks x x, s.yy + dot ks y y, s.xy + dot ks x y⟩ := by
  induction ks generalizing s with
  | nil => simp [collect, dot]
  | cons i ks ih => simp [collect, ih, dot_cons, Int.add_assoc]

def measure (keys : List Nat) (x y : Nat → Int) := collect x y keys ⟨0, 0, 0⟩

theorem measure_eq (keys : List Nat) (x y : Nat → Int) :
    measure keys x y = sample keys x y := by
  simp [measure, collect_eq, sample]

def defined (s : Stats) : Bool := 0 < s.xx && 0 < s.yy

-- Positive threshold n/d. The common scale of 2^(-149) cancels.
def meets (n d : Int) (s : Stats) : Bool :=
  decide (0 ≤ d*s.xy ∧ n*n*(s.xx*s.yy) ≤ d*s.xy*(d*s.xy))

-- This says d times the inner product is an upper bound of n times
-- the product of the two norms. Callers use n ≥ 0 and d > 0.
def lowerBound (n d : Int) (s : Stats) : Prop :=
  upper (n*n*(s.xx*s.yy)) (d*s.xy)

-- Squaring alone cannot detect a negative inner product.
#guard !(meets 199 200 ⟨1, 1, -1⟩)
#guard meets 199 200 ⟨1, 40000, 199⟩
#guard !(defined ⟨0, 1, 0⟩)

theorem meets_iff {s : Stats} (ok : defined s) (n d : Int) (hn : 0 ≤ n) :
    meets n d s ↔ lowerBound n d s := by
  simp only [defined, Bool.and_eq_true, decide_eq_true_eq] at ok
  simp only [meets, decide_eq_true_eq, lowerBound, upper_iff (Int.mul_nonneg
    (Int.mul_nonneg hn hn) (Int.le_of_lt (Int.mul_pos ok.1 ok.2)))]

theorem report_iff {xs : List Stats} (ok : xs.all defined) (n d : Int) (hn : 0 ≤ n) :
    xs.all (meets n d) ↔ ∀ s ∈ xs, lowerBound n d s := by
  rw [List.all_eq_true] at ok ⊢
  exact forall_congr' fun s => forall_congr' fun h => meets_iff (ok s h) n d hn

-- Every row must meet the lower endpoint. At least one must fall below
-- the upper endpoint. Together these bound the minimum to half a unit
-- in the last printed decimal.
def within (xs : List Stats) (twice : Int) : Bool :=
  xs.all (meets (twice-1) 20000000) && !xs.all (meets (twice+1) 20000000)

theorem within_iff {xs : List Stats} (ok : xs.all defined) (twice : Int) (pos : 0 < twice) :
    within xs twice ↔
      (∀ s ∈ xs, lowerBound (twice-1) 20000000 s) ∧
      (∃ s ∈ xs, ¬ lowerBound (twice+1) 20000000 s) := by
  simp only [within, Bool.and_eq_true, Bool.not_eq_true', ← Bool.not_eq_true]
  rw [report_iff ok _ _ (by omega), report_iff ok _ _ (by omega)]
  rw [Classical.not_forall]
  simp only [Classical.not_imp]

theorem dot_symm (is : List Nat) (x y : Nat → Int) : dot is x y = dot is y x := by
  simp [dot, Int.mul_comm]

theorem dot_sub (is : List Nat) (x y z : Nat → Int) :
    dot is x (fun i => y i - z i) = dot is x y - dot is x z := by
  induction is with
  | nil => simp [dot]
  | cons j is ih =>
    rw [dot_cons, dot_cons, dot_cons, ih, Int.mul_sub]
    omega

theorem dot_self (is : List Nat) (x : Nat → Int) : 0 ≤ dot is x x := by
  induction is with
  | nil => exact Int.le_refl _
  | cons i is ih =>
    rw [dot_cons]
    refine Int.add_nonneg ?_ ih
    by_cases e : 0 ≤ x i
    · exact Int.mul_nonneg e e
    · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

-- Apply nonnegativity to the residual scaled by the squared norm of z.
theorem cauchy_schwarz (is : List Nat) (x z : Nat → Int) (pos : 0 < dot is z z) :
    dot is x z * dot is x z ≤ dot is x x * dot is z z := by
  let c := dot is z z
  let p := dot is x z
  have h := dot_self is (fun i => c*x i-p*z i)
  rw [dot_sub, dot_scale, dot_scale, dot_symm _ _ x, dot_symm _ _ z, dot_sub, dot_sub,
      dot_scale, dot_scale, dot_scale, dot_scale, dot_symm _ z x] at h
  change 0 ≤ c*(c*dot is x x-p*p)-p*(c*p-p*c) at h
  rw [Int.mul_comm p c, Int.sub_self, Int.mul_zero, Int.sub_zero] at h
  apply Int.le_of_mul_le_mul_left _ pos
  rw [Int.mul_comm (dot is x x)]
  rw [Int.mul_sub] at h
  change c*(p*p) ≤ c*(c*dot is x x)
  omega

theorem dot_combination (is : List Nat) (x y z : Nat → Int) (pos : 0 < dot is z z) (p q : Int) :
    (q*dot is x z+p*dot is y z)*(q*dot is x z+p*dot is y z) ≤
      (q*(q*dot is x x+p*dot is x y)+p*(q*dot is x y+p*dot is y y))*dot is z z := by
  have h := cauchy_schwarz is (fun i => q*x i+p*y i) z pos
  rw [dot_symm _ _ z, dot_add, dot_scale, dot_scale,
      dot_symm _ z x, dot_symm _ z y, dot_add, dot_scale, dot_scale,
      dot_symm _ _ x, dot_symm _ _ y, dot_add, dot_add, dot_scale, dot_scale,
      dot_scale, dot_scale, dot_symm _ y x] at h
  exact h

-- Let a, b, c be squared norms of the two references and the candidate.
-- Let p, q be their respective inner products with the candidate and r
-- their inner product with each other. Apply Cauchy–Schwarz to q*x + p*y
-- and z, then use 199²/200² as the lower bound on each squared cosine.
theorem support {a b c p q r : Int}
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (pa : 0 ≤ 200*p) (pb : 0 ≤ 200*q)
    (hu : 39601*(a*c) ≤ 40000*(p*p)) (hv : 39601*(b*c) ≤ 40000*(q*q))
    (cs : (q*p+p*q)*(q*p+p*q) ≤ (q*(q*a+p*r)+p*(q*r+p*b))*c) :
    0 ≤ 20000*r ∧ 19601*19601*(a*b) ≤ (20000*r)*(20000*r) := by
  have hp : 0 < p := by
    have := Int.mul_pos ha hc
    by_cases e : p = 0
    · subst p
      simp at hu
      omega
    · omega
  have hq : 0 < q := by
    have := Int.mul_pos hb hc
    by_cases e : q = 0
    · subst q
      simp at hv
      omega
    · omega
  have hpq := Int.mul_pos hp hq
  have main : 39202*(p*q) ≤ 39601*(c*r) := by
    apply Int.le_of_mul_le_mul_left _ hpq
    have A := Int.mul_le_mul_of_nonneg_left hu (Int.le_of_lt (Int.mul_pos hq hq))
    have B := Int.mul_le_mul_of_nonneg_left hv (Int.le_of_lt (Int.mul_pos hp hp))
    simp only [Int.mul_add, Int.add_mul, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at A B cs ⊢
    simp only [← Int.mul_assoc] at A B cs ⊢
    omega
  have hr : 0 < r := by
    have cr : 0 < c*r := by omega
    by_cases e : r ≤ 0
    · have := Int.mul_le_mul_of_nonneg_left e (Int.le_of_lt hc)
      rw [Int.mul_zero] at this
      omega
    · omega
  refine ⟨by omega, ?_⟩
  have H := Int.mul_le_mul hu hv
    (Int.mul_nonneg (by decide) (Int.le_of_lt (Int.mul_pos hb hc)))
    (Int.mul_nonneg (by decide) (Int.le_of_lt (Int.mul_pos hp hp)))
  have hm := Int.mul_self_le_mul_self (by omega) main
  apply Int.le_of_mul_le_mul_left _ (Int.mul_pos hc hc)
  simp only [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm] at H hm ⊢
  simp only [← Int.mul_assoc] at H hm ⊢
  omega

-- If z meets 199/200 against x and y then their mutual cosine must be
-- at least 2 * (199/200)² - 1 = 19601/20000.
theorem compatible (keys : List Nat) (x y z : Nat → Int)
    (ha : 0 < dot keys x x) (hb : 0 < dot keys y y) (hc : 0 < dot keys z z)
    (hx : meets 199 200 (sample keys x z)) (hy : meets 199 200 (sample keys y z)) :
    meets 19601 20000 (sample keys x y) := by
  simp only [meets, decide_eq_true_eq, sample, square_mul 200] at hx hy ⊢
  exact support ha hb hc hx.1 hy.1 hx.2 hy.2
    (dot_combination keys x y z hc (dot keys x z) (dot keys y z))

-- An actual pair failing the necessary bound refutes *every* nonzero
-- candidate with integer coordinates, including all finite BF16 vectors.
theorem no_candidate {keys : List Nat} {x y : Nat → Int}
    (ok : defined (sample keys x y)) (bad : ¬ meets 19601 20000 (sample keys x y))
    (z : Nat → Int) (pos : 0 < dot keys z z) :
    ¬ (lowerBound 199 200 (sample keys x z) ∧ lowerBound 199 200 (sample keys y z)) := by
  simp only [defined, sample, Bool.and_eq_true, decide_eq_true_eq] at ok
  have valid (v : Nat → Int) (h : 0 < dot keys v v) : defined (sample keys v z) := by
    simp [defined, sample, h, pos]
  rintro ⟨a, b⟩
  exact bad (compatible keys x y z ok.1 ok.2 pos
    ((meets_iff (valid x ok.1) _ _ (by decide)).mpr a)
    ((meets_iff (valid y ok.2) _ _ (by decide)).mpr b))

end Vision
