import Std

/-!
Exact identities and deterministic error bounds. Use integer coordinates
after choosing a common unit per operand and the product unit for outputs.
None of these theorems assumes associativity of floating-point addition.
-/
namespace Arithmetic

-- A path in the butterfly tree identifies one of 2^n coordinates.
def Path : Nat → Type
  | 0 => Unit
  | n+1 => Bool × Path n

def had : (n : Nat) → (Path n → Int) → Path n → Int
  | 0, x => x
  | n+1, x => fun p =>
    let a := had n (fun q => x (false, q)) p.2
    let b := had n (fun q => x (true, q)) p.2
    if p.1 then a - b else a + b

theorem had_add (n : Nat) (x y : Path n → Int) (i : Path n) :
    had n (fun j => x j + y j) i = had n x i + had n y i := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [had, ih]
    split <;> omega

theorem had_sub (n : Nat) (x y : Path n → Int) (i : Path n) :
    had n (fun j => x j - y j) i = had n x i - had n y i := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [had, ih]
    split <;> omega

theorem had_scale (n : Nat) (x : Path n → Int) (c : Int) (i : Path n) :
    had n (fun j => c * x j) i = c * had n x i := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [had, ih]
    split <;> simp [Int.mul_sub, Int.mul_add]

theorem had_twice (n : Nat) (x : Path n → Int) (i : Path n) :
    had n (had n x) i = 2^n * x i := by
  induction n with
  | zero => simp [had]
  | succ n ih =>
    obtain ⟨b, j⟩ := i
    cases b <;> simp only [had, Bool.false_eq_true, if_false, if_true,
      had_add, had_sub, ih, Int.pow_succ, Int.mul_assoc, Int.mul_left_comm (2^n) 2] <;> omega

def sign {n : Nat} (mask : Path n → Bool) (x : Path n → Int) (i : Path n) :=
  if mask i then -x i else x i

theorem unsigned {n : Nat} (mask : Path n → Bool) (x : Path n → Int) :
    sign mask (sign mask x) = x := by
  funext i
  unfold sign
  split <;> simp

def rotate {n : Nat} (mask : Path n → Bool) (x : Path n → Int) :=
  sign mask (had n (sign mask x))

def inner : (n : Nat) → (Path n → Int) → (Path n → Int) → Int
  | 0, x, y => x () * y ()
  | n+1, x, y =>
    inner n (fun i => x (false, i)) (fun i => y (false, i)) +
    inner n (fun i => x (true, i)) (fun i => y (true, i))

theorem signed_inner (n : Nat) (mask : Path n → Bool) (x y : Path n → Int) :
    inner n (sign mask x) (sign mask y) = inner n x y := by
  induction n with
  | zero =>
    simp only [inner, sign]
    split
    · exact Int.neg_mul_neg _ _
    · rfl
  | succ n ih =>
    have h (s : Bool) := ih (fun i => mask (s, i))
      (fun i => x (s, i)) (fun i => y (s, i))
    have both := congr (congrArg Int.add (h false)) (h true)
    exact both

theorem butterfly_pair (n : Nat) (a b c d : Path n → Int) :
    inner n (fun i => a i + b i) (fun i => c i + d i) +
    inner n (fun i => a i - b i) (fun i => c i - d i) =
    2 * (inner n a c + inner n b d) := by
  induction n with
  | zero =>
    simp only [inner, Int.add_mul, Int.sub_mul, Int.mul_add, Int.mul_sub]
    omega
  | succ n ih =>
    have h (s : Bool) := ih (fun i => a (s,i)) (fun i => b (s,i))
      (fun i => c (s,i)) (fun i => d (s,i))
    simp only [inner]
    have := h false
    have := h true
    omega

theorem had_inner (n : Nat) (x y : Path n → Int) :
    inner n (had n x) (had n y) = 2^n * inner n x y := by
  induction n with
  | zero => simp [inner, had]
  | succ n ih =>
    simp only [inner, had, Bool.false_eq_true, if_false, if_true]
    rw [butterfly_pair, ih, ih, ← Int.mul_add, ← Int.mul_assoc, Int.mul_comm 2, ← Int.pow_succ]

-- Q and K see the same orthogonal transform. The two normalization
-- factors cancel 2^n exactly before any rounding or codebook lookup.
theorem rotated_attention (n : Nat) (mask : Path n → Bool) (x y : Path n → Int) :
    inner n (rotate mask x) (rotate mask y) = 2^n * inner n x y := by
  unfold rotate
  rw [signed_inner, had_inner, signed_inner]

-- Shared WHT128 and WHT256 without the normalization constant. The
-- squared factor is 128 or 256 before normalization. Rounding and
-- four-bit quantization are outside this identity.
theorem signed_twice {n : Nat} (mask : Path n → Bool) (x : Path n → Int) (i : Path n) :
    rotate mask (rotate mask x) i = 2^n * x i := by
  unfold rotate
  rw [unsigned]
  simp only [sign, had_twice]
  split <;> simp [Int.mul_neg]

-- Moving the inverse rotation outside an attention sum. The coefficients
-- have to be the same, e.g. both paths use the same keys and queries.
theorem weighted {n : Nat} (mask : Path n → Bool) (x y : Path n → Int)
    (c : Int) (i : Path n) :
    rotate mask (fun j => c * x j + y j) i = c * rotate mask x i + rotate mask y i := by
  have distribute : sign mask (fun j => c * x j + y j) =
      fun j => c * sign mask x j + sign mask y j := by
    funext j
    unfold sign
    split <;> simp [Int.mul_neg] <;> omega
  unfold rotate
  rw [distribute]
  unfold sign
  rw [had_add, had_scale]
  split <;> first | rfl | (simp only [Int.mul_neg]; omega)

-- One entry includes the two operands before and after conversion, plus
-- the signed local rounding error of this multiply/accumulate in output units.
structure Term where
  w : Int
  x : Int
  w' : Int
  x' : Int
  roundoff : Int

def exactTerm (t : Term) := t.w * t.x
def machine (t : Term) := t.w' * t.x' + t.roundoff
def bound (t : Term) :=
  (t.w' - t.w).natAbs * t.x.natAbs + t.w'.natAbs * (t.x' - t.x).natAbs + t.roundoff.natAbs

theorem product_error (t : Term) : (machine t - exactTerm t).natAbs ≤ bound t := by
  have decomp : machine t - exactTerm t =
      ((t.w' - t.w) * t.x + t.w' * (t.x' - t.x)) + t.roundoff := by
    simp only [machine, exactTerm, Int.sub_mul, Int.mul_sub]
    omega
  rw [decomp]
  apply Nat.le_trans (Int.natAbs_add_le _ _)
  apply Nat.add_le_add_right
  simpa only [Int.natAbs_mul] using Int.natAbs_add_le ((t.w' - t.w) * t.x) (t.w' * (t.x' - t.x))

theorem dot_error (ts : List Term) :
    ((ts.map machine).sum - (ts.map exactTerm).sum).natAbs ≤ (ts.map bound).sum := by
  induction ts with
  | nil => simp
  | cons t ts ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [show machine t + (ts.map machine).sum - (exactTerm t + (ts.map exactTerm).sum) =
        machine t - exactTerm t + ((ts.map machine).sum - (ts.map exactTerm).sum) by omega]
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (product_error t) ih)

end Arithmetic
