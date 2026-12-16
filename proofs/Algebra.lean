import Std

/-!
A finite dot product with explicit arithmetic laws. Keeping the scalar
generic allows fractional gates and scales. The laws hold for exact
commutative rings. No such instance for CUDA floating point is assumed.
-/
namespace Algebra

class Exact (R : Type) [Zero R] [OfNat R 1] [Add R] [Mul R] : Prop where
  addZero (a : R) : a + 0 = a
  addComm (a b : R) : a + b = b + a
  addAssoc (a b c : R) : a + b + c = a + (b + c)
  mulZero (a : R) : a * 0 = 0
  mulOne (a : R) : a * 1 = a
  mulComm (a b : R) : a * b = b * a
  mulAssoc (a b c : R) : a * b * c = a * (b * c)
  distrib (a b c : R) : a * (b + c) = a * b + a * c

instance : Exact Int where
  addZero := Int.add_zero
  addComm := Int.add_comm
  addAssoc := Int.add_assoc
  mulZero := Int.mul_zero
  mulOne := Int.mul_one
  mulComm := Int.mul_comm
  mulAssoc := Int.mul_assoc
  distrib := Int.mul_add

variable {R I J : Type} [Zero R] [OfNat R 1] [Add R] [Mul R] [Exact R]
open Exact

theorem swap (a b c d : R) : a + b + (c + d) = a + c + (b + d) := by
  rw [addAssoc, ← addAssoc b, addComm b c, addAssoc, addAssoc]

theorem factors (a b c : R) : a * (b * c) = b * (a * c) := by
  rw [← mulAssoc, mulComm a b, mulAssoc]

-- A scalar projection over the given coordinates, in their list order.
def dot (keys : List I) (x y : I → R) : R :=
  (keys.map (fun i => x i * y i)).sum

omit [OfNat R 1] [Exact R] in
theorem dot_cons (ks : List I) (j : I) (x y : I → R) :
    dot (j::ks) x y = x j * y j + dot ks x y := by
  simp [dot]

theorem dot_zero (ks : List I) (x : I → R) :
    dot ks x (fun _ => 0) = 0 := by
  induction ks with
  | nil => rfl
  | cons j ks ih => rw [dot_cons, ih, mulZero, addZero]

theorem dot_add (ks : List I) (x y z : I → R) :
    dot ks x (fun i => y i + z i) = dot ks x y + dot ks x z := by
  induction ks with
  | nil => exact (addZero 0).symm
  | cons j ks ih =>
    rw [dot_cons, dot_cons, dot_cons, ih, distrib, swap]

theorem dot_scale (ks : List I) (x y : I → R) (s : R) :
    dot ks x (fun i => s * y i) = s * dot ks x y := by
  induction ks with
  | nil => exact (mulZero _).symm
  | cons j ks ih =>
    rw [dot_cons, dot_cons, ih, factors (x j), distrib]

-- Interchange the two contraction axes. An empty or ragged set of
-- selected coordinates is allowed on either axis.
theorem interchange (ks : List I) (rs : List J)
    (x : I → R) (b : J → R) (a : J → I → R) :
    dot ks x (fun i => dot rs b (fun r => a r i)) =
    dot rs b (fun r => dot ks x (a r)) := by
  induction rs with
  | nil => exact dot_zero ks x
  | cons r rs ih =>
    simp only [dot_cons]
    rw [dot_add, dot_scale, ih]

-- lora_merge_bf16_kernel and the Pi adapter. This is per output row.
-- The eventual conversion to BF16 and any quantizer have separate error.
theorem merge_adapter (ks : List I) (rs : List J) (w x : I → R) (scale : R)
    (b : J → R) (a : J → I → R) :
    dot ks x (fun i => w i + scale * dot rs b (fun r => a r i)) =
      dot ks x w + scale * dot rs b (fun r => dot ks x (a r)) := by
  rw [dot_add, dot_scale, interchange]

end Algebra
