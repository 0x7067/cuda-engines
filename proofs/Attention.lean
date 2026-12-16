import Std

/-!
Inkling rel_attention_splitk_kernel, including the 1024-key local window.
Intervals are inclusive as in the kernel. This proves the grouping of causal
keys and the scratch bounds. It does not assume floating-point associativity.
-/
namespace Attention

def first (swa : Bool) (pos : Nat) := if swa then pos - 1023 else 0
def width (swa : Bool) (pos splits : Nat) :=
  (pos - first swa pos + 1 + splits - 1) / splits

def bounds (swa : Bool) (pos splits i : Nat) : Nat × Nat :=
  let w := width swa pos splits
  let lo := first swa pos + i * w
  (lo, min pos (lo + w - 1))

def contains (b : Nat × Nat) (k : Nat) := b.1 ≤ k ∧ k ≤ b.2

theorem width_pos (swa : Bool) (pos : Nat) : 0 < width swa pos 16 := by
  unfold width
  omega

theorem owner (swa : Bool) (pos i k : Nat) :
    contains (bounds swa pos 16 i) k ↔
      first swa pos ≤ k ∧ k ≤ pos ∧ (k - first swa pos) / width swa pos 16 = i := by
  have hw := width_pos swa pos
  have h : ∀ a : Nat, a / width swa pos 16 = i ↔
      i * width swa pos 16 ≤ a ∧ a < i * width swa pos 16 + width swa pos 16 := by
    intro a
    rw [← Nat.succ_mul, ← Nat.div_lt_iff_lt_mul hw, ← Nat.le_div_iff_mul_le hw]
    omega
  simp only [contains, bounds, h]
  omega

-- Every eligible key is in exactly one launched split, including for a
-- short prefix with empty tail splits. Earlier and future keys are excluded.
theorem partition (swa : Bool) (pos k : Nat) :
    (∃ i : Fin 16, contains (bounds swa pos 16 i) k ∧
      ∀ j : Fin 16, contains (bounds swa pos 16 j) k → i = j) ↔
    first swa pos ≤ k ∧ k ≤ pos := by
  constructor
  · rintro ⟨i, hi, _⟩
    exact ⟨((owner ..).mp hi).1, ((owner ..).mp hi).2.1⟩
  · rintro ⟨hlo, hhi⟩
    have h : (k - first swa pos) / width swa pos 16 < 16 := by
      rw [Nat.div_lt_iff_lt_mul (width_pos ..)]
      unfold width
      omega
    refine ⟨⟨_, h⟩, (owner ..).mpr ⟨hlo, hhi, rfl⟩, ?_⟩
    intro j hj
    exact Fin.ext ((owner ..).mp hj).2.2

-- The kernel derives row and KV head by division and remainder on blockIdx.y.
theorem same_tree (swa : Bool) (start : Nat) (t kv : Fin 8) (i : Fin 16) :
    let y := t.val * 8 + kv.val
    y < 8 * 8 ∧ y % 8 = kv.val ∧
    bounds swa (start + y / 8) 16 i = bounds swa (start + t.val) 16 i := by
  have he : (t.val * 8 + kv.val) / 8 = t.val := by omega
  dsimp only
  exact ⟨by omega, by omega, by rw [he]⟩

theorem scratch (t kv : Fin 8) (g : Fin 3) (i : Fin 16) (lane : Fin 32) (v : Fin 4) :
    let head := t.val * 24 + kv.val * 3 + g.val
    let slot := head * 16 + i.val
    slot < 8 * 24 * 32 ∧ slot * 128 + lane.val * 4 + v.val < 8 * 24 * 32 * 128 := by
  dsimp
  omega

-- The failing GPU regression at position 21. The old verifier put key
-- 2 into split zero, while the serial path put it into split one.
theorem old_tree_differs :
    bounds true 21 8 0 = (0, 2) ∧ bounds true 21 16 0 = (0, 1) ∧
    bounds true 21 16 1 = (2, 3) := by decide

end Attention
