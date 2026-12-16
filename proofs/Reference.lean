import Std

/-!
Relating a candidate to the source checkpoint. Finite binary logits can
be compared exactly as integers after multiplication by a common power
of two. Input bounds and observed values must come from the same row.
The row data is checked separately in qwen4/experiments/swift-gptq/baseline.py.
-/
namespace Reference

variable {Token : Type}

-- This strict margin suffices even without knowing the tie-breaking rule.
def Wins (score : Token → Int) (i : Token) : Prop :=
  ∀ j, j ≠ i → score j < score i

-- A common logit shift cancels. Only the span of the error matters.
theorem stable_span (source candidate : Token → Int) (i : Token) (lo hi : Int)
    (error : ∀ j, lo ≤ candidate j - source j ∧ candidate j - source j ≤ hi)
    (margin : ∀ j, j ≠ i → hi - lo < source i - source j) :
    Wins candidate i := by
  intro j ne
  have := margin j ne
  have := (error j).2
  have := (error i).1
  omega

theorem stable_uniform (source candidate : Token → Int) (i : Token) (eps : Int)
    (error : ∀ j, -eps ≤ candidate j - source j ∧ candidate j - source j ≤ eps)
    (margin : ∀ j, j ≠ i → 2 * eps < source i - source j) :
    Wins candidate i := by
  apply stable_span source candidate i (-eps) eps error
  intro j ne
  have := margin j ne
  omega

theorem strict_peak (score : Token → Int) (i : Token) (peak rest : Int)
    (a : score i = peak) (b : ∀ j, j ≠ i → score j ≤ rest) (gap : rest < peak) :
    Wins score i := by
  intro j ne
  have := b j ne
  omega

theorem unique {score : Token → Int} {i j : Token} (a : Wins score i) (ne : i ≠ j) :
    ¬ Wins score j := by
  intro b
  have := a j ne.symm
  have := b i ne
  omega

-- Swift, held-out row 52 (zero based). Scores are in common integer
-- units, with one eighth of a logit represented by 'unit'. Each upper
-- bound covers all other tokens, including any ties for second place.
theorem swift_witness (source candidate : Fin 248320 → Int) (unit : Int) (positive : 0 < unit)
    (a : source 1698 = 149 * unit) (b : ∀ j, j ≠ 1698 → source j ≤ 144 * unit)
    (c : candidate 6851 = 148 * unit) (d : ∀ j, j ≠ 6851 → candidate j ≤ 147 * unit) :
    Wins source 1698 ∧ Wins candidate 6851 ∧ ¬Wins candidate 1698 := by
  have h := strict_peak candidate 6851 _ _ c d (by omega)
  exact ⟨strict_peak source 1698 _ _ a b (by omega), h, unique h (by decide)⟩

-- Same CPU implementation as the source, with the native pack and dense
-- overlay reconstructed into BF16. No CUDA or KV cache is involved.
theorem weight_witness (source packed : Fin 248320 → Int) (unit : Int) (positive : 0 < unit)
    (a : source 1698 = 149 * unit) (b : ∀ j, j ≠ 1698 → source j ≤ 144 * unit)
    (c : packed 6851 = 145 * unit) (d : ∀ j, j ≠ 6851 → packed j ≤ 142 * unit) :
    Wins source 1698 ∧ Wins packed 6851 ∧ ¬Wins packed 1698 := by
  have h := strict_peak packed 6851 _ _ c d (by omega)
  exact ⟨strict_peak source 1698 _ _ a b (by omega), h, unique h (by decide)⟩

end Reference

namespace Reference

/- Read an IEEE binary32 bit pattern in integer units of 2^(-149).
   Reject exponent 255 separately. The two zeros have equal scores. -/
def word (row : ByteArray) (i : Nat) : Nat :=
  let p := 4 * i
  row[p]!.toNat + 256 * row[p+1]!.toNat + 65536 * row[p+2]!.toNat + 16777216 * row[p+3]!.toNat

def expField (w : Nat) : Nat := w / 8388608 % 256

def units (w : Nat) : Int :=
  let frac := w % 8388608
  let e := expField w
  let mag := if e = 0 then frac else (8388608 + frac) <<< (e-1)
  if w < 2147483648 then (mag : Int) else -(mag : Int)

def scores (row : ByteArray) (i : Fin 248320) := units (word row i.val)

def passes (row : ByteArray) (i runner : Fin 248320) (peak rest : Int) : Bool :=
  row.size == 4 * 248320 && scores row i == peak &&
  runner != i && scores row runner == rest &&
  (List.range 248320).all (fun j =>
    let w := word row j
    expField w < 255 && (j == i.val || units w ≤ rest))

theorem passes_sound (row : ByteArray) (i runner : Fin 248320) (peak rest : Int)
    (test : passes row i runner peak rest) :
    row.size = 4 * 248320 ∧ scores row i = peak ∧
    runner ≠ i ∧ scores row runner = rest ∧
    (∀ j : Fin 248320, expField (word row j.val) < 255) ∧
    (∀ j, j ≠ i → scores row j ≤ rest) := by
  simp only [passes, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, List.all_eq_true, List.mem_range,
    decide_eq_true_eq, Bool.or_eq_true] at test
  refine ⟨test.1.1.1.1, test.1.1.1.2, test.1.1.2, test.1.2, fun j => (test.2 _ j.isLt).1, ?_⟩
  intro j ne
  exact (test.2 _ j.isLt).2.resolve_left (fun eq => ne (Fin.ext eq))

def eighth : Int := 2^146

def audit (source packed gpu : ByteArray) : Bool :=
  passes source 1698 13792 (149 * eighth) (144 * eighth) &&
  passes packed 6851 10033 (145 * eighth) (142 * eighth) &&
  passes gpu 6851 1698 (148 * eighth) (147 * eighth)

theorem audit_sound (source packed gpu : ByteArray) (test : audit source packed gpu) :
    Wins (scores source) 1698 ∧ Wins (scores packed) 6851 ∧ Wins (scores gpu) 6851 ∧
    ¬Wins (scores packed) 1698 ∧ ¬Wins (scores gpu) 1698 := by
  simp only [audit, Bool.and_eq_true] at test
  obtain ⟨_, a, _, _, _, b⟩ := passes_sound _ _ _ _ _ test.1.1
  obtain ⟨_, c, _, _, _, d⟩ := passes_sound _ _ _ _ _ test.1.2
  obtain ⟨_, e, _, _, _, f⟩ := passes_sound _ _ _ _ _ test.2
  have p : 0 < eighth := Int.pow_pos (by decide)
  obtain ⟨s, w, nw⟩ := weight_witness _ _ _ p a b c d
  obtain ⟨_, g, ng⟩ := swift_witness _ _ _ p a b e f
  exact ⟨s, w, g, nw, ng⟩

end Reference
