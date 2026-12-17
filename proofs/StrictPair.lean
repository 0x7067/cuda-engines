import WordCap
import Binary32

/-!
Strict disagreements between two captured logit rows. Each row is read
as width little-endian binary32 words, one low word per vocabulary ID.
The peak and runner-up scores are taken directly from those words.
The winner is unique, but multiple tokens may tie for second place.
The row source and the histories used to compute it are external facts.
-/
namespace StrictPair
open Reference

structure Pair where
  left : Nat
  right : Nat
  width : Nat
  a : Nat
  u : Nat
  b : Nat
  v : Nat

def checkRow (row width first runner : Nat) : Bool :=
  let peak := WordCap.word row first
  let cap := WordCap.word row runner
  decide (first < width ∧ runner < width ∧ first ≠ runner) &&
    decide (0 < peak ∧ peak < 0x7f800000 ∧ cap < peak) &&
    WordCap.checkSigned row width first cap

def check (p : Pair) : Bool :=
  decide ((p.width = 200058 ∨ p.width = 248320) ∧ p.a ≠ p.b) &&
    checkRow p.left p.width p.a p.u && checkRow p.right p.width p.b p.v

def score (row : Nat) {width : Nat} (i : Fin width) := units (WordCap.word row i.val)

def Ranked (row width first runner : Nat) : Prop :=
  ∃ ha : first < width, ∃ hu : runner < width,
    let a : Fin width := ⟨first, ha⟩
    let u : Fin width := ⟨runner, hu⟩
    (∀ i : Fin width, Binary32.finite (WordCap.word row i.val)) ∧
    Wins (score row) a ∧ a ≠ u ∧ 0 < score row u ∧
    (∀ i, i ≠ a → score row i ≤ score row u)

def Disagree (p : Pair) : Prop :=
  (p.width = 200058 ∨ p.width = 248320) ∧ p.a ≠ p.b ∧
    Ranked p.left p.width p.a p.u ∧ Ranked p.right p.width p.b p.v

-- Negative values, including negative zero, cannot exceed a positive
-- runner even when their magnitude is larger.
theorem signed_le {w cap : Nat} (valid : cap < 0x7f800000)
    (bound : w < 2147483648 → w ≤ cap) : units w ≤ units cap := by
  by_cases positive : w < 2147483648
  · rcases Nat.lt_or_eq_of_le (bound positive) with lt | rfl
    · exact Int.le_of_lt (Binary32.positive_order _ _ lt (by omega))
    · exact Int.le_refl _
  · simp only [units, if_neg positive, if_pos (show cap < 2147483648 by omega)]
    omega

theorem ranked {row width first runner : Nat} (h : checkRow row width first runner = true) :
    Ranked row width first runner := by
  simp only [checkRow, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨ha, hu, distinct⟩, _, peak, gap⟩, packed⟩ := h
  let a : Fin width := ⟨first, ha⟩
  let u : Fin width := ⟨runner, hu⟩
  have cap := WordCap.signedBounds _ _ _ _ packed
  have rest (i : Fin width) (ne : i ≠ a) : score row i ≤ score row u :=
    signed_le cap.2 (WordCap.signedSound _ _ _ _ packed i.val i.isLt
      (fun same => ne (Fin.ext same))).2
  have strict : score row u < score row a :=
    Binary32.positive_order _ (WordCap.word row first) gap (by omega)
  have positive := Binary32.positive_order 0 _ cap.1 (by omega)
  rw [show units 0 = 0 by decide] at positive
  refine ⟨ha, hu, ?_, strict_peak (score row) a _ _ rfl rest strict,
    fun same => distinct (congrArg Fin.val same), positive, rest⟩
  intro i
  have size : WordCap.word row i.val < 4294967296 := Nat.mod_lt _ (by decide)
  have := WordCap.signedFinite _ _ _ _ packed i.val i.isLt
  unfold Binary32.finite expField
  omega

theorem sound (p : Pair) : check p = true → Disagree p := by
  intro h
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, ranked h.1.2, ranked h.2⟩

theorem checked {xs : List Pair} (h : xs.all check = true) : ∀ p ∈ xs, Disagree p :=
  fun p present => sound p (List.all_eq_true.mp h p present)

end StrictPair
