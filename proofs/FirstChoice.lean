import StrictPair

/-!
Some first differences have tied maxima. Check a positive, finite peak
against all IDs, then check all lower IDs against its binary32 predecessor.
This gives the same lowest-index tie rule as the scalar traversal.
-/
namespace FirstChoice
open Reference

structure Pair where
  left : Nat
  right : Nat
  width : Nat
  a : Nat
  b : Nat

def valid (row width a : Nat) : Bool :=
  let peak := WordCap.word row a
  decide (a < width) && WordCap.checkSigned row width a peak &&
    WordCap.checkSigned row a a (peak - 1)

def Winner (row width a : Nat) : Prop :=
  a < width ∧ ∀ i < width,
    Binary32.finite (WordCap.word row i) ∧
    (units (WordCap.word row i) < units (WordCap.word row a) ∨
     (units (WordCap.word row i) = units (WordCap.word row a) ∧ a ≤ i))

theorem winner {row width a : Nat} (h : valid row width a) : Winner row width a := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨inside, allRows⟩, lower⟩ := h
  have peak := WordCap.signedBounds _ _ _ _ allRows
  refine ⟨inside, ?_⟩
  intro i hi
  constructor
  · have size : WordCap.word row i < 4294967296 := Nat.mod_lt _ (by decide)
    have := WordCap.signedFinite _ _ _ _ allRows i hi
    unfold Binary32.finite expField
    omega
  by_cases eq : i = a
  · subst i
    exact Or.inr ⟨rfl, Nat.le_refl _⟩
  by_cases lt : i < a
  · have cap := WordCap.signedBounds _ _ _ _ lower
    have weak := StrictPair.signed_le cap.2 (WordCap.signedSound _ _ _ _ lower i lt eq).2
    have strict := Binary32.positive_order (WordCap.word row a - 1) (WordCap.word row a)
      (by omega) (by omega)
    exact Or.inl (Int.lt_of_le_of_lt weak strict)
  · have weak := StrictPair.signed_le peak.2 (WordCap.signedSound _ _ _ _ allRows i hi eq).2
    omega

def check (p : Pair) : Bool :=
  decide ((p.width = 200058 ∨ p.width = 248320) ∧ p.a ≠ p.b) &&
  valid p.left p.width p.a && valid p.right p.width p.b

def Disagree (p : Pair) : Prop :=
  (p.width = 200058 ∨ p.width = 248320) ∧ p.a ≠ p.b ∧
  Winner p.left p.width p.a ∧ Winner p.right p.width p.b

theorem checked {xs : List Pair} (h : xs.all check) : ∀ p ∈ xs, Disagree p := by
  intro p hp
  have ok := List.all_eq_true.mp h p hp
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ⟨ok.1.1.1, ok.1.1.2, winner ok.1.2, winner ok.2⟩

end FirstChoice
