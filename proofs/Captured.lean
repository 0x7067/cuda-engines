import Binary32
import WordCap

/-!
Swift row 52. The concrete proof in baselines/CheckWitness.lean uses a
natural number per row, with word zero in its low 32 bits. A single
packed check bounds every losing magnitude. For this row that stronger
bound holds even for negative scores. No approximation or tie rule.
-/
namespace Captured
open Reference

def score (row : Nat) (i : Fin 248320) := units (WordCap.word row i.val)

theorem magnitude {w cap : Nat} (size : w < 4294967296) (valid : cap < 0x7f800000)
    (bound : w % 2147483648 ≤ cap) : Binary32.finite w ∧ units w ≤ units cap := by
  constructor
  · unfold Binary32.finite expField
    omega
  · by_cases sign : w < 2147483648
    · rw [Nat.mod_eq_of_lt sign] at bound
      rcases Nat.lt_or_eq_of_le bound with h|rfl
      · exact Int.le_of_lt (Binary32.positive_order w cap h (by omega))
      · exact Int.le_refl _
    · simp only [units, if_neg sign, if_pos (show cap < 2147483648 by omega)]
      omega

def check (row : Nat) (first runner : Fin 248320) (peak cap : Nat) : Bool :=
  first != runner && peak < 0x7f800000 && cap < peak &&
  WordCap.word row first.val == peak && WordCap.word row runner.val == cap &&
  WordCap.check row 248320 first.val cap

def Ranked (row : Nat) (first runner : Fin 248320) (peak rest : Int) : Prop :=
  (∀ i : Fin 248320, Binary32.finite (WordCap.word row i.val)) ∧
  score row first = peak ∧ first ≠ runner ∧ score row runner = rest ∧
  (∀ i, i ≠ first → score row i ≤ rest)

theorem ranked {row : Nat} {first runner : Fin 248320} {peak cap : Nat}
    (h : check row first runner peak cap) :
    Ranked row first runner (units peak) (units cap) := by
  simp only [check, Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨distinct, pos⟩, gap⟩, win⟩, next⟩, others⟩ := h
  have loses (i : Fin 248320) (ne : i ≠ first) :=
    magnitude (w := WordCap.word row i.val)
      (Nat.mod_lt _ (by decide : 0 < 4294967296)) (Nat.lt_trans gap pos)
      (WordCap.sound _ _ _ _ others _ i.isLt (fun same => ne (Fin.ext same)))
  refine ⟨?_, congrArg units win, distinct, congrArg units next, fun i ne => (loses i ne).2⟩
  intro i
  by_cases he : i = first
  · rw [he, win]
    unfold Binary32.finite expField
    omega
  · exact (loses i he).1

def audit (src packed gpu : Nat) : Bool :=
  check src 1698 13792 0x41950000 0x41900000 &&
  check packed 6851 10033 0x41910000 0x418e0000 &&
  check gpu 6851 1698 0x41940000 0x41930000

def Verdict (src packed gpu : Nat) : Prop :=
  Ranked src 1698 13792 (149 * eighth) (144 * eighth) ∧
  Ranked packed 6851 10033 (145 * eighth) (142 * eighth) ∧
  Ranked gpu 6851 1698 (148 * eighth) (147 * eighth) ∧
  Wins (score src) 1698 ∧ Wins (score packed) 6851 ∧ Wins (score gpu) 6851 ∧
  ¬Wins (score packed) 1698 ∧ ¬Wins (score gpu) 1698

set_option maxRecDepth 8192 in
theorem disagreement (src packed gpu : Nat) (h : audit src packed gpu) : Verdict src packed gpu := by
  simp only [audit, Bool.and_eq_true] at h
  have a := ranked h.1.1
  have b := ranked h.1.2
  have c := ranked h.2
  have p : 0 < eighth := Int.pow_pos (by decide)
  obtain ⟨s, m, nm⟩ := weight_witness _ _ _ p a.2.1 a.2.2.2.2 b.2.1 b.2.2.2.2
  obtain ⟨_, g, ng⟩ := swift_witness _ _ _ p a.2.1 a.2.2.2.2 c.2.1 c.2.2.2.2
  exact ⟨a, b, c, s, m, g, nm, ng⟩

end Captured
