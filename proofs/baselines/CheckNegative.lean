import Generation
import Timing
import FirstChoice

/-! Small failures the same checkers used for real recordings must detect. -/

namespace Regression

-- Equality is insufficient under the timer rounding model.
example : Work.timingCheck [202] [99] 2 1 1 1 = true := rfl
example : Work.timingCheck [200] [100] 2 1 1 1 = false := rfl
example : Work.timingCheck [202, 199] [99, 100] 2 1 2 1 = false := rfl
example : Work.timingCheck [202] [99] 2 1 2 1 = false := rfl

-- The middle pair, including duplicates, must be averaged before
-- dividing. Computing the ratio from rounded rates gives 1.999 instead.
def earlier := [4000000000, 1000000000, 2000000000, 1000000000]
def later := [1000000000, 500000000, 500000000, 2000000000]
example : Timing.twiceMedian [12, 1, 4] = 8 := by decide
example : Timing.rounded 5 2 = 3 := by decide
example : Timing.MedianRates earlier later 10 667 1333 2000 := by decide
example : ¬ Timing.MedianRates earlier later 10 667 1333 1999 := by decide
example : ¬ Timing.MedianRates [] [] 10 0 0 0 := by decide

def trial : Timing.Outputs := ⟨[4,7], [[4,7],[4,7]], [[4,7],[4,7]], 8, 2, 5⟩
example : trial.check 10 = true := rfl
example : trial.check 5 = false := rfl
example : Timing.Outputs.check {trial with after := [[4,7],[7,4]]} 10 = false := rfl
example : Timing.Outputs.check {trial with vocab := 7} 10 = false := rfl

-- Two of three winners match but only one precedes the first mismatch.
def generation := Generation.check [0,2,1] [0,1,1]
example : generation [[0,1,1]] 3 1 3 1 2 = true := rfl
example : generation [[0,1,1]] 3 1 3 2 2 = false := rfl
example : generation [[0,1,1]] 3 1 3 0 2 = false := rfl
example : generation [[0,1,1]] 3 1 3 1 3 = false := rfl
example : generation [[0,1,2]] 3 1 3 1 2 = false := rfl

-- A pair of matching but stale RNG states must still fail. Check the
-- xorshift state, before the output multiplier, on known first steps.
example : Generation.Seeded [2] [2] 3 1 42 1409286176 1409286176 :=
  Generation.sampled rfl
example : ¬ Generation.Seeded [2] [2] 3 1 42 42 42 := by
  intro h
  exact (by decide : 42 ≠ Generation.draws 1 42) h.2.2.2.2.2.1
example : ¬ Generation.Seeded [2] [1] 3 1 42 1409286176 1409286176 := by
  intro h
  exact (by decide : ([2] : List Nat) ≠ [1]) h.2.2.2.1

-- Little endian, token zero at the low end. Negative peaks in magnitude,
-- tied winners, infinities and NaNs exercise separate bit tests.
def scores (a b c : Nat) := a + (b <<< 32) + (c <<< 64)
def tied := scores 0xff7fffff 0x3f800000 0x3f800000
example : FirstChoice.valid tied 3 1 = true := rfl
example : FirstChoice.valid tied 3 2 = false := rfl
example : StrictPair.checkRow tied 3 1 2 = false := rfl
example : FirstChoice.valid (scores 0x7f800000 0x40000000 0) 3 1 = false := rfl
example : FirstChoice.valid (scores 0 0x40000000 0xffc00000) 3 1 = false := rfl
example : StrictPair.checkRow (scores 0xff7fffff 0x40000000 0x3f800000) 3 1 2 = true := rfl
example : StrictPair.checkRow (scores 0x3f800001 0x40000000 0x3f800000) 3 1 2 = false := rfl

end Regression
