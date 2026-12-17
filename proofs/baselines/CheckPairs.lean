import RowLiteral
import StrictPair
open Lean Elab Term

-- Only data comes from the elaborator. The kernel checks the concrete
-- integer rows with StrictPair.check and the proof with StrictPair.checked.
-- Hashes and the independent scalar traversal live in check-disagreements.
elab "scorePairs%" : term => do
  let some root ← IO.getEnv "SCORE_PAIRS_DIR" | throwError "Missing score pairs"
  let records ← IO.FS.lines "baselines/disagreements.tsv"
  let mut entries := []
  for line in records, i in [:records.size] do
    let file :: _ :: _ :: _ :: _ :: fields := line.splitOn "\t"
      | throwError "Invalid row metadata"
    unless file == ((toString (1001+i)).drop 1 ++ ".rows") do throwError "Wrong row order"
    let some [width,a,u,b,v] := fields.mapM String.toNat?
      | throwError "Invalid score fields"
    let n := 4 * width
    let data ← IO.FS.readBinFile ((System.FilePath.mk root) / file)
    unless data.size == 2*n do throwError "Missing full-vocabulary scores"
    let values := [rowLiteral data 0 n, rowLiteral data n n, width, a, u, b, v]
    entries := mkAppN (mkConst ``StrictPair.Pair.mk) (values.map mkRawNatLit).toArray :: entries
  Meta.mkListLit (mkConst ``StrictPair.Pair) entries.reverse

namespace Recorded

set_option maxHeartbeats 120000000
set_option maxRecDepth 8192

def pairs : List StrictPair.Pair := scorePairs%

theorem all_pairs : pairs.length = 91 ∧ ∀ p ∈ pairs, StrictPair.Disagree p :=
  ⟨rfl, StrictPair.checked rfl⟩

#print axioms all_pairs

end Recorded
