import RowLiteral
import FirstChoice
open Lean Elab Term

-- Unlike the strict pairs, these first differences include ties.
-- Read every word, even when the winning IDs were already known.
elab "firstRows% " label:str : term => do
  let (env, file) ← match label.getString with
    | "qwen" => pure ("FIRST_DIR", "first.tsv")
    | "moe" => pure ("CONTINUATION_FIRST_DIR", "continuation-first.tsv")
    | "fast" => pure ("FAST_DIR", "fast-verify.tsv")
    | _ => throwError "Unexpected score collection"
  let some path ← IO.getEnv env | throwError "Set {env}"
  let lines ← IO.FS.lines (System.FilePath.mk "baselines" / file)
  let mut entries := []
  for line in lines do
    let (name, fields) ← match line.splitOn "\t" with
      | [name, width, a, b] => pure (name, [width, a, b])
      | [name, "swift", "default", "fast", _, width, a, u, b, v] =>
        pure (name, [width, a, u, b, v])
      | _ => throwError "Malformed first difference"
    let some (width :: ids) := fields.mapM String.toNat? | throwError "Expected integer IDs"
    let fast := label.getString == "fast"
    unless ids.length == (if fast then 4 else 2) do throwError "Unexpected columns"
    let bytes ← IO.FS.readBinFile (System.FilePath.mk path / name)
    let n := width * 4
    unless bytes.size == 2*n do throwError "Wrong score count in {name}"
    let values := rowLiteral bytes 0 n :: rowLiteral bytes n n :: width :: ids
    let ctor := if fast then ``StrictPair.Pair.mk else ``FirstChoice.Pair.mk
    entries := mkAppN (mkConst ctor) (values.map mkRawNatLit).toArray :: entries
  let type := if label.getString == "fast" then ``StrictPair.Pair else ``FirstChoice.Pair
  Meta.mkListLit (mkConst type) entries.reverse

namespace Recorded

set_option maxHeartbeats 120000000
set_option maxRecDepth 8192

def qwen : List FirstChoice.Pair := firstRows% "qwen"
def moe : List FirstChoice.Pair := firstRows% "moe"
def fast : List StrictPair.Pair := firstRows% "fast"

theorem first_differences :
    qwen.length = 16 ∧ moe.length = 24 ∧ fast.length = 4 ∧
    (∀ p ∈ qwen ++ moe, FirstChoice.Disagree p) ∧
    (∀ p ∈ fast, StrictPair.Disagree p) :=
  ⟨rfl, rfl, rfl, FirstChoice.checked rfl, StrictPair.checked rfl⟩

#print axioms first_differences

end Recorded
