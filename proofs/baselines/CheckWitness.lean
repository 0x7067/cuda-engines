import RowLiteral
import Captured
open Lean Elab Term

elab "fromRow% " name:str : term => do
  let some dir ← IO.getEnv "ROW52_DIR" | throwError "Missing row directory"
  let data ← IO.FS.readBinFile ((System.FilePath.mk dir) / (name.getString ++ ".row52"))
  unless data.size == 248320 * 4 do throwError "Invalid row size"
  return mkRawNatLit (rowLiteral data 0 data.size)

-- The elaborator only supplies natural number literals. The theorem
-- concerns those concrete rows. The input manifest and both readers
-- are outside the kernel, as is the origin of every score.
namespace Swift

set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

def checkpoint : Nat := fromRow% "bf16"
def converted : Nat := fromRow% "reconstructed-dense"
def cuda : Nat := fromRow% "dense8-k8v5"

theorem row52 : Captured.Verdict checkpoint converted cuda :=
  Captured.disagreement _ _ _ rfl

#print axioms row52

end Swift
