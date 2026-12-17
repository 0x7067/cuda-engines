import Reference

-- I/O is outside the proof. Reference.audit_sound gives the implication
-- for the three byte strings extracted here, regardless of their provenance.
def readRow (root : System.FilePath) (rowOnly : Bool) (name : String) : IO ByteArray := do
  let path := root / (name ++ (if rowOnly then ".row52" else ".f32"))
  let width := 4 * 248320
  if (← path.metadata).byteSize.toNat != (if rowOnly then 1 else 127) * width then
    throw <| IO.userError s!"Unexpected logit size for {path}"
  let data ← IO.FS.readBinFile path
  return if rowOnly then data else data.extract (52 * width) (53 * width)

def main (args : List String) : IO Unit := do
  let (dir, rowOnly) ← match args with
    | [dir] => pure (dir, false)
    | ["row52", dir] => pure (dir, true)
    | _ => throw <| IO.userError "Expected [row52] Swift control directory"
  let src ← readRow dir rowOnly "bf16"
  let packed ← readRow dir rowOnly "reconstructed-dense"
  let gpu ← readRow dir rowOnly "dense8-k8v5"
  unless Reference.audit src packed gpu do
    throw <| IO.userError "Witness rejected"
  IO.println "Swift row 52 checked across all 248320 tokens. BF16 1698, packed CPU 6851, CUDA 6851."
