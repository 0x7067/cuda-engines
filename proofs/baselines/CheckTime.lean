import Timing

-- Check test_reference output directly. Parse decimal digits without
-- floating point. timing.py checks the accompanying summary and medians.
def field (label s : String) : IO Nat := do
  unless s.startsWith label do throw <| IO.userError s!"Expected {label}"
  let some value := (s.drop label.length).toNat?
    | throw <| IO.userError s!"Expected digits in {s}"
  return value

-- The recheck preserved each timed generation. Read the serial reference
-- from the independent full-score capture, including the prefill ID.
def generations (tokens serial : System.FilePath) : IO (Timing.Outputs × List Nat) := do
  let some pack := tokens.fileStem | throw <| IO.userError "Missing pack name"
  let index ← IO.FS.lines serial
  let #[row] := index.filter (·.startsWith s!"{pack}/serial.greedy\t248320\t")
    | throw <| IO.userError "Expected one serial reference"
  let ref ← ((row.splitOn "\t").drop 2).mapM (field "")
  let lines ← IO.FS.lines tokens
  unless lines.size == 40 do throw <| IO.userError "Missing timed generations"
  let mut old := []
  let mut new := []
  for i in [:10] do
    let depth := 4*((i/2+1+i%2)%2)
    let mut ids := []
    for j in [:4] do
      let parts := lines[4*i+j]!.splitOn " "
      unless parts.length == 69 && parts.take 5 ==
          ["generated",toString (i/2+1),toString (i%2),toString depth,toString j] do
        throw <| IO.userError "Unexpected timing order or output length"
      ids := ids ++ (← (parts.drop 5).mapM (field ""))
    if depth == 0 then old := ids :: old else new := ids :: new
  return (⟨ref, old, new, 248320, 256, 1⟩, ← Timing.greedySource index pack)

def main (args : List String) : IO Unit := do
  let file :: num :: den :: extra := args
    | throw <| IO.userError "Expected a timing file, a speedup fraction and optional token files"
  let n ← field "" num
  let d ← field "" den
  unless d > 0 && n ≥ d do throw <| IO.userError "Expected a speedup bound of at least one"
  let lines ← IO.FS.lines file
  unless lines.size == 12 do throw <| IO.userError "Expected five pairs and two summary lines"
  let mut old := []
  let mut new := []
  -- Each prompt's first ID comes from prefill and is outside the timer.
  let work := 4 * (64 - 1)
  for i in [:10] do
    let ["Qwen", pair, order, mode, count, time, "EXACT"] := lines[i]!.splitOn " "
      | throw <| IO.userError "Missing exact parity or malformed sample"
    let j ← field "pair=" pair
    let k ← field "order=" order
    let depth ← field "mtp=" mode
    let tokens ← field "tokens=" count
    unless j == i/2+1 && k == i%2 && depth == 4*((j+k)%2) && tokens == work do
      throw <| IO.userError "Mismatched samples"
    let [ms, fraction] := time.splitOn "."
      | throw <| IO.userError "Expected six decimal places"
    unless fraction.length == 6 do throw <| IO.userError "Wrong precision"
    let ns := (← field "ms=" ms) * 1000000 + (← field "" fraction)
    if depth == 0 then old := ns :: old else new := ns :: new
  let label := s!"Qwen MTP4 {file}"
  match extra with
  | [] => Timing.bound label old new n d 5 1
  | [tokens,serial] =>
    unless (System.FilePath.mk file).withExtension "tokens" == System.FilePath.mk tokens do
      throw <| IO.userError "Mismatched timing and token files"
    let (runs, source) ← generations tokens serial
    let some pack := (System.FilePath.mk tokens).fileStem | throw <| IO.userError "Missing pack name"
    Timing.compare (label ++ Timing.sourceNote pack) old new n d 5 1 runs (some source)
  | _ => throw <| IO.userError "Expected both timed tokens and reference"
  IO.println s!"{file} every measured MTP4 run beats every serial run by a factor > {n}/{d} ({work} tokens)"
