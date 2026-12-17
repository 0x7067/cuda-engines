import Vision

open Vision

-- Minimum is printed with seven decimals. Check it to half a unit using
-- all rows for the lower bound and at least one row for the upper bound.
def checkMinimum (value : String) (xs : List Stats) : IO Unit := do
  let [whole, frac] := value.splitOn "." | throw <| IO.userError "Missing minimum cosine"
  let some raw := (whole ++ frac).toNat? | throw <| IO.userError "Bad minimum cosine"
  unless (whole == "0" || whole == "1") && frac.length == 7 && 0 < raw && raw ≤ 10000000 do
    throw <| IO.userError "Expected a positive minimum with seven decimals"
  let twice := 2 * (raw : Int)
  unless within xs twice do
    throw <| IO.userError s!"Incorrect reported minimum {value}"

def main (args : List String) : IO Unit := do
  let [report, cpu, cuda, pair] := args.map System.FilePath.mk
    | throw <| IO.userError "Expected report, CPU, CUDA and before/after directories"
  let lines ← IO.FS.lines (report / "VISION.md")
  let table := lines.filter fun s => s.startsWith "| " && !s.startsWith "| Encoder "
  unless table.size == 18 do throw <| IO.userError "Expected 18 vision comparisons"
  let mut count := 0
  let mut passes := 0
  for (engine, rows, width) in [("qwen", 64, 5120), ("qwen4", 64, 2048), ("inkling", 256, 2304)] do
    let read := fun (path : System.FilePath) => do
      let bytes ← IO.FS.readBinFile path
      unless capture bytes (rows*width) do
        throw <| IO.userError s!"Wrong size or nonfinite value in {path}"
      return bytes
    let a ← read (cpu / s!"{engine}.bf16")
    let b ← read (cuda / s!"{engine}.bf16")
    let c ← read (pair / s!"{engine}-before.bf16")
    let d ← read (pair / s!"{engine}-after.bf16")
    let keys := List.range width
    for (nameX, x, nameY, y) in [("before", c, "after", d), ("CPU", a, "before", c),
        ("CPU", a, "after", d), ("CUDA", b, "before", c), ("CUDA", b, "after", d),
        ("CPU", a, "CUDA", b)] do
      let ["", e, left, right, bytes, low, _, _, status, ""] :=
          (table[count]!.splitOn "|").map String.trim
        | throw <| IO.userError "Malformed vision comparison"
      let title := s!"{engine} {nameX} to {nameY}"
      unless (engine, nameX, nameY) == (e, left, right) &&
             bytes == (if Trace.sameBytes x y then "yes" else "no") do
        throw <| IO.userError s!"Wrong comparison or equality for {title}"
      let xs := (List.range rows).map fun i =>
        measure keys (coordinate x width i) (coordinate y width i)
      unless xs.all defined do throw <| IO.userError s!"Zero norm in {title}"
      let pass := xs.all (meets 199 200)
      unless status == (if pass then "pass" else "FAIL") do
        throw <| IO.userError s!"Incorrect threshold verdict for {title}"
      checkMinimum low xs
      if nameX == "CPU" && nameY == "CUDA" then
        let conflicts := xs.zipIdx.filterMap fun (s, i) =>
          if meets 19601 20000 s then none else some i
        IO.println s!"{engine} rows incompatible with 0.995 on both references {conflicts}"
      if pass then passes := passes + 1
      count := count + 1
  IO.println s!"Checked all {count} byte flags, minimum cosines and threshold verdicts ({passes} pass)"
