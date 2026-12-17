import Work

/- The archive checkers validate the underlying trials, rows and timing bounds.
   Here we join those records by build and file, excluding the fixed reruns
   and cumulative comparisons. Digest equality refers to recorded SHA-256
   values. Recomputing the digests requires the original binary captures. -/
namespace HistoryResults

abbrev Scores := Std.HashMap String (String × List String)

def readScores (dir : System.FilePath) (q4 : Bool) : IO Scores := do
  let stem := if q4 then "revisions" else "panels"
  let manifest := if q4 then "revisions.sha256" else "panel-data.sha256"
  let hashes ← IO.FS.lines (dir / manifest)
  let ids ← IO.FS.lines (dir / (stem ++ ".tsv"))
  unless hashes.size == ids.size && ids.size == (if q4 then 104 else 37) do
    throw <| IO.userError "Incomplete score records"
  let mut digests : Std.HashMap String String := {}
  for entry in hashes do
    let [sha, name] := entry.splitOn "  " | throw <| IO.userError "Malformed digest"
    unless !digests.contains name && sha.length == 64 && sha.toList.all ("0123456789abcdef".contains ·) do
      throw <| IO.userError s!"Bad or duplicate digest for {name}"
    digests := digests.insert name sha
  let mut rows : Scores := {}
  for line in ids do
    let file :: width :: picks := line.splitOn "\t" | throw <| IO.userError "Missing predictions"
    let some sha := digests.get? file | throw <| IO.userError s!"No digest for {file}"
    let vocab := if file.startsWith "inkling/" then 200058 else 248320
    unless !rows.contains file && width == toString vocab &&
           picks.length == (if file.endsWith ".panel" then 128 else 127) &&
           picks.all (fun s => (s.toNat?.getD vocab) < vocab) do
      throw <| IO.userError s!"Invalid history score record for {file}"
    rows := rows.insert file (sha, picks)
  return rows

structure Run where
  rev : String
  mode : String
  stable : Bool
  prompts : List String
  trace : List String
  panel : List String
  hashes : List String
  times : List Nat
  deriving Inhabited

-- For a panel, stability requires the warm-up and all five repeats to
-- agree with the capture. Any CHANGED marker therefore rules it out.
def observation (scores : Scores) (engine rev mode : String) (lines : Array String) : IO Run := do
  let q4 := engine == "qwen4"
  let stem := if q4 then s!"{rev}/{mode}" else s!"{engine}/{rev}"
  let some (hash, panel) := scores.get? (stem ++ ".panel") | throw <| IO.userError s!"No panel {stem}"
  let mut times := []
  let mut stable := true
  for j in [1:6] do
    let tokens := lines[j]!.splitOn " "
    let fields := if q4 then tokens.drop 1 else tokens
    let "repeat" :: n :: "prefill_ns" :: _ :: "decode_ns" :: t :: status := fields
      | throw <| IO.userError "Missing decode timing"
    let some ns := t.toNat? | throw <| IO.userError "Invalid duration"
    unless n == toString j && ns > (if q4 then 0 else 2) && (!q4 || tokens.head? == some mode) &&
           (status == ["EXACT"] || (!q4 && status.head? == some "CHANGED")) do
      throw <| IO.userError s!"Bad repeat in {stem}"
    stable := stable && status == ["EXACT"]
    times := ns :: times
  let header := lines[0]!.splitOn " "
  if q4 then
    let some (h, trace) := scores.get? (stem ++ ".f32") | throw <| IO.userError s!"No trace {stem}"
    let ["prefill_id", pick] := header.drop 129 | throw <| IO.userError "Missing prefill ID"
    unless header.take 129 == [mode, "decode_ids"] ++ trace && (pick.toNat?.getD 248320) < 248320 &&
           lines[6]! == s!"{mode} 127 + 128 full vocabulary logit rows" do
      throw <| IO.userError s!"Different timed trace {stem}"
    return ⟨rev, mode, stable, [pick], trace, panel, [h, hash], times.mergeSort⟩
  let (pp, width) := if engine == "qwen" then ("144", 248320) else ("64", 200058)
  let "captured" :: "128" :: "rows" :: vocab :: capture := lines[6]!.splitOn " "
    | throw <| IO.userError s!"Missing capture {stem}"
  let ids := if capture.isEmpty then header.drop 4 else capture.drop 1
  let (prompts, decoded) := ids.zipIdx.partition fun p => p.2 % 33 == 0
  unless header.take 4 == ["panel", mode, pp, "128"] && ids.length == 132 &&
         vocab == toString width && prompts.all (fun p => (p.1.toNat?.getD width) < width) &&
         (capture.isEmpty || capture.head? == some "CHANGED") && decoded.map Prod.fst == panel do
    throw <| IO.userError s!"Different panel IDs or KV mode for {stem}"
  return ⟨rev, mode, stable && capture.isEmpty, prompts.map Prod.fst, [], panel, [hash], times.mergeSort⟩

def category (a b : Run) : Nat :=
  if !a.stable || !b.stable then 0 else if a.mode != b.mode then 1
  else if a.prompts != b.prompts || a.trace != b.trace || a.panel != b.panel then 2
  else if a.hashes != b.hashes then 3 else 4

def decimal (n : Nat) : String := s!"{n/1000}.{(toString (1000 + n%1000)).drop 1}"

def hitCount (xs ys : List String) : String :=
  toString ((xs.zip ys).filter (fun p => p.1 == p.2)).length

def transition (engine label line : String) (a b : Run) : IO (Option String) := do
  let q4 := engine == "qwen4"
  let terms := if q4 then 1 else 4
  let x := a.times
  let y := b.times
  -- Strict outward endpoints in thousandths, from sorted nanoseconds.
  let lo := (1000 * (2*x[0]! - terms) - 1) / (2*y[4]! + terms)
  let hi := 1000 * (2*x[4]! + terms) / (2*y[0]! - terms) + 1
  let key := if q4 then [a.rev, b.rev, a.mode] else [engine, a.rev, b.rev]
  let parity := if q4 then [if a.prompts == b.prompts && a.trace == b.trace then "same" else "different"]
                else [hitCount a.prompts b.prompts, hitCount a.panel b.panel]
  unless line.splitOn " " == key ++ ["decode", toString lo, toString hi] ++ parity do
    throw <| IO.userError s!"Invalid adjacent interval or parity for {label} {a.rev} to {b.rev}"
  if category a b != 4 || !Work.timingCheck x y 1 1 5 terms then return none
  let ratio := decimal ((2000*x[2]! + y[2]!) / (2*y[2]!))
  return some s!"| {label} | `{a.rev}` | `{b.rev}` | {ratio}× | ({decimal lo}, {decimal hi}) |"

def row (label : String) (bins : Array Nat) : String :=
  "| " ++ label ++ " | " ++ String.intercalate " | " (bins.toList.map toString) ++ " |"

def check (dir : System.FilePath) : IO Unit := do
  let mut totals := #[0, 0, 0, 0, 0, 0]
  let mut summary := #["| Series | Unstable IDs | KV changed | ID changed | Scores changed | Same captured scores | Also faster |",
                       "|---|---:|---:|---:|---:|---:|---:|"]
  let mut faster := #["| Series | From | To | Median ratio | Bounds over 25 ratios |", "|---|---|---|---:|---:|"]
  let builds ← IO.FS.lines (dir / "revisions.list")
  for q4 in [true, false] do
    let stem := if q4 then "revisions" else "panels"
    let scores ← readScores dir q4
    let data ← IO.FS.lines (dir / (stem ++ ".txt"))
    let bounds ← IO.FS.lines (dir / (stem ++ ".bounds"))
    unless data.size == (if q4 then 390 else 264) && bounds.size == (if q4 then 104 else 74) do
      throw <| IO.userError "Incomplete historical sweep"
    for group in [:2] do
      let engine := if q4 then "qwen4" else if group == 0 then "qwen" else "inkling"
      let label := (if q4 then #["Qwen4 BF16", "Qwen4 WHT4"] else #["Qwen3.8", "Inkling"])[group]!
      let names := (builds.filter (·.startsWith (engine ++ " "))).map (fun s => (s.drop (engine.length + 1)).take 7)
      unless names.size == (if q4 then 26 else 16+group) && names.toList.eraseDups.length == names.size do
        throw <| IO.userError "Wrong revision list"
      let mut bins := #[0, 0, 0, 0, 0, 0]
      let mut previous := none
      for rev in names, i in [:names.size] do
        let mode := if q4 then (if group == 0 then "bf16" else "wht4")
                    else if engine == "qwen" then "bf16" else if i < 11 then "fp8" else "wht4-swa-bf16"
        let j := if q4 then i*15 else (i + 16*group)*8
        let tag := if q4 then rev else s!"{engine} {rev}"
        unless data[j]! == s!"revision {tag}" do throw <| IO.userError s!"Wrong revision {tag}"
        let k := j+1 + (if q4 then 7*group else 0)
        let b ← observation scores engine rev mode (data.extract k (k+7))
        if let some a := previous then
          let bin := category a b
          bins := bins.modify bin (· + 1)
          let slot := if q4 then 4*(i-1)+2*group+1 else 2*(i-1+16*group)+1
          if let some detail ← transition engine label bounds[slot]! a b then
            bins := bins.modify 5 (· + 1)
            faster := faster.push detail
        previous := some b
      summary := summary.push (row label bins)
      totals := totals.zipWith (· + ·) bins
  let report ← IO.FS.lines (dir / "HISTORY-RESULTS.md")
  let n := (totals.toList.take 5).sum
  let highlights := (String.intercalate " " report.toList).splitOn "**"
  unless n == 81 && highlights[1]? == some s!"{totals[4]!} of {n}" &&
         highlights[3]? == some (toString totals[5]!) &&
         report.filter (·.trim.startsWith "|") == (summary.push (row "Total" totals)) ++ faster do
    throw <| IO.userError "Incorrect historical totals, categories or faster transitions"
  IO.println s!"Checked {n} adjacent comparisons, {totals[4]!} matching score digests, {totals[5]!} also faster"

end HistoryResults

def main (args : List String) : IO Unit := do
  let [dir] := args | throw <| IO.userError "Expected the baselines directory"
  HistoryResults.check dir
