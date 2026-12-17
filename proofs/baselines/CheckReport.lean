import Generation
import Timing

-- All labels come from the fixed lists of control and prompt names below.
-- Only integer literals are inserted into the proof statement.
def certifyGeneration (label : String) (cpu serial : List Nat) (runs : List (List Nat))
    (width count n common : Nat) : IO Unit := do
  let hits := Trace.matchCount cpu serial
  unless Generation.check cpu serial runs width count n common hits do
    throw <| IO.userError s!"Invalid generation {label}"
  let some path ← IO.getEnv "CUDA_TIMING_LEAN" | return
  IO.FS.withFile path .append fun out => do
    out.putStrLn s!"-- {label} prefix {common}/{n} matches {hits}/{n}"
    out.putStrLn s!"example : Generation.Verified {cpu} {serial} {runs} {width} {count} {n} {common} {hits} := Generation.sound rfl"

-- Recompute every top-1 fraction from the saved suggestions. Trace.check
-- validates the suggestions against the (large) binary input in check-controls.
abbrev Index := Std.HashMap String (List Nat)

def readIndex (path : System.FilePath) (expected : Nat) (greedy := false) (decode := false) : IO Index := do
  let mut records : Index := {}
  for line in ← IO.FS.lines path do
    let name :: width :: ids := line.splitOn "\t" | throw <| IO.userError "Malformed IDs"
    let vocab := if name.startsWith "inkling/" then 200058 else 248320
    let panel := name.endsWith ".panel"
    let ext := if decode then name.endsWith ".decode" else if greedy then name.endsWith ".greedy"
               else panel || name.endsWith ".f32"
    let num := if vocab == 200058 then 167 else if name.startsWith "swift/" then 1152 else 384
    unless !records.contains name && ext &&
           ids.length == (if decode then num else if greedy then 256 else if panel then 128 else 127) &&
           width.toNat? == some vocab do
      throw <| IO.userError s!"Incorrect shape or duplicate row list {name}"
    let values ← ids.mapM fun field => do
      let some id := field.toNat? | throw <| IO.userError "Invalid winner"
      unless id < vocab do throw <| IO.userError "Out of range"
      return id
    records := records.insert name values
  unless records.size == expected do throw <| IO.userError "Incomplete winners"
  return records

def getIds (records : Index) (path : String) : IO (List Nat) := do
  let some xs := records.get? path | throw <| IO.userError s!"No winners for {path}"
  return xs

def comparisons (dir : System.FilePath) (swift := false) : IO Unit := do
  let index ← readIndex (dir / (if swift then "swift-history.tsv" else "winners.tsv"))
    (if swift then 24 else 87)
  let report := if swift then "SWIFT-HISTORY.md" else "COMPARISONS.md"
  let header := if swift then "| Cache " else "| Pack "
  let mut used : Std.HashSet String := {}
  let mut pairs : Std.HashSet (String × String) := {}
  for line in ← IO.FS.lines (dir / report) do
    unless line.startsWith "| " && !line.startsWith header do continue
    let ["", model, ref, test, group, fraction, _, _, _, ""] := (line.splitOn "|").map String.trim
      | throw <| IO.userError "Bad comparison"
    unless (group == "trace" || group == "panel") && ref != test do
      throw <| IO.userError "Bad control"
    let suffix := if group == "trace" then ".f32" else ".panel"
    let key := fun id => if swift then id ++ "/" ++ model ++ suffix else model ++ "/" ++ id ++ suffix
    let a := key ref
    let b := key test
    let x ← getIds index a
    let y ← getIds index b
    unless !pairs.contains (a,b) && x.length == y.length &&
           fraction == s!"{Trace.matchCount x y}/{x.length}" do
      throw <| IO.userError s!"Duplicate or incorrect agreement {a} vs {b}"
    pairs := pairs.insert (a,b)
    used := (used.insert a).insert b
  unless pairs.size == (if swift then 28 else 135) && used.size == index.size do
    throw <| IO.userError "Incomplete comparison table"
  IO.println s!"Verified {pairs.size} top-1 fractions across {index.size} winner lists"

def revisionReport (dir : System.FilePath) : IO Unit := do
  let records ← readIndex (dir / "revisions.tsv") 104
  let notes ← IO.FS.lines (dir / "REVISIONS.md")
  let table := notes.filter fun line => line.startsWith "| `"
  let data ← IO.FS.lines (dir / "revisions.txt")
  unless table.size == 52 && data.size == 390 do
    throw <| IO.userError "Incomplete Qwen4 history"
  let mut seen : Std.HashSet String := {}
  for mode in ["bf16", "wht4"], m in [:2] do
    let mut ids := #[]
    let mut endTokens := #[]
    for i in [:26] do
      let ["revision", name] := data[15*i]!.splitOn " "
        | throw <| IO.userError "Missing Qwen4 revision"
      let stem := s!"{name}/{mode}"
      let trace ← getIds records (stem ++ ".f32")
      let panel ← getIds records (stem ++ ".panel")
      let fields := data[15*i+7*m+1]!.splitOn " "
      unless !seen.contains stem && (fields.take 129) == [mode,"decode_ids"] ++ trace.map toString &&
             fields.length == 131 && fields[129]? == some "prefill_id" do
        throw <| IO.userError s!"Timing records differ from winner list for {stem}"
      seen := seen.insert stem
      ids := ids.push (trace ++ panel)
      endTokens := endTokens.push fields[130]!
      let ["", build, cache, hits, _, prompt, _, _, _, _, ""] :=
          (table[26*m+i]!.splitOn "|").map String.trim
        | throw <| IO.userError "Bad history table"
      let picks := if i == 0 then "—" else s!"{Trace.matchCount ids[i-1]! ids[i]!}/255"
      let last := if i == 0 then "—" else if endTokens[i-1]! == endTokens[i]! then "yes" else "no"
      unless build == s!"`{name}`" && mode == cache && hits == picks && prompt == last do
        throw <| IO.userError s!"Wrong history parity for {stem}"
    let total := Trace.matchCount ids[0]! ids[25]!
    let [line] := notes.toList.filter (·.startsWith s!"- **{mode}** ")
      | throw <| IO.userError "Missing cumulative comparison"
    unless line.startsWith s!"- **{mode}** matched {total}/255 winners " do
      throw <| IO.userError "Bad cumulative agreement"
  IO.println "Verified all 52 Qwen4 historical winner fractions and 50 prefill comparisons"

-- Each timed output must equal a separately captured serial trajectory.
-- For the CPU controls report the first disagreement on that trajectory.
def generation (dir : System.FilePath) : IO Unit := do
  let index ← readIndex (dir / "greedy.tsv") 9 true
  let panels ← readIndex (dir / "winners.tsv") 87
  let decisions ← IO.FS.lines (dir / "first.tsv")
  let mut evidence := #[]
  let report ← IO.FS.lines (dir / "GREEDY.md")
  let table := report.filter fun line => line.startsWith "| " && !line.startsWith "| Pack "
  unless table.size == 24 do throw <| IO.userError "Expected 24 greedy comparisons"
  let mut row := 0
  let mut changed := 0
  let part := fun (xs : List Nat) i => (xs.drop (64*i)).take 64
  for pack in ["pi", "terminal", "cyber"] do
    let ids ← getIds index (pack ++ "/serial.greedy")
    let panel ← getIds panels (pack ++ "/native.panel")
    for i in [:4] do
      if panel[32*i]! != ids[64*i]! then
        changed := changed + 1
        evidence := evidence.push s!"{pack}-prefill-{i}-0.first\t248320\t{panel[32*i]!}\t{ids[64*i]!}"
    let runs ← IO.FS.lines (dir / "timings" / "recheck" / (pack ++ ".tokens"))
    unless runs.size == 40 do throw <| IO.userError "Incomplete generations"
    for i in [:40] do
      let pair := i/8 + 1
      let order := (i/4)%2
      let depth := ((pair + order)%2)*4
      let header := ["generated", toString pair, toString order, toString depth, toString (i%4)]
      unless runs[i]!.splitOn " " == header ++ (part ids (i%4)).map toString do
        throw <| IO.userError s!"Wrong generation or configuration for {pack} at run {i}"
    for method in ["bf16", if pack == "cyber" then "reconstructed" else "autoround"] do
      let ref ← getIds index s!"{pack}/{method}.greedy"
      for prompt in ["Python", "JSON", "Portuguese", "arithmetic"], i in [:4] do
        let a := part ref i
        let b := part ids i
        let n := (a.zip b).findIdx fun (x,y) => x != y
        let observed := (List.range 10).map fun j =>
          ((runs[4*j+i]!.splitOn " ").drop 5).filterMap String.toNat?
        let note := if method == "bf16" then Timing.sourceNote pack else ""
        certifyGeneration s!"{pack} {method}{note} {prompt}" a b observed 248320 10 64 n
        let diff := if n == 64 then "—" else s!"{a[n]!} / {b[n]!}"
        if n < 64 then
          evidence := evidence.push s!"{pack}-{method}-{i}-{n}.first\t248320\t{a[n]!}\t{b[n]!}"
        let ["", p, ctrl, label, common, first, count, same, ""] :=
            (table[row]!.splitOn "|").map String.trim
          | throw <| IO.userError "Malformed greedy comparison"
        let [num, "64"] := same.splitOn "/" | throw <| IO.userError "Malformed score count"
        let some identical := num.toNat? | throw <| IO.userError "Invalid score count"
        unless identical ≤ Trace.matchCount a b do throw <| IO.userError "Impossible score count"
        unless p == pack && ctrl == method && label == prompt && common == s!"{n}/64" &&
               first == diff && count == s!"{Trace.matchCount a b}/64" do
          throw <| IO.userError s!"Wrong first difference or top-1 count for {p}/{ctrl}/{label}"
        row := row + 1
  unless decisions == evidence && changed == 1 &&
      report.any (·.startsWith s!"The first predictions matched on {12-changed}/12 ") do
    throw <| IO.userError "Wrong first disagreement index or prefill comparison"
  IO.println "Verified 7680 generated IDs and all 24 common prefixes, first differences and counts"

-- The timing command hashes whole token IDs, with one UInt64 multiply per ID.
def sequenceHash (xs : List Nat) : String :=
  let digest := xs.foldl (fun (h : UInt64) x => (h ^^^ x.toUInt64) * 1099511628211) 14695981039346656037
  let digits := "0123456789abcdef".toList.toArray
  "hash=" ++ String.mk ((List.range 16).reverse.map fun i => digits[(digest.toNat / 16^i) % 16]!)

def continuations (dir : System.FilePath) : IO Unit := do
  let index ← readIndex (dir / "continuations.tsv") 12 false true
  let mut runs : Index := {}
  for line in ← IO.FS.lines (dir / "continuations.tokens") do
    let pack :: trial :: mode :: tokens := line.splitOn " "
      | throw <| IO.userError "Malformed continuation"
    let key := s!"{pack} {trial} {mode}"
    unless !runs.contains key && !tokens.isEmpty do throw <| IO.userError s!"Duplicate or empty {key}"
    let ids ← tokens.mapM fun s => do
      let some id := s.toNat? | throw <| IO.userError s!"Invalid token for {key}"
      unless id < (if pack == "inkling" then 200058 else 248320) do
        throw <| IO.userError s!"Out of range token for {key}"
      return id
    runs := runs.insert key ids
  let table := (← IO.FS.lines (dir / "CONTINUATIONS.md")).filter fun line =>
    line.startsWith "| " && !line.startsWith "| Pack "
  unless runs.size == 93 && table.size == 30 do throw <| IO.userError "Missing continuation records"
  let mut evidence := #[]
  let mut row := 0
  let mut count := 0
  for pack in ["qwen4", "unbound", "swift", "inkling"] do
    let ink := pack == "inkling"
    let swift := pack == "swift"
    let trials := if ink then ["python", "portuguese", "arithmetic"] else
      ["chat", "code", "math"] ++ (if swift then ["pt", "json", "count"] else [])
    let modes := if ink then (List.range 5).flatMap (fun i => [s!"serial{i+1}", s!"dspark{i+1}"])
                 else if swift then ["serial", "suffix", "dflash"]
                 else ["serial", "mtp1", "mtp2", "mtp3", "mtp4"]
    let controls := if ink then ["source", "head8"]
                    else ["bf16", if swift then "reconstructed-dense" else "reconstructed"]
    let size := fun (trial : String) => if ink then (if trial == "arithmetic" then 39 else 64)
                else if swift then 192 else 128
    let serial ← getIds index s!"{pack}/serial.decode"
    let mut offset := 0
    let mut hashes := #[]
    for trial in trials do
      let label := s!"{pack} {trial}"
      let prompt ← getIds runs (label ++ " prompt")
      unless prompt.length ≤ 128 do throw <| IO.userError s!"Long prompt {label}"
      let ids := (serial.drop offset).take (size trial)
      let digest := sequenceHash ids
      for mode in modes do
        unless (← getIds runs s!"{label} {mode}") == ids do
          throw <| IO.userError s!"Different continuation for {label} {mode}"
        count := count + ids.length
        hashes := hashes.push digest
      offset := offset + size trial
    unless offset == serial.length do throw <| IO.userError "Unexpected row count"
    if pack == "unbound" || pack == "qwen4" then
      let dirs := if pack == "unbound" then ["", "recheck/", "final/"] else [""]
      for sub in dirs do
        let timed := (← IO.FS.lines (dir / "timings" / s!"{sub}{pack}.txt")).map
          (fun s => (s.splitOn " ").getLast!)
        unless hashes == timed do throw <| IO.userError s!"{pack} timing hash mismatch"
    for ctrl in controls do
      let ref ← getIds index s!"{pack}/{ctrl}.decode"
      offset := 0
      for trial in trials, i in [:trials.length] do
        let n := size trial
        let a := (ref.drop offset).take n
        let b := (serial.drop offset).take n
        let k := (a.zip b).findIdx fun (x,y) => x != y
        let observed ← modes.mapM fun mode => getIds runs s!"{pack} {trial} {mode}"
        let width := if ink then 200058 else 248320
        certifyGeneration s!"{pack} {ctrl} {trial}" a b observed width modes.length n k
        let diff := if k == n then "—" else s!"{a[k]!} / {b[k]!}"
        if k < n then
          evidence := evidence.push s!"{pack}/{ctrl}-{i}-{k}.first\t{width}\t{a[k]!}\t{b[k]!}"
        let ["", p, c, label, common, first, hits, same, ""] :=
            (table[row]!.splitOn "|").map String.trim
          | throw <| IO.userError "Malformed continuation report"
        let [num, den] := same.splitOn "/" | throw <| IO.userError "Malformed score count"
        let some identical := num.toNat? | throw <| IO.userError "Invalid score count"
        -- The full replay checks these bytes. The portable evidence contains
        -- all winners and only the first divergent pair of score rows.
        unless den == toString n && identical ≤ Trace.matchCount a b do
          throw <| IO.userError "Impossible score count"
        unless p == pack && c == ctrl && trial == label && common == s!"{k}/{n}" &&
               diff == first && hits == s!"{Trace.matchCount a b}/{n}" do
          throw <| IO.userError s!"Wrong continuation result for {pack} {ctrl} {trial}"
        row := row + 1
        offset := offset + n
  unless (← IO.FS.lines (dir / "continuation-first.tsv")) == evidence && count == 8966 do
    throw <| IO.userError "Wrong continuation first differences or count"
  IO.println s!"Verified {count} Qwen4 and Inkling IDs, MTP hashes and {row} first-difference comparisons"

def main (args : List String) : IO Unit := do
  let [path] := args | throw <| IO.userError "Expected a report directory"
  comparisons path
  comparisons path true
  revisionReport path
  generation path
  continuations path
