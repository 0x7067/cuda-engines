import Timing
import Generation

/-!
Read both orders of each matched-build experiment. These use independent
processes on the same physical card. The two columns in a process are
generation policies. Compare like with like across builds, including
non-wins, and keep every timed pass and emitted ID in the certificate.
-/
namespace Speedups

structure Pass where
  ns : Nat
  ids : List Nat
  deriving Inhabited

abbrev Runs := Array (List Pass)

def digits (s : String) : IO Nat := do
  let some n := s.toNat? | throw <| IO.userError s!"Expected digits in {s}"
  return n

def time (label s : String) : IO Nat := do
  let [whole, frac] := (s.drop label.length).splitOn "."
    | throw <| IO.userError "Malformed milliseconds"
  unless s.startsWith label && frac.length == 6 do throw <| IO.userError "Wrong duration precision"
  let ns := (← digits whole) * 1000000 + (← digits frac)
  unless ns > 1 do throw <| IO.userError "Invalid elapsed time"
  return ns

def reference (rows : Array String) (name : String) (vocab : Nat) : IO (List Nat) := do
  let #[row] := rows.filter (·.startsWith s!"{name}\t{vocab}\t")
    | throw <| IO.userError s!"Expected one reference for {name}"
  ((row.splitOn "\t").drop 2).mapM digits

def inklingTimes (row name : String) (len : Nat) (accepted reason : String) (pair : Nat) :
    IO (Array Nat) := do
  let header := s!"{name} EXACT greedy={len} DSpark={len} accepted={accepted} finish={reason}/{reason} pair={pair} "
  unless row.startsWith header do throw <| IO.userError s!"Changed Inkling {name} pair {pair}"
  let [plain, spec] := (row.drop header.length).splitOn " "
    | throw <| IO.userError "Expected two Inkling durations"
  return #[← time "plain_ms=" plain, ← time "spec_ms=" spec]

def inkling (rows recorded : Array String) : IO Runs := do
  -- cat test_greedy.stdout runs.txt. Five cold or stop controls precede
  -- the fifteen timed prompts. The recorded IDs include prefill choices.
  unless rows.size == 53 && rows.extract 20 53 == recorded do
    throw <| IO.userError "Inkling prompt or generation mismatch"
  for (name, len, accepted, reason) in
      [("python",64,"41/154","length"), ("portuguese",49,"31/119","length"),
       ("arithmetic",24,"17/42","length"), ("short budget",6,"3/14","length"),
       ("stop in block",5,"3/7","stop")], i in [:5] do
    discard <| inklingTimes rows[i]! name len accepted reason 0
  let mut data : Runs := #[[], []]
  for p in [:5] do
    let mut total := #[0, 0]
    let mut ids : Array (List Nat) := #[[], []]
    for name in #["python", "portuguese", "arithmetic"], i in [:3] do
      let len := if i == 2 then 39 else 64
      let reason := if i == 2 then "stop" else "length"
      let accepted := #["41/154", "37/182", "29/70"][i]!
      let times ← inklingTimes rows[5+3*p+i]! name len accepted reason (p+1)
      for mode in [:2] do
        let key := if mode == 0 then "serial" else "dspark"
        let #[row] := recorded.filter (·.startsWith s!"{name} {key}{p+1} ")
          | throw <| IO.userError "Missing Inkling prediction"
        let tokens ← ((row.splitOn " ").drop 2).mapM digits
        unless tokens.length == len do throw <| IO.userError "Unexpected Inkling length"
        total := total.modify mode (· + times[mode]!)
        ids := ids.modify mode (· ++ tokens)
    for mode in [:2] do
      data := data.modify mode (⟨total[mode]!, ids[mode]!⟩ :: ·)
  return data

-- The driver computes its summary before rounding each duration to ns.
-- A doubled median can therefore differ by one. Allow half a printed
-- unit for the summary itself, without using it for any speedup claim.
private def compatible (value low high d : Nat) : Bool :=
  value > 0 && d > 1 && (2*value-1)*(d-1) ≤ 2*high && 2*low ≤ (2*value+1)*(d+1)

private def summary (a b plain mtp ratio : Nat) : Bool :=
  let work := 200 * 252 * 10^9
  compatible plain work work a && compatible mtp work work b &&
    compatible ratio (1000*(a-1)) (1000*(a+1)) b

example : summary 10000000000 5000000000 5040 10080 2000 = true := by decide
example : summary 10000000000 5000000000 5041 10080 2000 = false := by decide
example : summary 10000000000 5000000000 5040 10080 2001 = false := by decide

private def decimal (s : String) (places : Nat) : IO Nat := do
  let [whole, frac] := s.splitOn "." | throw <| IO.userError "Missing Qwen decimal"
  unless frac.length == places do throw <| IO.userError "Wrong Qwen summary precision"
  return (← digits whole) * 10^places + (← digits frac)

def qwen (pack : String) (rows : Array String) : IO Runs := do
  let accepted := if pack == "pi" then "795/1920" else "875/1620"
  let audit := "Verifier widths 2..8, keep 1..8, two continuation rows EXACT cases=56 rows=364 vocab=248320"
  unless rows.size == 53 && rows[0]! == audit &&
      rows[51]! == s!"Qwen greedy EXACT, 4 prompts x 5 pairs, 252 decode tokens per run, MTP accepted {accepted}" do
    throw <| IO.userError "Missing Qwen audit"
  let mut data : Runs := #[[], []]
  for i in [:10] do
    let p := i/2+1
    let mode := (p+i%2)%2
    let mut ids := []
    for j in [:4] do
      let tokens := rows[1+5*i+j]!.splitOn " "
      unless tokens.length == 69 && tokens.take 5 ==
          ["generated",toString p,toString (i%2),toString (mode*4),toString j] do
        throw <| IO.userError "Qwen generation order or shape mismatch"
      ids := ids ++ (← (tokens.drop 5).mapM digits)
    let fields := rows[5+5*i]!.splitOn " "
    unless fields.length == 7 && fields.take 5 ==
        ["Qwen",s!"pair={p}",s!"order={i%2}",s!"mtp={mode*4}","tokens=252"] &&
        fields.getLast? == some "EXACT" do throw <| IO.userError "Wrong Qwen trial"
    let ns ← time "ms=" fields[5]!
    data := data.modify mode (⟨ns, ids⟩ :: ·)
  let ["median", "tokens/s", "plain", plain, "MTP4", mtp, "ratio", ratio] :=
      rows[52]!.splitOn " " | throw <| IO.userError "Missing Qwen summary"
  let med := fun i : Nat => Timing.twiceMedian (data[i]!.map (·.ns))
  unless summary (med 0) (med 1) (← decimal plain 2) (← decimal mtp 2) (← decimal ratio 3) do
    throw <| IO.userError "Qwen summary disagrees with paired durations"
  return data

-- The DFlash-only process from bench_draft runs both suffix policies.
-- The archived 70-line control is independently verified by DraftTrials.
-- Match its DFlash half, including warmups and the top-k=1 control.
def draft (rows recorded : Array String) (reverse : Bool) : IO Runs := do
  unless rows.size == 35 && recorded.size == 70 do
    throw <| IO.userError "Incomplete DFlash process"
  let offset := if reverse then 0 else 35
  let mut data : Runs := #[[], []]
  for i in [:7] do
    let mut ids := []
    for j in [:4] do
      let k := 5*i+j
      unless rows[k]! == recorded[offset+k]! do throw <| IO.userError "Changed DFlash IDs"
      ids := ids ++ (← ((rows[k]!.splitOn " ").drop 2).mapM digits)
    let r := rows[5*i+4]!.splitOn " "
    let ref := recorded[offset+5*i+4]!.splitOn " "
    unless r.length == 11 && r.take 6 == ref.take 6 && r.drop 7 == ref.drop 7 && r[3]! == "1" do
      throw <| IO.userError "Changed DFlash policy, order or acceptance"
    let ns ← digits r[6]!
    unless ns > 2 do throw <| IO.userError "Invalid DFlash duration"
    if 2 ≤ i && i < 6 then
      data := data.modify (← digits r[4]!) (⟨ns, ids⟩ :: ·)
  return data

def unbound (label : String) (rows recorded : Array String) : IO Runs := do
  -- CheckSuffix checks the reference schedule and the three seeded runs.
  -- Match every field except elapsed time, including events and final RNG.
  unless rows.size == 49 && rows[48]! == "suffix_parity EXACT" && recorded.size == 49 do
    throw <| IO.userError "Missing Unbound trial"
  let mut data : Runs := #[[], []]
  let mut samples := #[]
  for i in [:16] do
    let mut total := 0
    let mut ids := []
    for j in [:3] do
      let k := 3*i+j
      let r := rows[k]!.splitOn " "
      let ref := recorded[k]!.splitOn " "
      unless r.length >= 136 && r.take 5 == ref.take 5 && r.drop 6 == ref.drop 6 do
        throw <| IO.userError "Unbound decisions, events or RNG changed"
      let ns ← digits r[5]!
      unless ns > 1 do throw <| IO.userError "Invalid Unbound timing"
      total := total + ns
      let choices ← (r.drop (r.length-128)).mapM digits
      if i == 14 then
        samples := samples.push (choices, ← digits r[6]!)
      if i == 15 then
        let (xs, rng) := samples[j]!
        let prompt := #["chat", "code", "math"][j]!
        Generation.recordSeeded s!"Unbound v1.4 suffix {label} {prompt}" xs choices rng (← digits r[6]!) 128
      ids := ids ++ choices
    if 2 ≤ i && i < 14 then
      data := data.modify ((i/2+i%2)%2) (⟨total, ids⟩ :: ·)
  return data

-- Outward rounding to thousandths. addends counts the half-nanosecond
-- uncertainties in one observation. Three truncated ns readings cost six.
def compare (label : String) (old new : List Pass) (count addends vocab width : Nat)
    (ref source : List Nat) (minimum : Option (Nat × Nat)) : IO Unit := do
  let a := old.map (·.ns)
  let b := new.map (·.ns)
  if a.take (count/2) == a.drop (count/2) || b.take (count/2) == b.drop (count/2) then
    throw <| IO.userError "Duplicate timing vector across build orders"
  let (lo, hi) ← Timing.extrema a b addends
  Timing.compare label a b lo 1000 count addends
    ⟨ref, old.map (·.ids), new.map (·.ids), vocab, width, 1⟩ (some source)
  Timing.bound (label ++ " inverse") b a 1000 hi count addends
  let work := width - if width == 256 then 4 else 3
  for (name, x, y) in [("forward", a.take (count/2), b.take (count/2)),
                        ("reverse", a.drop (count/2), b.drop (count/2)), ("pooled", a, b)] do
    Timing.medians s!"{label} {name} median" x y work
  IO.println s!"{label} all {count*count} ratios in ({lo}/1000, {hi}/1000), checkpoint {Trace.matchCount ref source}/{width}"
  if let some (num, den) := minimum then
    Timing.bound (label ++ " requested threshold") a b num den count addends
    IO.println s!"All {count*count} {label} ratios exceed {num}/{den}"

def experiments := ["inkling", "unbound", "pi-gdn", "pi", "terminal", "pi-draft", "terminal-draft"]

def check (dir root : System.FilePath) (experiment : String)
    (gate : Option (String × Nat × Nat) := none) : IO Unit := do
  unless experiments.contains experiment do throw <| IO.userError "Unknown experiment"
  let isDraft := experiment.endsWith "-draft"
  let pack := (experiment.splitOn "-").head!
  let isQwen := pack == "pi" || pack == "terminal"
  let isInk := pack == "inkling"
  let vocab := if isInk then 200058 else 248320
  let width := if isInk then 167 else if isQwen then 256 else 384
  let count := if isDraft then 4 else if isQwen || isInk then 10 else 12
  let addends := if isDraft then 4 else if isInk then 3 else if isQwen then 1 else 6
  let index ← IO.FS.lines (dir / (if isQwen then "greedy.tsv" else "continuations.tsv"))
  let ext := if isQwen then "greedy" else "decode"
  let ref ← reference index s!"{pack}/serial.{ext}" vocab
  let cpu := if isInk then "source" else "bf16"
  let source ← reference index s!"{pack}/{cpu}.{ext}" vocab
  let mut results : Array Runs := #[]
  let mut archive := #[]
  if isInk then
    let all ← IO.FS.lines (dir / "continuations.tokens")
    archive := (all.filter (·.startsWith "inkling ")).map (·.drop 8)
  else if !isQwen then
    archive ← IO.FS.lines (dir / "unbound-suffix.txt")
  for order in ["forward","reverse"] do
    if isDraft then
      archive ← IO.FS.lines (dir / "draft" / s!"{pack}-{order}.txt")
    for side in ["before","after"] do
      let rows ← IO.FS.lines (root / s!"{order}-{side}.txt")
      let data ← if isDraft then draft rows archive (order == "reverse")
                 else if isInk then inkling rows archive else if isQwen then qwen pack rows
                 else unbound s!"{order} {side}" rows archive
      results := results.push data
  let policies := if isDraft then #["dflash", "dflash-suffix"]
                  else #["serial", if isInk then "dspark" else if isQwen then "mtp4" else "suffix"]
  if let some (policy, num, den) := gate then
    unless policies.contains policy && num ≥ den && den > 0 do
      throw <| IO.userError s!"Expected a policy in {policies} and a threshold of at least one"
  for policy in policies, i in [:2] do
    let old := results[0]![i]! ++ results[2]![i]!
    let new := results[1]![i]! ++ results[3]![i]!
    let minimum := gate.bind fun (p, n, d) => if p == policy then some (n,d) else none
    compare s!"{experiment} {policy} both orders{Timing.sourceNote pack}" old new
      count addends vocab width ref source minimum

-- Samples are on a forced greedy history. The separate binary replay
-- checks that these literal IDs and RNG states occur in both traces.
def boundary (dir : System.FilePath) : IO Unit := do
  let lines ← IO.FS.lines (dir / "speedups" / "boundary.tsv")
  unless lines.size == 10 do throw <| IO.userError "Expected ten sparse controls"
  for pack in ["unbound", "dense8"] do
    for mode in ["k8v5", "bf16", "int8", "wht4", "k8v4"] do
      let #[row] := lines.filter (·.startsWith s!"{pack}\t{mode}\t")
        | throw <| IO.userError "Missing or duplicate sparse control"
      let [_, _, left, a, right, b] := row.splitOn "\t"
        | throw <| IO.userError "Malformed sparse control"
      let xs ← (left.splitOn ",").mapM digits
      let ys ← (right.splitOn ",").mapM digits
      Generation.recordSeeded s!"Sparse boundary {pack} {mode}" xs ys (← digits a) (← digits b) 11
  IO.println "Verified 10 sparse controls, 110 sampled decisions and final RNG states"

end Speedups

def main (args : List String) : IO Unit := do
  if let [dir] := args then
    Speedups.boundary dir
    for name in Speedups.experiments do
      Speedups.check dir (System.FilePath.mk dir / "speedups" / name) name
    return
  let [dir, root, experiment, policy, num, den] := args
    | throw <| IO.userError "Expected baseline directory and optionally a pair, experiment, policy and threshold"
  Speedups.check dir root experiment (some (policy, ← Speedups.digits num, ← Speedups.digits den))
