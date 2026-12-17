import Timing

-- Input rates are decimal tenths of a token per second. Keep them in
-- tenths throughout. No binary float or printed ratio enters the check.
def decimal (s : String) (places : Nat) : IO Nat := do
  let [a, b] := s.splitOn "." | throw <| IO.userError s!"Expected a rate in {s}"
  let some whole := a.toNat? | throw <| IO.userError s
  let some frac := b.toNat? | throw <| IO.userError s
  unless b.length == places do throw <| IO.userError s!"Unexpected precision {s}"
  return 10^places*whole + frac

def tenths (s : String) := decimal s 1

def fields (s : String) := (s.splitOn " ").filter (!·.isEmpty)

-- A two-sided bound. To get an upper bound, run the same comparison with
-- the baseline and candidate reversed and use the reciprocal inequality.
def checkRates (label : String) (old new : List Nat) (lo hi : Nat) : IO Unit := do
  Timing.aggregate label old new lo 1000
  Timing.aggregate (label ++ " inverse") new old 1000 hi
  IO.println s!"{label} aggregate throughput ratio strictly between {lo}/1000 and {hi}/1000"

-- Enumerate (verification count, IDs emitted by verification) for the
-- two-proposal schedule. The 191 transitions include any serial pauses.
-- A state stores remaining transitions, current credit and verified IDs.
-- DraftSchedule(2) starts each request at one credit and caps it at four.
def swiftTotals : Std.HashSet (Nat × Nat) := Id.run do
  let mut states : Std.HashSet (Nat × Int × Nat) := {(191, 1, 0)}
  let mut done : Std.HashSet (Nat × Nat) := {}
  for steps in [1:192] do
    if states.isEmpty then break
    let mut next : Std.HashSet (Nat × Int × Nat) := {}
    for (remaining, credit, emitted) in states do
      for n in [1:4] do
        let balance := min 4 (credit + Int.ofNat n - 2)
        let pause := balance ≤ -2
        let left := remaining - n - (if pause then 24 else 0)
        if left < 3 then
          done := done.insert (steps, emitted+n)
        else
          next := next.insert (left, if pause then 0 else balance, emitted+n)
    states := next
  return done

def feasible (steps hundredths : Nat) : Bool :=
  (List.range 192).any fun n =>
    swiftTotals.contains (steps, n) &&
    2*hundredths*steps ≤ 200*n + steps && 200*n ≤ 2*hundredths*steps + steps

def swift (file : System.FilePath) (repeatRun := false) : IO Unit := do
  let lines ← IO.FS.lines file
  unless lines.size == 24 do throw <| IO.userError "Incomplete Swift capture"
  let names := #["chat","code","math","pt","json","count"]
  for mode in ["greedy","sampled"] do
    let mut target := []
    let mut suffix := []
    let mut draft := []
    let mut verifies := 0
    for i in [:names.size] do
      let j := (if mode == "greedy" then 0 else 6) + i
      let [p, m, "suffix", "EXACT", x, "tok/s", count, "verifies"] := fields lines[j]!
        | throw <| IO.userError "Bad suffix capture"
      let [q, n, "192", "IDs", "+", "RNG", "EXACT", "target", a, "DFlash", b, "tok/s",
          steps, "steps", amount, "tok/verify"] := fields lines[j+12]!
        | throw <| IO.userError "Bad DFlash capture"
      unless p == names[i]! && p == q && m == mode && n == mode do
        throw <| IO.userError "Different Swift workloads"
      let some v := count.toNat? | throw <| IO.userError "Bad suffix count"
      let some k := steps.toNat? | throw <| IO.userError "Bad DFlash count"
      unless v ≤ 1 + (191 - 5) / 3 && feasible k (← decimal amount 2) do
        throw <| IO.userError s!"Infeasible verification counts on {p} {m}"
      verifies := verifies + v
      target := (← tenths a) :: target
      draft := (← tenths b) :: draft
      suffix := (← tenths x) :: suffix
    unless verifies > 0 do throw <| IO.userError s!"No suffix verification on {mode}"
    if repeatRun then
      if mode == "greedy" then checkRates "Swift greedy DFlash recheck" target draft 1197 1200
      else checkRates "Swift sampled DFlash recheck" target draft 1133 1136
      checkRates s!"Swift {mode} suffix recheck" target suffix 965 970
    else
      if mode == "greedy" then checkRates "Swift greedy DFlash" target draft 1204 1207
      else checkRates "Swift sampled DFlash" target draft 1134 1137
      checkRates s!"Swift {mode} suffix" target suffix 968 972

def mtp (file : System.FilePath) (label : String)
    (limits : List (Nat × Nat)) : IO (Array String) := do
  let lines ← IO.FS.lines file
  unless lines.size == 15 && limits.length == 4 do throw <| IO.userError "Incomplete MTP capture"
  let prompts := #["chat","code","math"]
  let mut trials := #[]
  let mut hashes := #[]
  for depth in [:5] do
    let mut rates := []
    for i in [:prompts.size] do
      let [ "MTP", p, d, ":", "128", "tok", "in", _, "(", r, "tok/s,", _, "tok/step)",
          "parity=EXACT", hash ] := fields lines[i*5+depth]!
        | throw <| IO.userError "Bad MTP capture"
      unless p == prompts[i]! && d == s!"depth={depth}" && hash.startsWith "hash=" &&
          hash.length == 21 && (fields lines[i*5]!).getLast? == some hash do
        throw <| IO.userError "Different MTP workloads or token hashes"
      rates := (← tenths r) :: rates
      if depth == 0 then hashes := hashes.push hash
    trials := trials.push rates
  for (lo, hi) in limits, i in [1:5] do
    checkRates s!"{label} MTP{i}" trials[0]! trials[i]! lo hi
  return hashes

def main (args : List String) : IO Unit := do
  let [path] := args | throw <| IO.userError "Expected a measurements directory"
  let dir : System.FilePath := path
  swift (dir / "swift.txt")
  swift (dir / "recheck" / "swift.txt") true
  let hashes ← mtp (dir / "unbound.txt") "Unbound old draft"
    [(933,936), (870,873), (744,747), (666,669)]
  let repeatHashes ← mtp (dir / "recheck" / "unbound.txt") "Unbound old draft repeat"
    [(932,935), (870,873), (743,746), (666,669)]
  let current ← mtp (dir / "final" / "unbound.txt") "Unbound"
    [(908,911), (784,787), (655,658), (546,549)]
  unless hashes == repeatHashes && hashes == current do
    throw <| IO.userError "Unbound output hashes changed between runs"
  let _ ← mtp (dir / "qwen4.txt") "Qwen4 base"
    [(915,918), (735,738), (591,594), (484,487)]
