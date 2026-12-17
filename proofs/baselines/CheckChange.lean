import Timing
import Lean.Data.Json

-- Read the driver's text observations directly. Full-logit comparisons
-- and the link from the timed IDs to the stored bytes are separate checks.
def trial (lines : Array String) (mode stage : String) : IO (String × List Nat) := do
  let start := if mode == "bf16" then 0 else 7
  unless lines.size == 14 do throw <| IO.userError "Incomplete run"
  unless lines[start+6]! == s!"{mode} 127 + 128 full vocabulary logit rows" do
    throw <| IO.userError "Missing full-logit capture"
  let ids := lines[start]!
  let fields := ids.splitOn " "
  unless fields.length == 131 && fields.take 2 == [mode,"decode_ids"] &&
         fields[129]? == some "prefill_id" do throw <| IO.userError "Missing predictions"
  for field in (fields.drop 2).take 127 ++ fields.drop 130 do
    let some token := field.toNat? | throw <| IO.userError "Malformed prediction"
    unless token < 248320 do throw <| IO.userError "Prediction out of range"
  let mut times := []
  for j in [1:6] do
    let [m, "repeat", index, "prefill_ns", pp, "decode_ns", td, "EXACT"] :=
      lines[start+j]!.splitOn " " | throw <| IO.userError "Malformed run or parity failure"
    unless mode == m && index == toString j do throw <| IO.userError "Wrong mode or run"
    let some p := pp.toNat? | throw <| IO.userError "Bad prefill duration"
    let some d := td.toNat? | throw <| IO.userError "Bad decode duration"
    unless 0 < p && 0 < d do throw <| IO.userError "Zero duration"
    times := (if stage == "prefill" then p else d) :: times
  return (ids, times)

-- Validate both endpoints independently. Each endpoint must be the
-- tightest strict bound at the reported precision of a thousandth.
def interval (label : String) (old new : List Nat) (lo hi addends : Nat)
    (count := 5) (outputs : Option Timing.Outputs := none) (source : Option (List Nat) := none) : IO Unit := do
  match outputs with
  | none => Timing.bound label old new lo 1000 count addends
  | some ids => Timing.compare label old new lo 1000 count addends ids source
  Timing.bound (label ++ " inverse") new old 1000 hi count addends
  if Work.timingCheck old new (lo+1) 1000 count addends ||
     Work.timingCheck new old 1000 (hi-1) count addends then
    throw <| IO.userError s!"Loose duration bound for {label}"

def series (dir : System.FilePath) (name : String) (count : Nat) : IO (Array String) := do
  let mut names := #[]
  for line in ← IO.FS.lines (dir / "revisions.list") do
    let [engine, commit] := line.splitOn " " | throw <| IO.userError "Bad revision list"
    if engine == name then
      unless commit.length == 40 && !names.contains (commit.take 7) do
        throw <| IO.userError "Bad or duplicate revision"
      names := names.push (commit.take 7)
  unless names.size == count do throw <| IO.userError "Incomplete revision list"
  return names

def history (dir : System.FilePath) : IO Unit := do
  let names ← series dir "qwen4" 26
  let data ← IO.FS.lines (dir / "revisions.txt")
  let bounds ← IO.FS.lines (dir / "revisions.bounds")
  unless data.size == names.size * 15 && bounds.size == names.size * 4 do
    throw <| IO.userError "Incomplete history"
  for i in [:names.size] do
    unless data[15*i]! == "revision " ++ names[i]! do
      throw <| IO.userError "Wrong revision"
  let mut k := 0
  -- All adjacent revisions and one cumulative comparison.
  for i in [:names.size] do
    let left := if i+1 < names.size then i else 0
    let right := min (i+1) (names.size-1)
    let baseline := data.extract (15*left+1) (15*(left+1))
    let candidate := data.extract (15*right+1) (15*(right+1))
    for mode in ["bf16", "wht4"] do
      for stage in ["prefill", "decode"] do
        let (p, old) ← trial baseline mode stage
        let (q, new) ← trial candidate mode stage
        let [a, b, m, s, low, high, parity] := bounds[k]!.splitOn " "
          | throw <| IO.userError "Malformed bounds"
        let some lo := low.toNat? | throw <| IO.userError "Invalid lower bound"
        let some hi := high.toNat? | throw <| IO.userError "Invalid upper bound"
        unless a == names[left]! && b == names[right]! && m == mode && s == stage &&
               parity == (if p == q then "same" else "different") do
          throw <| IO.userError s!"Wrong records or parity for {a} to {b}, {m} {s}"
        interval s!"Qwen4 {a} to {b} {m} {s} IDs {parity}" old new lo hi 1
        k := k+1
  IO.println s!"Checked {k} Qwen4 intervals, 25 pairs each, plus timed predictions"

structure Panel where
  prompts : List Nat
  steps : List Nat
  prefill : List Nat
  decode : List Nat
  stable : Nat
  deriving Inhabited

def Panel.times (p : Panel) (stage : String) : List Nat :=
  if stage == "prefill" then p.prefill else p.decode

def panelIds (width : Nat) (xs : List String) : IO (List Nat) := do
  unless xs.length == 132 do throw <| IO.userError "Invalid prediction count"
  xs.mapM fun x => do
    let some token := x.toNat? | throw <| IO.userError "Invalid panel ID"
    unless token < width do throw <| IO.userError "Invalid vocabulary"
    return token

def parsePanel (lines : Array String) (engine mode : String) (archive := false) : IO Panel := do
  let width := if engine == "qwen" then 248320 else 200058
  let expected := if engine == "qwen" then "144" else "64"
  unless lines.size == 7 do
    throw <| IO.userError "Missing panel"
  let "panel" :: m :: pp :: "128" :: ids := lines[0]!.splitOn " "
    | throw <| IO.userError "Missing panel predictions"
  unless mode == m && pp == expected && ids.length == 132 do
    throw <| IO.userError "Wrong panel mode or length"
  let warmup ← panelIds width ids
  let changed := fun (fields : List String) => do
    let "CHANGED" :: more := fields | throw <| IO.userError "Missing change record"
    let actual ← panelIds width more
    unless archive && actual != warmup do
      throw <| IO.userError "Unstable panel or spurious change record"
    return actual
  let "captured" :: "128" :: "rows" :: size :: tail := lines[6]!.splitOn " "
    | throw <| IO.userError "Missing capture"
  unless size == toString width do throw <| IO.userError "Wrong vocabulary"
  let captured ← if tail.isEmpty then pure warmup else changed tail
  let mut stable := if captured == warmup then 1 else 0
  let mut prompts := []
  let mut steps := []
  for token in captured, i in [:captured.length] do
    if i % 33 == 0 then prompts := token :: prompts
    else steps := token :: steps
  let mut prefill := []
  let mut decode := []
  for i in [1:6] do
    let "repeat" :: index :: "prefill_ns" :: a :: "decode_ns" :: b :: suffix := lines[i]!.splitOn " "
      | throw <| IO.userError "Panel parity or measurement error"
    let run ← if suffix == ["EXACT"] then pure warmup else changed suffix
    if run == captured then stable := stable+1
    let some x := a.toNat? | throw <| IO.userError "Invalid time"
    let some y := b.toNat? | throw <| IO.userError "Invalid time"
    unless index == toString i && x > 2 && y > 2 do throw <| IO.userError "Invalid repeat"
    prefill := x :: prefill
    decode := y :: decode
  return ⟨prompts.reverse, steps.reverse, prefill, decode, stable⟩

def matchesCount (a b : List Nat) : Nat :=
  ((a.zip b).filter fun (x, y) => x == y).length

def panels (dir : System.FilePath) : IO Unit := do
  let data ← IO.FS.lines (dir / "panels.txt")
  let bounds ← IO.FS.lines (dir / "panels.bounds")
  let table := (← IO.FS.lines (dir / "PANEL-HISTORY.md")).filter fun s =>
    (s.startsWith "| qwen |" || s.startsWith "| inkling |") && !s.contains '→'
  let winners ← IO.FS.lines (dir / "panels.tsv")
  let repaired ← IO.FS.lines (dir / "isolated.txt")
  unless data.size == 33 * 8 && bounds.size == 37 * 2 && winners.size == 37 &&
      table.size == 33 && repaired.size == 4 * 8 do
    throw <| IO.userError "Incomplete panels"
  let mut finalQwen : Option (String × Panel) := none
  let mut j := 0
  let mut k := 0
  for (engine, count) in [("qwen", 16), ("inkling", 17)] do
    let names ← series dir engine count
    let mut samples : Array Panel := #[]
    for name in names, i in [:count] do
      unless data[j]! == s!"revision {engine} {name}" do throw <| IO.userError "Wrong panel revision"
      let mode := if engine == "qwen" then "bf16" else if i < 11 then "fp8" else "wht4-swa-bf16"
      let obs ← parsePanel (data.extract (j+1) (j+8)) engine mode true
      unless table[j/8]!.startsWith s!"| {engine} | `{name}` | {mode} | {obs.stable}/6 | " do
        throw <| IO.userError s!"Wrong repeat count at {name}"
      let width := if engine == "qwen" then "248320" else "200058"
      unless winners[j/8]!.splitOn "\t" ==
             (s!"{engine}/{name}.panel" :: width :: obs.steps.map toString) do
        throw <| IO.userError s!"Wrong replay IDs for {name}"
      samples := samples.push obs
      j := j+8
    if engine == "qwen" then finalQwen := some (names.back!, samples.back!)
    for i in [:count] do
      let left := if i+1 < count then i else 0
      let right := min (i+1) (count-1)
      let old := samples[left]!
      let new := samples[right]!
      for stage in ["prefill", "decode"] do
        let [e, a, b, s, low, high, p, d] := bounds[k]!.splitOn " "
          | throw <| IO.userError "Malformed panel interval"
        let some lo := low.toNat? | throw <| IO.userError "Invalid lower bound"
        let some hi := high.toNat? | throw <| IO.userError "Invalid upper bound"
        unless (e, a, b, s) == (engine, names[left]!, names[right]!, stage) &&
               p.toNat? == some (matchesCount old.prompts new.prompts) &&
               d.toNat? == some (matchesCount old.steps new.steps) do
          throw <| IO.userError s!"Wrong panel bounds or parity from {a} to {b}"
        interval s!"{e} {a} to {b} {s}" (old.times stage) (new.times stage) lo hi 4
        k := k+1
  let some final := finalQwen | throw <| IO.userError "No final Qwen"
  let mut controls := #[]
  for name in ← series dir "qwen" 16, i in [:4] do
    let tag := name ++ "-fixed"
    let obs ← parsePanel (repaired.extract (8*i+1) (8*i+8)) "qwen" "bf16"
    unless repaired[8*i]! == s!"revision qwen {tag}" && obs.stable == 6 &&
            winners[33+i]!.splitOn "\t" ==
            (s!"qwen/{tag}.panel" :: "248320" :: obs.steps.map toString) do
      throw <| IO.userError s!"Isolated reduction changed on replay for {name}"
    controls := controls.push (tag, obs)
  controls := controls.push final
  for i in [:4] do
    let (oldTag, old) := controls[if i == 3 then 0 else i]!
    let (newTag, new) := controls[i+1]!
    for stage in ["prefill", "decode"] do
      let ["qwen", a, b, s, low, high, p, d] := bounds[k]!.splitOn " "
        | throw <| IO.userError "Malformed control interval"
      let some lo := low.toNat? | throw <| IO.userError "Invalid lower bound"
      let some hi := high.toNat? | throw <| IO.userError "Invalid upper bound"
      unless (a, b, s) == (oldTag, newTag, stage) &&
             p.toNat? == some (matchesCount old.prompts new.prompts) &&
             d.toNat? == some (matchesCount old.steps new.steps) do
        throw <| IO.userError s!"Wrong control bounds or parity from {a} to {b}"
      interval s!"Qwen {a} to {b} {s}" (old.times stage) (new.times stage) lo hi 4
      k := k+1
  IO.println s!"Checked {k} Qwen3.8 and Inkling intervals, 25 pairs each, plus timed predictions"

def paired (dir : System.FilePath) : IO Unit := do
  let data ← IO.FS.lines (dir / "paired.txt")
  let ids ← IO.FS.lines (dir / "paired.tsv")
  let bounds ← IO.FS.lines (dir / "paired.bounds")
  unless data.size == 64 && ids.size == 16 && bounds.size == 8 do
    throw <| IO.userError "Incomplete paired reduction controls"
  let mut offset := 0
  for (engine, mode, width) in [("qwen", "bf16", "248320"), ("inkling", "wht4-swa-bf16", "200058")] do
    let mut reference : Option Panel := none
    for order in ["paired", "paired-reverse"] do
      let mut observations := #[]
      for side in ["before", "after"], i in [:2] do
        let pos := 8 * (offset + i)
        unless data[pos]! == s!"run {engine} {order} {side}" do
          throw <| IO.userError "Wrong experimental group"
        let obs ← parsePanel (data.extract (pos+1) (pos+8)) engine mode
        let name := s!"{order}/{engine}/{side}"
        unless obs.stable == 6 && ids[2*offset+i]!.splitOn "\t" ==
            ((name ++ ".panel") :: width :: obs.steps.map toString) &&
            ids[2*offset+2+i]!.splitOn "\t" ==
            ((name ++ ".prefix") :: width :: obs.prompts.map toString) do
          throw <| IO.userError s!"Wrong winners for {name}"
        if let some r := reference then
          unless r.steps == obs.steps && r.prompts == obs.prompts do
            throw <| IO.userError "Different predictions on paired-sum builds"
        reference := some obs
        observations := observations.push obs
      for stage in ["prefill","decode"], i in [:2] do
        let [group, e, "before", "after", s, low, high, "4", "128"] :=
          bounds[offset+i]!.splitOn " " | throw <| IO.userError "Invalid paired interval"
        let some lo := low.toNat? | throw <| IO.userError "Bad low bound"
        let some hi := high.toNat? | throw <| IO.userError "Bad high bound"
        unless (group, e, s) == (order, engine, stage) do throw <| IO.userError "Wrong trial"
        interval s!"{group} {e} {s}" (observations[0]!.times stage) (observations[1]!.times stage) lo hi 4
      offset := offset+2
  IO.println "Verified 8 paired reduction intervals and all 1056 prefill and decode IDs"

-- This check reads the timings from a single executable. The saved
-- end-of-prefix choices are checked against raw data in check-prefill.
def prefill (dir : System.FilePath) : IO Unit := do
  let data ← IO.FS.lines (dir / "prefill.txt")
  let winners ← IO.FS.lines (dir / "prefill.tsv")
  let limits ← IO.FS.lines (dir / "prefill.bounds")
  unless data.size == 320 && winners.size == 40 && limits.size == 30 do
    throw <| IO.userError "Incomplete prefill controls"
  let policies := #["both", "recurrent", "routes", "latest"]
  let mut group := 0
  for mode in ["bf16", "k8v5"] do
    for n in [31, 32, 44, 64, 128] do
      let mut ids := #[]
      let mut samples : Array (List Nat) := #[[], [], [], []]
      for i in [:4] do
        let [path, "248320", choice] := winners[4*group+i]!.splitOn "\t"
          | throw <| IO.userError "Invalid prefill index"
        let some token := choice.toNat? | throw <| IO.userError "Bad prefill choice"
        unless path == s!"{mode}/{policies[i]!}/{n}.prefix" && token < 248320 do
          throw <| IO.userError "Wrong prefill workload"
        ids := ids.push choice
      for run in [:8] do
        for slot in [:4] do
          let [cache, length, r, k, policy, winner, raw, "EXACT"] :=
            data[32*group+4*run+slot]!.splitOn " "
            | throw <| IO.userError "Missing or failed prefill trial"
          let i := (run + (if run < 4 then slot else 3 - slot)) % 4
          let some duration := raw.toNat? | throw <| IO.userError "Invalid time"
          unless (cache, length, r, k) == (mode, toString n, toString run, toString slot) &&
                 (policy, winner) == (policies[i]!, ids[i]!) && 1 < duration do
            throw <| IO.userError "Wrong trial order, time or ID"
          samples := samples.set! i (duration :: samples[i]!)
      for i in [1:4] do
        let [cache, length, tag, low, high] := limits[group*3+i-1]!.splitOn " "
          | throw <| IO.userError "Bad prefill interval"
        let some lo := low.toNat? | throw <| IO.userError "Invalid low bound"
        let some hi := high.toNat? | throw <| IO.userError "Invalid high bound"
        unless (cache, length, tag) == (mode, toString n, policies[i]!) do
          throw <| IO.userError s!"Incorrect prefill interval for {cache}, {tag}, {length}"
        interval s!"Swift prefill {cache} {length} {tag}" samples[0]! samples[i]! lo hi 1 8
      group := group+1
  IO.println "Checked 30 prefill intervals, 64 pairs each, and all 320 timed predictions"

def observations (dir : System.FilePath) (engine mode stage side : String) :
    IO (List Nat × List Nat) := do
  if engine == "qwen4" then
    unless mode == "bf16" || mode == "wht4" do throw <| IO.userError "Invalid Qwen4 mode"
    let lines ← IO.FS.lines (dir / side / "run.txt")
    let lines := if (lines[0]?.getD "").startsWith "Loaded Qwen4 qbin in " then
      lines.extract 1 lines.size else lines
    let (ids, times) ← trial lines mode stage
    return ((ids.splitOn " ").filterMap String.toNat?, times)
  unless (engine == "qwen" && mode == "bf16") ||
         (engine == "inkling" && (mode == "fp8" || mode == "wht4-swa-bf16")) do
    throw <| IO.userError "Invalid panel comparison"
  let p ← parsePanel (← IO.FS.lines (dir / engine / (side ++ ".txt"))) engine mode
  return (p.prompts ++ p.steps, p.times stage)

-- In the reverse order "before" still names the older binary. Require a
-- single ID sequence across both binaries and every available order.
def matchedTimes (roots : List System.FilePath) (engine mode stage : String) :
    IO (List Nat × List Nat × Timing.Outputs) := do
  let mut ref := []
  let mut left := []
  let mut right := []
  let mut old := []
  let mut new := []
  for root in roots do
    let (a, xs) ← observations root engine mode stage "before"
    let (b, ys) ← observations root engine mode stage "after"
    unless a == b && (ref.isEmpty || ref == a) do throw <| IO.userError "Different timed predictions"
    if !old.isEmpty && (xs == old || ys == new) then
      throw <| IO.userError "Repeated five-sample vector across run orders"
    ref := a
    left := a :: left
    right := b :: right
    old := xs ++ old
    new := ys ++ new
  -- Qwen4 prints the 127 timed trace predictions and the prefill winner.
  -- The 128 additional panel scores come from the untimed replay.
  let width := if engine == "qwen4" then 128 else 132
  let vocab := if engine == "inkling" then 200058 else 248320
  return (old, new, ⟨ref, left, right, vocab, width, 5⟩)

-- All denominators come from checked nonzero durations.
def nearestEven (num den : Nat) : Nat :=
  let q := num / den
  let r := 2 * (num % den)
  if r > den || (r == den && q % 2 == 1) then q+1 else q

namespace Source

-- The manifest verifier checks the actual pack, binaries and prompts.
-- A basename supplied by a caller is never enough to choose a checkpoint.
def known : List (String × String × String) := [
  ("qwen", "pi", "llama-serving/qwen-cuda/qwen3.8-pi.qbin"),
  ("qwen", "terminal", "llama-serving/qwen-cuda/terminal-rsi-27b.qbin"),
  ("qwen", "cyber", "llama-serving/qwen-cuda/qwen3.8-27b-cyber.qbin"),
  ("qwen4", "qwen4", "model-cache/qwen4/qwen4-35b-a3b-w4.qbin"),
  ("qwen4", "swift", "model-cache/qwen4/swift-qwen4-35b-a3b-w4-ple-w8.qbin"),
  ("qwen4", "unbound", "model-cache/qwen4/qwen4-35b-a3b-unbound-v1.4-w4-ple-w8.qbin"),
  ("inkling", "inkling", "llama-serving/inkling-cuda/inkling-2-mini-unbound-v3.ibin")]

def packHash (root : System.FilePath) : IO String := do
  let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (root / "capture.json")))
  let inputs ← IO.ofExcept (json.getObjVal? "inputs")
  IO.ofExcept (inputs.getObjValAs? String "pack")

def lookup (engine hash : String) : IO (Option String) := do
  let lines ← IO.FS.lines "baselines/packs.sha256"
  let mut found := none
  for (family, name, file) in known do
    let #[entry] := lines.filter (·.endsWith ("  " ++ file))
      | throw <| IO.userError s!"Missing or duplicate pin for {file}"
    unless entry.length == 66 + file.length do throw <| IO.userError "Malformed pack manifest"
    if entry.take 64 == hash then
      unless family == engine && found.isNone do throw <| IO.userError "Ambiguous or wrong pack"
      found := some name
  return found

def read (rows : Array String) (path : String) (vocab n : Nat) : IO (List Nat) := do
  let #[line] := rows.filter (·.startsWith (path ++ "\t"))
    | throw <| IO.userError s!"Missing or duplicate winners for {path}"
  let _ :: width :: fields := line.splitOn "\t" | throw <| IO.userError "Malformed winner list"
  let some ids := fields.mapM String.toNat? | throw <| IO.userError "Invalid ID"
  unless width == toString vocab && ids.length == n && ids.all (· < vocab) do
    throw <| IO.userError s!"Wrong winner dimensions for {path}"
  return ids

-- The source controls cover forced decode, including the extra Qwen4
-- panel. The one-shot prefill predictions have no corresponding CPU row.
def check (dir forward reverse : System.FilePath) (engine mode stage policy : String)
    (old new : List Nat) (num den : Nat) (timed : Timing.Outputs)
    (history : Option (String × String) := none) : IO (Option String) := do
  unless policy == "report" || policy == "top1" do throw <| IO.userError "Use SOURCE_PARITY=report or top1"
  let sha ← packHash forward
  unless sha == (← packHash reverse) do throw <| IO.userError "Different packs across orders"
  let some pack ← lookup engine sha | do
    if policy == "top1" then throw <| IO.userError "No source checkpoint for this pack"
    IO.println "No pinned checkpoint for this pack. Only same-pack comparisons apply."
    return none
  let q4 := engine == "qwen4"
  let index ← IO.FS.lines "baselines/winners.tsv"
  let vocab := timed.vocab
  let cpu := if engine == "inkling" then "source" else "bf16"
  let trace ← if q4 then read index s!"{pack}/{cpu}.f32" vocab 127 else pure []
  let source := trace ++ (← read index s!"{pack}/{cpu}.panel" vocab 128)
  let mut left := []
  let mut right := []
  -- For the archived comparisons repeats.py checks both recording orders
  -- against each build's historical digest. There is one archived vector
  -- per build. A new pair has two independently replayed vectors per build.
  let (files, before, after) := match history with
    | none => (["forward.tsv", "reverse.tsv"], "before", "after")
    | some (a,b) => ([if q4 then "revisions.tsv" else "panels.tsv"], a, b)
  for file in files do
    let rows ← IO.FS.lines (dir / file)
    for side in [before,after] do
      let name := if q4 then s!"{side}/{mode}" else s!"{engine}/{side}"
      let panel ← read rows (name ++ ".panel") vocab 128
      let xs ← if q4 then read rows (name ++ ".f32") vocab 127 else pure []
      unless (if q4 then xs else panel) ==
          (if q4 then timed.reference.take 127 else timed.reference.drop 4) do
        throw <| IO.userError "Replay and timed decode disagree"
      if side == before then left := (xs ++ panel) :: left else right := (xs ++ panel) :: right
  let ref := left.headD []
  let hits := Trace.matchCount ref source
  let label := s!"{pack} {mode} forced decode vs {cpu}{Timing.sourceNote pack}"
  if history.isNone then
    IO.println s!"{label}: {hits}/{source.length} matches in each build and order (prefill excluded)"
  if policy == "top1" && hits != source.length then
    throw <| IO.userError "The source checkpoint makes different next-token choices"
  Timing.compare s!"{label} {before} to {after} with {stage} times" old new num den 10 (if q4 then 1 else 4)
    ⟨ref, left, right, vocab, source.length, if history.isSome then 10 else 5⟩ (some source)
  return some s!"{hits}/{source.length}"

end Source

-- Describe *all* measured outcomes, including slowdowns. This offline
-- comparison reads archived logs and the independently checked row indices.
-- The candidate gate below still requires a strict speedup in every pair.
def speedups (dir : System.FilePath) : IO Unit := do
  for (pack, engine, mode, pp, td) in
      [("unbound","qwen4","bf16",128,127), ("unbound","qwen4","wht4",128,127),
       ("inkling","inkling","wht4-swa-bf16",64,128), ("pi","qwen","bf16",144,128),
       ("terminal","qwen","bf16",144,128)] do
    let root := dir / "speedups" / "panels" / pack
    let f := root / "forward"
    let r := root / "reverse"
    unless (← Source.lookup engine (← Source.packHash f)) == some pack do
      throw <| IO.userError "Wrong forced-history pack"
    for (stage, work) in [("prefill",pp), ("decode",td)] do
      let (a, b, ids) ← matchedTimes [f,r] engine mode stage
      let addends := if engine == "qwen4" then 1 else 4
      let (lo, hi) ← Timing.extrema a b addends
      let label := s!"{pack} {mode} forced {stage}"
      interval label a b lo hi addends 10 (some ids)
      Timing.medians label a b work
      if stage == "decode" then
        discard <| Source.check root f r engine mode stage "report" a b lo 1000 ids
      IO.println s!"{label} all 100 ratios in ({lo}/1000, {hi}/1000)"

namespace Repeats

def revision (raw : String) : IO String := do
  let name := (raw.drop 1).take 7
  unless raw == s!"`{name}`" && name.length == 7 && name.toList.all ("0123456789abcdef".contains ·) do
    throw <| IO.userError "Invalid historical revision"
  return name

def configuration (dir : System.FilePath) (label a b : String) : IO (String × String) := do
  match label with
  | "Qwen4 BF16" => return ("qwen4", "bf16")
  | "Qwen4 WHT4" => return ("qwen4", "wht4")
  | "Qwen3.8" => return ("qwen", "bf16")
  | "Inkling" =>
    let names ← series dir "inkling" 17
    let i := names.findIdx (· == a)
    let pivot := names.findIdx (· == "5fbf69c")
    unless pivot < names.size && names[i+1]? == some b && i+1 != pivot do
      throw <| IO.userError "Invalid Inkling KV transition"
    return ("inkling", if i < pivot then "fp8" else "wht4-swa-bf16")
  | _ => throw <| IO.userError s!"Unknown series {label}"

def decimal (n : Nat) : String := s!"{n/1000}.{(toString (1000 + n%1000)).drop 1}×"

-- For ten samples the common factor 1/2 in the two medians cancels.
-- Round the exact rational to the nearest thousandth, ties to even.
def medianRatio (x y : List Nat) : Nat :=
  nearestEven (1000 * (x[4]! + x[5]!)) (y[4]! + y[5]!)

def result (dir : System.FilePath) (label a b : String) : IO String := do
  let (engine, mode) ← configuration dir label a b
  let base := dir / "candidate"
  let path := match engine, a, b with
    | "qwen4", "9b4d3db", "5350d83" => base
    | "qwen", "ffc24ed", "3f00280" => base / "terminal"
    | _, _, _ => base / s!"{a}-{b}"
  let (old, new, outputs) ← matchedTimes [path / "forward", path / "reverse"] engine mode "decode"
  let x := old.mergeSort
  let y := new.mergeSort
  let terms := if engine == "qwen4" then 1 else 4
  let passes := fun n => Work.timingCheck x y n 1000 10 terms
  -- Subtract one before division so an exact endpoint remains strict.
  let low := (1000 * (2*x[0]! - terms) - 1) / (2*y[9]! + terms)
  Timing.compare s!"Recheck {label} {a} to {b}" old new low 1000 10 terms outputs
  let some agreement ← Source.check dir (path / "forward") (path / "reverse") engine mode "decode"
      "report" old new low 1000 outputs (some (a,b))
    | throw <| IO.userError "Missing source for historical comparison"
  if passes (low+1) then throw <| IO.userError "Wrong repeat lower bound"
  let flag := fun n => if passes n then "yes" else "no"
  return s!"| {label} | `{a}` | `{b}` | {agreement} | {decimal (medianRatio x y)} | {decimal low} | {flag 1000} | {flag 1010} |"

def check (dir : System.FilePath) : IO Unit := do
  let hits := (← IO.FS.lines (dir / "HISTORY-RESULTS.md")).filter fun s => s.startsWith "| " && s.contains '`'
  let rows := (← IO.FS.lines (dir / "REPEATS.md")).filter fun s =>
    s.trim.startsWith "|" && !s.startsWith "| Series |" && !s.startsWith "|---"
  unless hits.size == 14 && rows.size == hits.size do throw <| IO.userError "Expected 14 historical rechecks"
  let mut seen := []
  for line in hits, row in rows do
    let ["", label, left, right, _, _, ""] := (line.splitOn "|").map String.trim
      | throw <| IO.userError "Invalid historical comparison"
    let a ← revision left
    let b ← revision right
    let key := (label, a, b)
    unless a != b && !seen.contains key do throw <| IO.userError "Repeated or identical transition"
    seen := key :: seen
    let expected ← result dir label a b
    unless row == expected do throw <| IO.userError s!"Incorrect repeat row, expected {expected}"
  IO.println "Checked 14 two-order decode comparisons, matching IDs and 100 ratios each"

end Repeats

namespace Dispatch

def schedule : Array (Array Nat) :=
  #[#[0,1,2,3], #[0,1,3,2], #[1,2,0,3], #[2,3,1,0], #[3,0,2,1]]

def check (dir : System.FilePath) : IO Unit := do
  let base ← IO.FS.lines (dir / "candidate/terminal/forward/qwen/after.txt")
  let _ ← parsePanel base "qwen" "bf16"
  let ids := ((base[0]!).splitOn " ").drop 4
  let mut times : Array (List Nat) := Array.replicate 4 []
  let mut runs : Array (List (List Nat)) := Array.replicate 4 []
  for direction in ["forward", "reverse"] do
    let rows ← IO.FS.lines (dir / "target" / (direction ++ ".txt"))
    unless rows.size == 20 do throw <| IO.userError "Missing dispatch samples"
    for i in [:20] do
      let r := i/4
      let rev := direction == "reverse"
      let j := if rev && r != 0 then 5-r else r
      let choice := schedule[j]![if rev then 3-i%4 else i%4]!
      let "target" :: "round" :: round :: "mask" :: mask :: "decode_ns" :: ns :: "ids" :: observed :=
        rows[i]!.splitOn " " | throw <| IO.userError "Missing dispatch timing or IDs"
      let some n := ns.toNat? | throw <| IO.userError "Bad duration"
      unless round == toString r && mask == toString choice && observed == ids &&
          (if r == 0 then n == 0 else n > 2) do
        throw <| IO.userError "Dispatch order, time or ID mismatch"
      if r > 0 then
        times := times.modify choice (n :: ·)
        runs := runs.modify choice (observed.filterMap String.toNat? :: ·)
  unless times.all (·.length == 8) do throw <| IO.userError "Missing dispatch duration"
  let sorted := times.map fun t => t.mergeSort
  let medians := sorted.map fun x => x[3]! + x[4]!
  let labels := #["Generic RMSNorm and separate projections", "Cached RMSNorm only",
                  "Paired projections only", "Both changes"]
  let mut expected := #[]
  for i in [:4] do
    let t := nearestEven (2*128*100*10^9) medians[i]!
    expected := expected.push s!"| {i} | {labels[i]!} | {t/100}.{(toString (100 + t%100)).drop 1} |"
  for (a,b) in [(0,1),(0,2),(1,3),(2,3),(0,3)] do
    let x := times[a]!
    let y := times[b]!
    let ratio := Repeats.decimal (nearestEven (1000*medians[a]!) medians[b]!)
    let lo := (1000*(sorted[a]![0]! - 2) - 1) / (sorted[b]![7]! + 2)
    let hi := 1000*(sorted[a]![7]! + 2) / (sorted[b]![0]! - 2) + 1
    interval s!"Terminal dispatch {a} to {b}" x y lo hi 4 8
      (some ⟨ids.filterMap String.toNat?, runs[a]!, runs[b]!, 248320, 132, 1⟩)
    let wins := ((x.zip y).filter fun (p,q) => p-2 > q+2).length
    let range := s!"({(Repeats.decimal lo).dropRight 1}, {(Repeats.decimal hi).dropRight 1})"
    expected := expected.push s!"| {a} → {b} | {ratio} | {range} | {wins}/8 |"
  let rows := (← IO.FS.lines (dir / "TARGET.md")).filter fun s =>
    s.startsWith "| " && !s.startsWith "| Configuration |" && !s.startsWith "| Change |"
  unless rows == expected do throw <| IO.userError "Stale dispatch comparison"
  IO.println "Checked 40 dispatch panels and five intervals over 64 duration ratios each"

end Dispatch

namespace DraftTrials

structure Trial where
  times : List Nat := []
  outputs : List (List Nat) := []
  proposed : Nat := 0
  accepted : Nat := 0
  copied : Nat := 0
  kept : Nat := 0
  deriving Inhabited

def fraction (a b : Nat) : String := if b == 0 then "—" else s!"{a}/{b}"

def read (dir : System.FilePath) (pack : String) (ids : List String) : IO (Array Trial) := do
  let mut data : Array Trial := Array.replicate 4 {}
  for direction in ["forward", "reverse"], rev in [:2] do
    let rows ← IO.FS.lines (dir / "draft" / s!"{pack}-{direction}.txt")
    unless rows.size == 70 do throw <| IO.userError "Incomplete greedy controls"
    for i in [:14] do
      let mode := (i/7 + rev)%2
      let r := (i%7)/2
      let suffix := if r == 3 then 0 else (i%7 + rev + r)%2
      let mut output := []
      for p in [:4] do
        let row := rows[5*i+p]!.splitOn " "
        unless row == ["choices", toString p] ++ ((ids.drop (64*p)).take 64) do
          throw <| IO.userError s!"{pack}: different generation in {direction} trial {i}"
        output := output ++ (row.drop 2).filterMap String.toNat?
      let fields := rows[5*i+4]!.splitOn " "
      unless fields.take 6 == ["draft", direction, toString r, toString mode, toString suffix,
                                if r == 3 then "1" else "0"] do
        throw <| IO.userError "Wrong greedy trial order"
      let [ns, proposed, accepted, copied, kept] ← (fields.drop 6).mapM (fun s => do
        let some n := s.toNat? | throw <| IO.userError "Malformed counter"
        pure n) | throw <| IO.userError "Missing counters"
      -- Seven DFlash proposals or four to seven copied tokens per block.
      -- Each of four final blocks may finish without emitting the bonus.
      let least := proposed / 7 + (copied + 6) / 7
      let most := proposed / 7 + copied / 4
      unless ns > 2 && (proposed > 0) == (mode == 1) && (suffix == 1 || copied == 0) &&
             proposed % 7 == 0 && proposed + copied ≤ 7*252 && least ≤ most &&
             least + accepted + kept ≤ 256 && (mode == 0 || 252 ≤ most + accepted + kept) &&
             accepted ≤ proposed && kept ≤ copied && accepted + kept ≤ 252 do
        throw <| IO.userError "Invalid timing or acceptance"
      if r == 1 || r == 2 then
        data := data.modify (2*mode+suffix) fun x =>
          ⟨ns :: x.times, output :: x.outputs, x.proposed+proposed, x.accepted+accepted,
            x.copied+copied, x.kept+kept⟩
  return data

def check (dir : System.FilePath) : IO Unit := do
  let index ← IO.FS.lines (dir / "greedy.tsv")
  let labels := #["Serial", "Suffix", "DFlash", "DFlash + suffix"]
  let mut table := #[]
  for pack in ["pi", "terminal", "cyber"] do
    let #[line] := index.filter (·.startsWith (pack ++ "/serial.greedy\t248320\t"))
      | throw <| IO.userError "Missing or duplicate reference"
    let ids := (line.splitOn "\t").drop 2
    unless ids.length == 256 && ids.all (fun s => (s.toNat?.getD 248320) < 248320) do
      throw <| IO.userError "Invalid serial reference"
    let runs ← read dir pack ids
    let source ← Timing.greedySource index pack
    unless runs.all (·.times.length == 4) do throw <| IO.userError "Missing draft times"
    let x := runs[0]!.times.mergeSort
    for run in runs, i in [:4] do
      let y := run.times.mergeSort
      let rate := nearestEven (252*2*100*10^9) (y[1]!+y[2]!)
      let tps := s!"{rate/100}.{(toString (100 + rate%100)).drop 1}"
      let mut speed := "— | —"
      if i > 0 then
        let ratio := nearestEven (1000*(x[1]!+x[2]!)) (y[1]!+y[2]!)
        let lo := (1000*(x[0]! - 2) - 1) / (y[3]! + 2)
        let hi := 1000*(x[3]! + 2) / (y[0]! - 2) + 1
        interval s!"Qwen {pack} {labels[i]!}{Timing.sourceNote pack}" runs[0]!.times run.times lo hi 4 4
          (some ⟨ids.filterMap String.toNat?, runs[0]!.outputs, run.outputs, 248320, 256, 1⟩)
          (some source)
        let range := s!"({(Repeats.decimal lo).dropRight 1}, {(Repeats.decimal hi).dropRight 1})"
        speed := s!"{Repeats.decimal ratio} | {range}"
      let draft := fraction run.accepted run.proposed
      let suffix := fraction run.kept run.copied
      table := table.push s!"| {pack} | {labels[i]!} | {tps} | {speed} | {draft} | {suffix} |"
  let rows := (← IO.FS.lines (dir / "DRAFT.md")).filter fun s =>
    s.startsWith "| " && !s.startsWith "| Pack |"
  unless table == rows do throw <| IO.userError "Wrong draft measurements"
  IO.println "Checked 21504 generated Qwen3.8 IDs and 9 intervals over 16 timing ratios each"

end DraftTrials

def main (args : List String) : IO Unit := do
  if let ["speedups", path] := args then return ← speedups path
  if let ["draft", path] := args then return ← DraftTrials.check path
  if let ["dispatch", path] := args then return ← Dispatch.check path
  if let ["prefill", path] := args then return ← prefill path
  if let ["paired", path] := args then return ← paired path
  if let ["history", path] := args then return ← history path
  if let ["panels", path] := args then return ← panels path
  if let ["repeats", path] := args then return ← Repeats.check path
  let path :: mode :: stage :: numerator :: denominator :: engine :: extra := args
    | throw <| IO.userError "Expected root, cache mode, stage, integer fraction, engine, optional reverse root"
  let some num := numerator.toNat? | throw <| IO.userError "Invalid numerator"
  let some den := denominator.toNat? | throw <| IO.userError "Invalid denominator"
  unless extra.length ≤ 1 && !extra.contains path && (stage == "decode" || stage == "prefill")
      && num >= den && den > 0 do throw <| IO.userError "Invalid comparison"
  let (old, new, outputs) ← matchedTimes ((path :: extra).map System.FilePath.mk) engine mode stage
  -- With two orders compare across orders as well. A faster machine
  -- state in the second window cannot conceal a slow candidate run.
  let count := 5 * (1 + extra.length)
  Timing.compare s!"Candidate {engine} {mode} {stage}" old new num den count
    (if engine == "qwen4" then 1 else 4) outputs
  if let some dir ← IO.getEnv "CUDA_PAIR_INDICES" then
    let [rev] := extra | throw <| IO.userError "Expected two verified recording orders"
    let policy := (← IO.getEnv "CUDA_SOURCE_PARITY").getD "report"
    discard <| Source.check dir path rev engine mode stage policy old new num den outputs
  IO.println s!"{engine} {mode} {stage} predictions matched and all {count*count} ratios exceed {num}/{den}"
