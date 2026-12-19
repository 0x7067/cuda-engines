import Lean.Data.Json
import Lean.Elab.Deriving.FromToJson

/-!
Recompute Strata parity and rates from the raw logs. Trust acquisition of IDs,
configuration and timestamps. Ignore all reported throughput fields. The first
token belongs to prefill. Rates and ratios are truncated to two decimals only
after checking speed with integer microseconds. GGUF agreement is measured
separately from the native serial control.
-/
open Lean

structure Trial where
  prompt : String
  n : Nat
  mode : String
  tp : String
  draft_tp : Nat
  precision : String
  wire : String
  rounds : Nat
  seconds : Json
  ids : List Nat
  deriving FromJson

structure Window where
  profile : String
  prompt : String
  uncensored : Bool
  timings : List Json
  tokens : List (List Nat)
  deriving FromJson

-- A rank is [token ID, gap to the winner in millionths of a nat].
-- Every variant sees the GGUF history. There is no continuation past the
-- first native divergence, so both original histories are identical here.
abbrev Ranking := List (List Nat)

structure Replay where
  model : String
  prompt : String
  gguf : List Nat
  gguf_top : Ranking
  a8 : List Nat
  a8_top : Ranking
  raw : List Nat
  qad : List Nat
  a16 : List Nat
  mix : List Nat
  bias : List Nat
  offset : List Nat
  kv : List Ranking
  deriving FromJson

def top3 (r : Ranking) : Except String (List Nat) := do
  let [[w,0],[b,x],[c,y]] := r | throw "invalid top three"
  unless x ≤ y && w != b && w != c && b != c && [w,b,c].all (· < 202048) do
    throw "invalid ranking"
  return [w,b,c]

def mismatches (a b : List Nat) : Nat :=
  ((a.zip b).filter fun (x,y) => x != y).length

def checkReplays (model : String) (rs : Array Replay) (trials : Array Trial)
    (controls : Array Window) : Except String String := do
  unless rs.size == 7 do throw "expected seven replay windows"
  let mut values := [0,0,0,0,0,0]
  let mut positions := 0
  let mut changed := 0
  let mut second := 0
  let mut rawFlips := 0
  let mut prefill := 0
  let mut kv := 0
  for name in ["code", "prose", "python", "design", "edit", "copy", "long"] do
    let some r := rs.find? (·.prompt == name) | throw s!"missing {name}"
    let some t := trials.find? (fun s => s.prompt == name ++ ".json" && s.mode == "serial")
      | throw s!"missing serial {name}"
    let some b := controls.find? (fun s => s.prompt == name && s.profile == "target")
      | throw s!"missing control {name}"
    let [ids] := b.tokens | throw "expected one GGUF sequence"
    let first := (ids.zip t.ids).findIdx fun (x,y) => x != y
    let n := min 256 (first+1)
    let variants := [r.a8,r.qad,r.a16,r.mix,r.bias,r.offset]
    unless r.model == model && r.gguf == ids.take n && r.a8 == t.ids.take n &&
        r.raw.length + 1 == n && r.raw.all (· < 202048) &&
        variants.all (fun v => v.length == n && v.all (· < 202048)) do
      throw s!"invalid replay window for {name}"
    let g ← top3 r.gguf_top
    let a ← top3 r.a8_top
    unless g.head? == r.gguf.getLast? && a.head? == r.a8.getLast? do
      throw s!"winner disagrees with original trace for {name}"
    positions := positions + n
    values := List.zipWith (· + ·) values (variants.map (mismatches r.gguf))
    if first == 256 then
      unless r.kv.isEmpty do throw "unexpected KV test without a divergence"
    else
      let some x := g.head? | throw "missing GGUF winner"
      let some y := a.head? | throw "missing A8 winner"
      unless g.contains y && a.contains x do throw s!"winner outside opposite top three for {name}"
      changed := changed + 1
      if a[1]? == some x && g[1]? == some y then second := second + 1
      if r.raw.getLast? == some x then rawFlips := rawFlips + 1
      let [q,f] := r.kv | throw "missing paired KV snapshots"
      let q4 ← top3 q
      let f16 ← top3 f
      if q4.head? != some x then prefill := prefill + 1
      if q4.head? != f16.head? then kv := kv + 1
  return s!"{positions} common-history decisions, GGUF differences [a8,qad,a16,mix,bias,offset] {values}, {changed} first differences, {second} mutual runners-up, {rawFlips} raw recoveries, {prefill} prefill changes, {kv} KV changes"

structure Lane where
  lane : Nat
  prompt : String
  n : Nat
  rounds : Nat
  ready_us : Nat
  begin_us : Nat
  start_us : Nat
  stop_us : Nat
  end_us : Nat
  ids : List Nat
  deriving FromJson

def decimal (x y : Nat) : String :=
  let r := x * 100 / y
  s!"{r / 100}.{r / 10 % 10}{r % 10}"

def rate (tokens us : Nat) := decimal (tokens * 1000000) us

def micros (t : Trial) (mode : String) : Except String Nat := do
  let d ← t.seconds.getNum?
  unless t.mode == mode && t.tp == "1" && t.draft_tp == 1 && t.precision == "a8" &&
      t.wire == "fp32" && d.mantissa > 0 && d.exponent ≤ 6 do
    throw s!"invalid {mode} configuration or timing for {t.prompt}"
  return d.mantissa.toNat * 10^(6 - d.exponent)

def checkFour (lanes : Array Lane) (refs : List Trial) : Except String String := do
  unless lanes.size == 4 do throw "expected four lanes"
  let some first := lanes[0]? | throw "missing first lane"
  let start := lanes.foldl (fun t l => max t l.start_us) 0
  let stop := lanes.foldl (fun t l => min t l.stop_us) first.stop_us
  let beginUs := first.begin_us
  let endUs := lanes.foldl (fun t l => max t l.stop_us) 0
  unless start < stop do throw "no four-way overlap"
  for l in lanes, i in [:4], name in ["python.json", "design.json", "edit.json", "prose.json"] do
    let some ref := refs.find? (·.prompt == name) | throw s!"missing reference {name}"
    unless l.lane == i && l.prompt == name && l.n == ref.n && l.ids == ref.ids &&
        l.rounds == ref.rounds && l.begin_us == beginUs && l.end_us == endUs &&
        l.ready_us ≤ beginUs && beginUs ≤ l.start_us && l.start_us < l.stop_us do
      throw s!"bad lane {i}"
  return s!"4/4 lanes EXACT, overlap {stop-start} us, 1020 tokens in {endUs-beginUs} us ({rate 1020 (endUs-beginUs)} tok/s)"

def checkCapture (trials : Array Trial) (windows : Array Window) (lanes : Array Lane)
    (edited : Bool) : Except String (Array String) := do
  let baselines := windows.filter (·.profile == "target")
  unless trials.size == 29 && baselines.size == 7 do throw "wrong trial or control count"
  let some warm := trials[0]? | throw "missing warmup"
  unless warm.prompt == "code.json" && warm.mode == "graph" && warm.ids.length == 24 do
    throw "expected one 24-token warmup"
  let mut refs := []
  let mut out := #[]
  let mut serial := 0
  let mut eager := 0
  let mut graph := 0
  let mut exact := 0
  for name in ["code", "prose", "python", "design", "edit", "copy", "long"], i in [:7] do
    let some b := baselines.find? (·.prompt == name) | throw s!"missing GGUF {name}"
    let [ids] := b.tokens | throw "expected one GGUF sequence"
    let [tm] := b.timings | throw "expected one GGUF timing"
    let n ← tm.getObjValAs? Nat "prompt_n"
    unless b.uncensored == edited && n > 0 && ids.length == 256 && ids.all (· < 202048) do
      throw s!"invalid GGUF {name}"
    let [s,g,e,r] := (trials.extract (4*i+1) (4*i+5)).toList | throw "incomplete group"
    for t in [s,g,e,r] do
      unless t.prompt == name ++ ".json" && t.n == n && t.ids.length == 256 &&
          t.ids.all (· < 202048) && t.ids == s.ids do throw s!"native parity failed for {name}"
    unless s.rounds == 255 && 16 ≤ g.rounds && g.rounds ≤ 255 &&
        g.rounds == r.rounds && g.rounds == e.rounds do throw s!"invalid rounds for {name}"
    serial := serial + (← micros s "serial")
    eager := eager + (← micros e "eager")
    let both := (← micros g "graph") + (← micros r "graph")
    graph := graph + both
    refs := g :: refs
    let first := (ids.zip g.ids).findIdx (fun (a,b) => a != b)
    if first == 256 then exact := exact + 1
    let parity := if first == 256 then "EXACT" else s!"DIFF@{first}"
    out := out.push s!"{name} graph {rate 510 both} tok/s, GGUF {parity}"
  unless graph < 2 * serial && graph < 2 * eager do throw "aggregate speedup failed"
  out := out.push s!"7/7 native EXACT, {exact}/7 GGUF EXACT"
  out := out.push s!"graph {rate 3570 graph} tok/s, serial {rate 1785 serial} ({decimal (2*serial) graph}x), eager {rate 1785 eager} ({decimal (2*eager) graph}x)"
  return out.push (← checkFour lanes refs)

def loadRows {α : Type} [FromJson α] (path : String) : IO (Array α) := do
  (← IO.FS.lines path).mapM fun line => IO.ofExcept (Json.parse line >>= fromJson?)

def main (args : List String) : IO Unit := do
  let [root] := args | throw <| IO.userError "expected glimmer/results directory"
  for model in ["stock", "open"] do
    IO.println model
    let rows ← loadRows (α := Trial) s!"{root}/strata/{model}.jsonl"
    let controls ← loadRows (α := Window) s!"{root}/window-{model}.jsonl"
    let lanes ← loadRows (α := Lane) s!"{root}/strata/four-{model}.jsonl"
    for line in ← IO.ofExcept (checkCapture rows controls lanes (model == "open")) do
      IO.println line
    let replays ← loadRows (α := Replay) s!"{root}/strata/replay-{model}.jsonl"
    IO.println (← IO.ofExcept (checkReplays model replays rows controls))
