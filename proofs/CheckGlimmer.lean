import Lean

/-!
Check the two single-pass, seven-prompt decode logs. Trust the acquisition
of the server timings and token IDs, but ignore Python's speed and parity
summaries. Equal token counts let us compare integer durations directly.
-/
open Lean

structure Trial where
  profile : String
  prompt : String
  ctx : Nat
  slots : Nat
  kv : String
  uncensored : Bool
  vec : Bool
  mmvq : Bool
  pair : Bool
  timings : List Json
  tokens : List (List Nat)
  deriving FromJson

def readTrial (line : String) (name : String) (edited spec : Bool) :
    Except String (Nat × Nat × List Nat) := do
  let t : Trial ← fromJson? (← Json.parse line)
  let [tm] := t.timings | throw "expected one timing"
  let [ids] := t.tokens | throw "expected one token sequence"
  let duration ← (← tm.getObjVal? "predicted_ms").getNum?
  unless t.prompt == name && t.profile == (if spec then "df2" else "target") &&
    t.ctx == 1048576 && t.slots == 8 && t.kv == "q4_0" && t.uncensored == edited &&
    t.vec == spec && t.pair == spec && !t.mmvq && ids.length == 256 &&
    (← tm.getObjValAs? Nat "predicted_n") == 256 && (← tm.getObjValAs? Nat "cache_n") == 0 &&
    duration.exponent ≤ 3 && duration.mantissa > 0 do throw s!"bad trial {name}"
  let draft := (tm.getObjValAs? Nat "draft_n").toOption.getD 0
  unless (draft > 0) == spec do throw s!"unexpected drafting {name}"
  return (duration.mantissa.toNat * 10^(3-duration.exponent), ← tm.getObjValAs? Nat "prompt_n", ids)

def checkTrials (lines : List String) (edited : Bool) : Except String (Nat × Nat) := do
  let names := ["long", "edit", "python", "design", "code", "prose", "copy"]
  unless lines.length == 14 do throw "expected 14 records"
  let mut serial := 0
  let mut fast := 0
  for name in names, a in lines.take 7, b in lines.drop 7 do
    let (x, n, ids) ← readTrial a name edited false
    let (y, m, out) ← readTrial b name edited true
    unless n == m && n > 0 && ids == out && x > y do throw s!"failed {name}"
    serial := serial + x
    fast := fast + y
  return (serial, fast)

def main (args : List String) : IO Unit := do
  let [stock, edited] := args | throw <| IO.userError "expected stock and uncensored JSONL"
  for path in [stock, edited], mode in [false, true] do
    let lines ← IO.FS.lines path
    let (x, y) ← IO.ofExcept <| checkTrials lines.toList mode
    IO.println s!"{path} EXACT 1792 IDs, {x} vs {y} us, {100*x/y}% of target throughput (floor)"
