import Lean

/-!
Validate the four-ledger experiment. Trust extraction of
final-answer codes and acquisition of server counts and client timestamps.
Recompute residency, overlap and exact ordered retrieval without reading
the Python success flags or aggregate timings.
-/
open Lean

structure LedgerStream where
  slot : Nat
  start : Json
  first : Json
  «end» : Json
  timings : Json
  codes : List String
  stop : String
  deriving FromJson

def picoseconds (seconds : Json) : Except String Nat := do
  let value ← seconds.getNum?
  unless value.mantissa ≥ 0 && value.exponent ≤ 32 do throw "invalid clock"
  return value.mantissa.toNat * 10^12 / 10^value.exponent

def expectedCodes := [
  ["39a9842b8f", "374ea5b63d", "8f645a3489"], ["ffe5ea32d1", "246714461d", "66ccef8ce1"],
  ["095fb0c189", "2b1727250c", "4a3b8612c9"], ["8d40a4abbb", "c7cd1826ea", "ffe1cc1591"]]

def deployed := "b16ba4329bc637d779c5ca0ec429d735a444ba01aaa8598410cc577499170a5e"

def checkReplay (record : Json) (digest : String) : Except String Unit := do
  let control ← record.getObjVal? "reference"
  let refs ← control.getObjValAs? (List Json) "runs"
  let answers ← (← record.getObjVal? "answers").getObjValAs? (List Json) "runs"
  unless refs.length == 4 && answers.length == 4 && (← control.getObjValAs? String "binary_sha256") == digest do
    throw "bad replay control"
  let mut previous := 0
  for i in [:4], ref in refs, answer in answers, codes in expectedCodes do
    let r : LedgerStream ← fromJson? ref
    let start ← picoseconds r.start
    let first ← picoseconds r.first
    let finish ← picoseconds r.end
    let ids ← ref.getObjValAs? (List Nat) "ids"
    let predicted ← (← answer.getObjVal? "timings").getObjValAs? Nat "predicted_n"
    unless r.slot == i && previous ≤ start && start ≤ first && first < finish &&
           (← r.timings.getObjValAs? Nat "cache_n") == 259936 &&
           (← r.timings.getObjValAs? Nat "prompt_n") == 64 &&
           (← r.timings.getObjValAs? Nat "predicted_n") == predicted &&
           r.timings.getObjValD "draft_n" == Json.null &&
           r.stop == "eos" && r.codes == codes && ids.length == predicted &&
           ids.all (· < 202048) && ids == (← answer.getObjValAs? (List Nat) "ids") do
      throw s!"slot {i} differs from isolated target or invalid replay"
    previous := finish

def checkLedger (record : Json) (mode backend digest : String) : Except String (Nat × Nat × Nat) := do
  unless (← record.getObjValAs? String "profile") == "context-four-" ++ mode &&
         (← record.getObjValAs? String "backend") == backend &&
         (← record.getObjValAs? String "kv") == "q4_0" &&
         (← record.getObjValAs? String "binary_sha256") == digest &&
         (← record.getObjValAs? (List (List String)) "expected") == expectedCodes do
    throw "wrong server or ledger"
  let slots := if backend == "default" then 8 else 4
  let draft ← record.getObjValAs? Nat "draft"
  if backend == "default" then
    unless draft == 0 && digest == deployed do throw "unexpected deployed model"
  else
    unless ["legacy", "tensor"].contains backend && 0 < draft && draft ≤ 5 && digest.length == 64 do
      throw "invalid speculative setup"
    checkReplay record (if backend == "legacy" then deployed else digest)
  for (field, value) in [("ctx", 1048576), ("slots", slots), ("clients", 4), ("prompt_tokens", 260000),
                         ("output_budget", 512), ("seed", 492109)] do
    unless (← record.getObjValAs? Nat field) == value do throw s!"wrong {field}"
  let mut lastFirst := 0
  let mut firstEnd := 14400 * 10^12
  let mut lastEnd := 0
  let mut total := 0
  for phase in ["staged", "answers"] do
    let rows ← (← record.getObjVal? phase).getObjValAs? (List LedgerStream) "runs"
    unless rows.length == 4 do throw "need four streams"
    for i in [:4], r in rows, codes in expectedCodes do
      let start ← picoseconds r.start
      let first ← picoseconds r.first
      let finish ← picoseconds r.end
      unless r.slot == i && start ≤ first && first < finish do throw s!"bad slot or times {i}"
      let cached ← r.timings.getObjValAs? Nat "cache_n"
      let prompt ← r.timings.getObjValAs? Nat "prompt_n"
      let out ← r.timings.getObjValAs? Nat "predicted_n"
      if phase == "staged" then
        unless cached == 0 && prompt == 259936 && out == 1 do throw s!"bad preload {i}"
      else
        let proposals ← fromJson? (α := Option Nat) (r.timings.getObjValD "draft_n")
        unless cached == 259936 && prompt == 64 && out > 1 && out ≤ 512 && r.codes == codes &&
               r.stop == "eos" && ((proposals.getD 0 > 0) == (draft > 0)) do
          throw s!"lost prefix or wrong final answer {i}"
        lastFirst := max lastFirst first
        firstEnd := min firstEnd finish
        lastEnd := max lastEnd finish
        total := total + out
  unless lastFirst < firstEnd do throw "no four-way decode overlap"
  return (total, (firstEnd - lastFirst) / 10^9, total * 100 * 10^12 / lastEnd)

def main (args : List String) : IO Unit := do
  let (backend, digest, stock, edited) ← match args with
    | [s, e] => pure ("default", deployed, s, e)
    | [b, d, s, e] => pure (b, d, s, e)
    | _ => throw <| IO.userError "expected [backend SHA256] stock.json uncensored.json"
  for path in [stock, edited], mode in ["stock", "open"] do
    let record ← IO.ofExcept <| Json.parse (← IO.FS.readFile path)
    let (n, ms, rate) ← IO.ofExcept <| checkLedger record mode backend digest
    IO.println s!"{mode} {backend} EXACT 12/12, 4 × 260000, {ms} ms overlap, {n} tokens, {rate/100}.{rate/10%10}{rate%10} wall tok/s"
