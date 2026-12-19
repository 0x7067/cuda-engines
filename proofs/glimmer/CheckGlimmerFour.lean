import Lean

/-!
Check four.py captures against their own backend's isolated greedy controls.
Trust acquisition of IDs, timings and configuration. Ignore Python's parity,
overlap and rate summaries. All rates are tokens/s rounded down to hundredths.
Wall, decode and the 60 tok/s threshold use client monotonic timestamps.
Server predicted_ms is an independent second metric. The first token is
prefill and excluded from decode.

`lean --run proofs/glimmer/CheckGlimmerFour.lean -- --require auto24 60 --faster-than pool run.jsonl`

This requires at least 60 tok/s from every client in every auto24 repeat in
every file. The optional `--faster-than pool` also requires higher aggregate
client decode throughput than pool at each matching repeat index. Both checks
precede rounding.
-/
open Lean

structure Config where
  backend : String
  ctx : Nat
  kv : String
  slots : Nat
  clients : Nat
  tokens : Nat
  corpus : String
  uncensored : Bool
  rows : Nat
  fast_host : Bool
  uniform : Bool
  greedy : Bool
  select : Bool
  imma : Bool
  mask : Bool
  plan : Bool
  conv : Bool
  binary_sha256 : String
  reference_sha256 : String
  deriving FromJson, BEq

structure SlotRun where
  slot : Nat
  ids : List Nat
  start : Nat
  first : Nat
  «end» : Nat
  timings : Json
  deriving FromJson

def micros (tm : Json) (key : String) : Except String Nat := do
  let ms ← (← tm.getObjVal? key).getNum?
  unless ms.exponent ≤ 3 && ms.mantissa > 0 do throw s!"bad {key}"
  return ms.mantissa.toNat * 10^(3 - ms.exponent)

def checkTiming (tm : Json) (tokens : Nat) (spec : Bool) : Except String (Nat × Nat) := do
  let prompt ← tm.getObjValAs? Nat "prompt_n"
  unless prompt > 0 && (← tm.getObjValAs? Nat "cache_n") == 0 &&
      (← tm.getObjValAs? Nat "predicted_n") == tokens do throw "bad prompt/cache/output counts"
  let proposed ← fromJson? (α := Option Nat) (tm.getObjValD "draft_n")
  let accepted ← fromJson? (α := Option Nat) (tm.getObjValD "draft_n_accepted")
  let p := proposed.getD 0
  let a := accepted.getD 0
  unless (p > 0) == spec && (!spec || accepted.isSome) && a ≤ p && a < tokens do
    throw "unexpected drafting"
  return (prompt, ← micros tm "predicted_ms")

def rate (tokens ns : Nat) : String :=
  let n := tokens * 100 * 10^9 / ns
  s!"{n / 100}.{n / 10 % 10}{n % 10}"

def isDigest (s : String) : Bool :=
  s.length == 64 && s.toList.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f'))

structure Requirement where
  profile : String
  minimum : Nat
  baseline : Option String

def checkCapture (lines : List String) (requirement : Option Requirement := none) :
    Except String (List String) := do
  let serial :: trials := lines | throw "empty capture"
  let control ← Json.parse serial
  let cfg : Config ← fromJson? control
  let refs ← control.getObjValAs? (List (List Nat)) "refs"
  let timings ← control.getObjValAs? (List Json) "timings"
  let hashes ← control.getObjValAs? (List String) "prompt_hashes"
  unless isDigest cfg.binary_sha256 && isDigest cfg.reference_sha256 &&
      hashes.length == 4 && hashes.all isDigest && hashes.eraseDups.length == 4 &&
      ["legacy", "tensor", "tall"].contains cfg.backend &&
      (cfg.backend == "legacy" || cfg.binary_sha256 == cfg.reference_sha256) &&
      (!cfg.imma || (cfg.backend == "legacy" && cfg.uniform)) && (!cfg.select || cfg.greedy) do
    throw "bad binary, prompts or kernel configuration"
  unless control.getObjValD "profile" == .str "serial" && cfg.clients == 4 &&
      [4, 8].contains cfg.slots && cfg.ctx == 1048576 && cfg.kv == "q4_0" &&
      cfg.tokens > 1 && refs.length == 4 && timings.length == 4 && !trials.isEmpty do
    throw "expected four isolated controls followed by concurrent trials"
  let prompts ← timings.mapM fun t => do return (← checkTiming t cfg.tokens false).1
  let mut summaries := []
  let mut seen := []
  let mut durations := []
  let mut lastEnd := 0
  for line in trials do
    let trial ← Json.parse line
    let profile ← trial.getObjValAs? String "profile"
    let idx ← trial.getObjValAs? Nat "iteration"
    let label := s!"{profile}[{idx}]"
    let rows ← trial.getObjValAs? (List SlotRun) "runs"
    unless (← fromJson? trial) == cfg && rows.length == 4 &&
        idx == seen.count profile &&
        ["pool","aligned","df1","df2","four1","four2","auto8","auto12","four3","auto16","four4",
         "four5","auto24"].contains profile do throw s!"{label} bad trial metadata"
    seen := profile :: seen
    let spec := !["pool", "aligned"].contains profile
    let some head := rows.head? | throw "missing streams"
    let mut start := head.start
    let mut first := head.first
    let mut lastFirst := head.first
    let mut firstEnd := head.end
    let mut finish := head.end
    let mut slowest := 0
    let mut longest := 0
    for i in [:4], r in rows, ids in refs, prompt in prompts do
      unless r.slot == i && r.ids == ids && ids.length == cfg.tokens && ids.all (· < 202048) do
        throw s!"{label} slot {i} token mismatch"
      let (n, us) ← (checkTiming r.timings cfg.tokens spec).mapError fun err => s!"{label} slot {i} {err}"
      unless n == prompt && lastEnd < r.start && r.start < r.first && r.first < r.end &&
          (us + (← micros r.timings "prompt_ms")) * 1000 ≤ r.end - r.start do
        throw s!"{label} slot {i} bad prompt or timing"
      start := min start r.start
      first := min first r.first
      lastFirst := max lastFirst r.first
      firstEnd := min firstEnd r.end
      finish := max finish r.end
      slowest := max slowest us
      longest := max longest (r.end - r.first)
    unless lastFirst < firstEnd do throw s!"{label} no four-way decode overlap"
    lastEnd := finish
    let wall := rate (4 * cfg.tokens) (finish - start)
    let decode := rate (4 * (cfg.tokens - 1)) (finish - first)
    let minimum := rate (cfg.tokens - 1) (slowest * 1000)
    let stream := rate (cfg.tokens - 1) longest
    let hit := if (cfg.tokens - 1) * 10^9 ≥ 60 * longest then "yes" else "no"
    summaries := s!"{label} EXACT {4 * cfg.tokens} IDs, wall {wall}, decode {decode}, min server {minimum}, min client {stream}, all ≥60 {hit}" :: summaries
    if let some req := requirement then
      if profile == req.profile && (cfg.tokens - 1) * 10^9 < req.minimum * longest then
        throw s!"{label} min client {stream} below required {req.minimum} tok/s"
      durations := ((profile, idx), finish - first) :: durations
  let some sample := seen.head? | throw "missing trials"
  unless seen.all (fun p => seen.count p == seen.count sample) do throw "inconsistent repeat counts"
  if let some req := requirement then
    unless seen.contains req.profile do throw s!"missing required profile {req.profile}"
    summaries := s!"{req.profile} all 4 clients ≥{req.minimum} tok/s in {seen.count req.profile} trial(s)" :: summaries
    if let some base := req.baseline then
      -- Equal client and token counts make speedup the inverse duration ratio.
      for i in [:seen.count req.profile] do
        let some ns := durations.lookup (req.profile, i) | throw s!"missing {req.profile}[{i}]"
        let some refNs := durations.lookup (base, i) | throw s!"missing baseline {base}[{i}]"
        unless ns < refNs do throw s!"{req.profile}[{i}] did not beat {base}[{i}] on decode"
        let gain := (refNs - ns) * 10000 / ns
        summaries := s!"{req.profile}[{i}] decode +{gain/100}.{gain/10%10}{gain%10}% vs {base}[{i}]" :: summaries
  return summaries.reverse

def options (args : List String) : Except String (Option Requirement × List String) := do
  match args with
  | "--require" :: profile :: value :: rest =>
    let some minimum := value.toNat? | throw "expected integer tok/s"
    unless minimum > 0 do throw "minimum tok/s must be positive"
    match rest with
    | "--faster-than" :: base :: paths => return (some ⟨profile, minimum, some base⟩, paths)
    | ["--faster-than"] => throw "expected --faster-than BASELINE"
    | _ => return (some ⟨profile, minimum, none⟩, rest)
  | "--require" :: _ => throw "expected --require PROFILE MIN_TPS [--faster-than BASELINE]"
  | _ => return (none, args)

def main (args : List String) : IO Unit := do
  let (requirement, paths) ← IO.ofExcept (options args)
  if paths.isEmpty then throw <| IO.userError "expected four.py JSONL capture(s)"
  for path in paths do
    let lines ← IO.FS.lines path
    let results ← IO.ofExcept <| (checkCapture lines.toList requirement).mapError fun err => s!"{path} {err}"
    for line in results do IO.println s!"{path} {line}"
