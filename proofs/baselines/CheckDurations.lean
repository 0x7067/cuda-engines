import Timing

-- Work.timingCheck compares every pair of observations and widens each
-- duration by half of its final printed unit for each summand.
def digits (label text : String) : IO Nat := do
  unless text.startsWith label do throw <| IO.userError s!"Expected {label}"
  let some value := (text.drop label.length).toNat?
    | throw <| IO.userError s!"Expected digits in {text}"
  return value

def duration (label text : String) (places : Nat) : IO Nat := do
  let [whole, frac] := text.splitOn "." | throw <| IO.userError text
  unless frac.length == places do throw <| IO.userError s!"Wrong precision in {text}"
  let value := (← digits label whole) * 10^places + (← digits "" frac)
  unless 0 < value do throw <| IO.userError "Expected positive time"
  return value

def bound (name : String) (old new : List Nat) (num count : Nat)
    (addends : Nat := 1) : IO Unit := do
  Timing.bound name old new num 100 count addends
  IO.println s!"{name} ratio > {num}/100 for all {count*count} comparisons"

def vision (file : System.FilePath) : IO Unit := do
  let lines ← IO.FS.lines file
  let times := lines.filter fun s => (s.splitOn "pair=").length > 1
  unless times.size == 30 do throw <| IO.userError "Incomplete encoder capture"
  for (engine, rows, width, limit) in [("qwen",64,5120,141), ("qwen4",64,2048,141),
                                      ("inkling",256,2304,365)] do
    let samples := times.filter (·.startsWith (engine ++ " "))
    unless samples.size == 10 do throw <| IO.userError engine
    let mut old := []
    let mut new := []
    for i in [:10] do
      let _ :: pair :: order :: mode :: h :: "x" :: w :: "repeat" :: "EXACT" :: "ns" :: ns :=
        samples[i]!.splitOn " " | throw <| IO.userError "Invalid timing or repeat mismatch"
      let m := (i/2 + i%2) % 2
      unless pair == s!"pair={i/2+1}" && order == s!"order={i%2}" && mode == s!"mode={m}"
          && h == toString rows && w == toString width && ns.length == 5 do
        throw <| IO.userError "Mismatched vision workloads"
      for time in ns do
        let t ← digits "" time
        if m == 0 then old := t :: old else new := t :: new
    -- Repeated encodes must agree within each implementation. Equality
    -- across implementations is checked separately against captured bytes.
    bound s!"{engine} encoder" old new limit 25

-- Only the final sweep retained the exact tokens of every timed run.
def inklingRuns (rows : Array String) (mode : String) : IO (List (List Nat)) := do
  let mut runs := []
  for i in [1:6] do
    let mut ids := []
    for (trial,n) in [("python",64), ("portuguese",64), ("arithmetic",39)] do
      let #[line] := rows.filter (·.startsWith s!"inkling {trial} {mode}{i} ")
        | throw <| IO.userError "Expected one timed Inkling generation"
      let toks ← ((line.splitOn " ").drop 3).mapM (digits "")
      unless toks.length == n do throw <| IO.userError "Wrong Inkling generation length"
      ids := ids ++ toks
    runs := ids :: runs
  return runs

def inklingIndex (rows : Array String) (mode : String) : IO (List Nat) := do
  let #[line] := rows.filter (·.startsWith s!"inkling/{mode}.decode\t200058\t")
    | throw <| IO.userError "Expected one Inkling winner list"
  ((line.splitOn "\t").drop 2).mapM (digits "")

def inkling (file : System.FilePath) (mathBound : Nat)
    (captures : Option System.FilePath := none) : IO Unit := do
  let lines ← IO.FS.lines file
  unless lines.size == 15 do throw <| IO.userError "Incomplete DSpark capture"
  let cases := #[("python",64), ("portuguese",64), ("arithmetic",39)]
  let mut plain := []
  let mut draft := []
  let mut mathPlain := []
  let mut mathDraft := []
  for i in [:5] do
    let mut a := 0
    let mut b := 0
    for j in [:3] do
      let [name, "EXACT", greedy, dspark, _, stop, pair, x, y] := lines[3*i+j]!.splitOn " "
        | throw <| IO.userError "Malformed DSpark sample or parity failure"
      let (prompt, count) := cases[j]!
      let finish := if j == 2 then "finish=stop/stop" else "finish=length/length"
      unless name == prompt && greedy == s!"greedy={count}" && dspark == s!"DSpark={count}"
          && stop == finish && pair == s!"pair={i+1}" do
        throw <| IO.userError "Mismatched DSpark workloads"
      let s ← duration "plain_ms=" x 6
      let t ← duration "spec_ms=" y 6
      if j == 2 then
        mathPlain := s :: mathPlain
        mathDraft := t :: mathDraft
      a := a + s
      b := b + t
    plain := a :: plain
    draft := b :: draft
  if Work.timingCheck mathPlain mathDraft (mathBound+1) 100 5 1 then
    throw <| IO.userError "Arithmetic bound is not tight to one percentage point"
  let mathName := "Inkling arithmetic DSpark / serial"
  let allName := "Inkling whole panel serial / DSpark"
  match captures with
  | none =>
    bound mathName mathPlain mathDraft mathBound 5
    bound allName draft plain 115 5 3
  | some root =>
    let rows ← IO.FS.lines (root / "continuations.tokens")
    let index ← IO.FS.lines (root / "continuations.tsv")
    let ref ← inklingIndex index "serial"
    let source ← inklingIndex index "source"
    let left ← inklingRuns rows "serial"
    let right ← inklingRuns rows "dspark"
    let math := fun (xs : List Nat) => xs.drop 128
    Timing.compare mathName mathPlain mathDraft mathBound 100 5 1
      ⟨math ref, left.map math, right.map math, 200058, 39, 1⟩ (some (math source))
    Timing.compare allName draft plain 115 100 5 3
      ⟨ref, right, left, 200058, 167, 1⟩ (some source)

def keys (file : System.FilePath) : IO Unit := do
  let lines ← IO.FS.lines file
  unless lines.size == 4 && lines[0]!.endsWith " EXACT" && lines[3]!.endsWith " EXACT" do
    throw <| IO.userError "Key parity missing"
  for (i, size, limit) in [(1,98304,105), (2,248320,113)] do
    let [vocab, "median", "us", x, y] := lines[i]!.splitOn " "
      | throw <| IO.userError "Missing key measurements"
    unless vocab == s!"vocab={size}" do throw <| IO.userError "Wrong vocabulary"
    bound s!"DFlash key median ({size})" [← duration "reference=" x 3]
      [← duration "integer=" y 3] limit 1

-- Twenty alternating pairs, 500 calls per timing. Work with twice the
-- median so neither the even sample count nor conversion from 10⁻⁶ to
-- 10⁻³ microseconds requires a floating-point division.
def twiceMedian (samples : List Nat) (label reported : String) : IO Nat := do
  unless samples.length == 20 do throw <| IO.userError "Missing key timings"
  let xs := samples.mergeSort
  let value := xs[9]! + xs[10]!
  let printed := 2000 * (← duration label reported 3)
  unless value ≤ printed + 1001 && printed ≤ value + 1001 do
    throw <| IO.userError "Wrong DFlash key median"
  return value

def keySamples (file : System.FilePath) : IO Unit := do
  let lines ← IO.FS.lines file
  unless lines.size == 84 && lines[0]!.endsWith " EXACT" && lines[83]!.endsWith " EXACT" do
    throw <| IO.userError "Missing key parity or samples"
  for (offset, size, threshold) in [(1,98304,105), (42,248320,113)] do
    let mut old := []
    let mut new := []
    for j in [:40] do
      let ["key_sample", v, r, o, variant, "calls=500", us, "EXACT"] :=
          lines[offset+j]!.splitOn " " | throw <| IO.userError "Malformed key sample"
      let pair := j / 2 + 1
      let order := j % 2
      let mode := (pair + order) % 2
      unless v == s!"vocab={size}" && r == s!"round={pair}" && o == s!"order={order}" &&
          variant == s!"integer={mode}" do throw <| IO.userError "Wrong key workload or order"
      let t ← duration "us=" us 6
      if mode == 0 then old := t :: old else new := t :: new
    let [v, "median", "us", x, y] := lines[offset+40]!.splitOn " "
      | throw <| IO.userError "Missing key median"
    unless v == s!"vocab={size}" do throw <| IO.userError "Wrong vocabulary"
    let a ← twiceMedian old "reference=" x
    let b ← twiceMedian new "integer=" y
    bound s!"DFlash key repeat median ({size})" [a] [b] threshold 1 2
    bound s!"DFlash key repeat ({size})" old new 100 20 1

-- Qwen4 selection only. Each tuple gives row count, last context,
-- lower bound on all 25 ratios in hundredths and the ratio of median
-- durations rounded to thousandths. Each duration is in picoseconds.
def qsa (file : System.FilePath) (recheck := false) : IO Unit := do
  let lines ← IO.FS.lines file
  let cases := if recheck then
               [(1,2563,166,1670), (1,4096,186,1875), (1,16384,328,3296),
                (1,65536,653,6569), (1,262144,2176,24164),
                (512,2563,179,1815), (512,4096,196,1962), (512,16384,206,2098),
                (512,65536,942,9563), (512,262144,677,6801)]
               else [(1,2563,168,1692), (1,4096,187,1877), (1,16384,329,3308),
                (1,65536,658,6589), (1,262144,2176,24214),
                (512,2563,179,1815), (512,4096,194,1971), (512,16384,209,2102),
                (512,65536,950,9937), (512,262144,676,6791)]
  unless lines.size == 11 * cases.length do throw <| IO.userError "Incomplete QSA capture"
  let mut offset := 0
  for (rows, ctx, lower, ratio) in cases do
    let calls := if rows == 1 then 50 else 5
    let mut binary := []
    let mut radix := []
    for j in [:10] do
      let ["qsa", n, c, p, o, variant, reps, us, "EXACT"] := lines[offset+j]!.splitOn " "
        | throw <| IO.userError "Malformed QSA sample or failed parity"
      let pair := j / 2 + 1
      let order := j % 2
      let mode := (pair + order) % 2
      unless n == s!"rows={rows}" && c == s!"ctx={ctx}" && p == s!"pair={pair}" &&
          o == s!"order={order}" && variant == s!"radix={mode}" && reps == s!"calls={calls}" do
        throw <| IO.userError "Wrong QSA workload or order"
      let t ← duration "us=" us 6
      if mode == 0 then binary := t :: binary else radix := t :: radix
    let [n, c, "median", "us", x, y, "CPU", "exact"] := lines[offset+10]!.splitOn " "
      | throw <| IO.userError "Missing QSA median or CPU parity"
    let a := binary.mergeSort[2]!
    let b := radix.mergeSort[2]!
    unless n == s!"rows={rows}" && c == s!"ctx={ctx}" &&
        a == (← duration "binary=" x 6) && b == (← duration "radix=" y 6) do
      throw <| IO.userError "Wrong QSA median"
    -- Check both edges of the displayed rounding interval, reversing
    -- the two lists to obtain the upper bound.
    unless Work.timingCheck [a] [b] (2*ratio-1) 2000 1 &&
        Work.timingCheck [b] [a] 2000 (2*ratio+1) 1 do
      throw <| IO.userError "Wrong QSA median ratio"
    bound s!"QSA rows={rows} ctx={ctx} radix / binary" binary radix lower 5
    offset := offset + 11

structure LongPrompt where
  ids : List Nat
  binary : List Nat
  radix : List Nat
  deriving Inhabited

def readLong (file : System.FilePath) : IO (Array LongPrompt) := do
  let lines ← IO.FS.lines file
  unless lines.size == 24 do throw <| IO.userError "Incomplete QSA generation capture"
  let mut prompts := #[]
  for n in [4096, 16384], i in [:2] do
    let start := 12*i
    let mut ref := []
    for mode in [:2] do
      let "qsa_ids" :: variant :: ids := lines[start+mode]!.splitOn " "
        | throw <| IO.userError "Malformed QSA predictions"
      unless variant == s!"radix={mode}" && ids.length == 65 && (mode == 0 || ids == ref) do
        throw <| IO.userError "Different QSA predictions"
      for token in ids do
        let id ← digits "" token
        unless id < 248320 && id != 248044 && id != 248046 do
          throw <| IO.userError "Invalid or stopped QSA generation"
      ref := ids
    let mut binary := []
    let mut radix := []
    for j in [:10] do
      let ["qsa_decode", ctx, "steps=64", p, o, variant, ns, "EXACT"] :=
          lines[start+2+j]!.splitOn " " | throw <| IO.userError "Missing QSA sample or failed parity"
      let pair := j / 2 + 1
      let order := j % 2
      let mode := (pair + order) % 2
      let t ← digits "ns=" ns
      unless ctx == s!"prefix={n}" && p == s!"pair={pair}" && o == s!"order={order}" &&
          variant == s!"radix={mode}" && 0 < t do throw <| IO.userError "QSA workload mismatch"
      if mode == 0 then binary := t :: binary else radix := t :: radix
    prompts := prompts.push (LongPrompt.mk (← ref.mapM (digits "")) binary radix)
  return prompts

-- The original experiment compares selectors within a build. Compare the
-- same selector across builds separately. One ID vector covers five calls
-- to the timing loop, which checks all 65 predictions on every pass.
def longDecode (dir : System.FilePath) : IO Unit := do
  let original ← readLong (dir / "qsa-decode.txt")
  let root := dir / ".." / "speedups" / "long"
  let mut runs := #[]
  for order in ["forward", "reverse"] do
    for side in ["before", "after"] do
      runs := runs.push (← readLong (root / s!"{order}-{side}.txt"))
  for (n, ratio, lower) in [(4096, 1017, 1011), (16384, 1053, 1050)], i in [:2] do
    let ⟨ids, binary, radix⟩ := original[i]!
    let a := binary.mergeSort[2]!
    let b := radix.mergeSort[2]!
    unless Work.timingCheck [a] [b] (2*ratio-1) 2000 1 2 &&
        Work.timingCheck [b] [a] 2000 (2*ratio+1) 1 2 do
      throw <| IO.userError "Wrong or ambiguous rounded QSA ratio"
    Timing.bound s!"Unbound QSA {n}" binary radix lower 1000 5 2
    IO.println s!"QSA {n}: median {a} to {b} ns, ratio rounds to {ratio}/1000, all 25 > {lower}/1000"
    for selector in ["binary", "radix"] do
      let times := fun j => if selector == "radix" then runs[j]![i]!.radix.reverse
                            else runs[j]![i]!.binary.reverse
      if times 0 == times 2 || times 1 == times 3 then
        throw <| IO.userError "Duplicate QSA trial vector across orders"
      let before := times 0 ++ times 2
      let after := times 1 ++ times 3
      let name := s!"Unbound K8V5 {n} {selector} across builds"
      -- steady_clock durations were truncated to ns. Allow one ns per side.
      let (lo, hi) ← Timing.extrema before after 2
      Timing.compare name before after lo 1000 10 2
        ⟨ids, [runs[0]![i]!.ids, runs[2]![i]!.ids],
         [runs[1]![i]!.ids, runs[3]![i]!.ids], 248320, 65, 5⟩
      Timing.bound (name ++ " inverse") after before 1000 hi 10 2
      Timing.medians (name ++ " forward") (times 0) (times 1) 64
      Timing.medians (name ++ " reverse") (times 2) (times 3) 64
      Timing.medians (name ++ " pooled") before after 64
      IO.println s!"{name} all 100 ratios in ({lo}/1000, {hi}/1000)"

-- The fast verifier is a counterexample to parity. Link each shared
-- history to the two score rows checked independently by CheckRows.
def fastVerify (dir : System.FilePath) : IO Unit := do
  let runs ← IO.FS.lines (dir / "fast-verify.txt")
  let refs ← IO.FS.lines (dir / ".." / "continuations.tokens")
  let witnesses ← IO.FS.lines (dir / ".." / "fast-verify.tsv")
  unless runs.size == 16 && witnesses.size == 4 do throw <| IO.userError "Incomplete fast run"
  let mut atRow := 0
  for (name, n) in [("chat", 57), ("code", 128), ("math", 61), ("pt", 17), ("json", 63), ("count", 128)],
      i in [:6] do
    let ["fast_ids", trial, common, size, "identical=1", "first_score=1", raw] :=
        runs[i]!.splitOn " " | throw <| IO.userError "Malformed fast trace"
    let tag := s!"swift {name} serial "
    let [line] := refs.toList.filter (·.startsWith tag) | throw <| IO.userError "Missing serial trace"
    let ref ← ((line.drop tag.length).splitOn " ").mapM (digits "")
    let fast ← ((raw.drop 4).splitOn ",").mapM (digits "")
    unless trial == s!"name={name}" && common == s!"common={n}" &&
        size == s!"same_history={min 128 (n+1)}" && raw.startsWith "ids=" && fast.length == 128 &&
        ref.length == 192 && (fast ++ ref.take 128).all (fun x => x < 248320 && x != 248044 && x != 248046) &&
        ref.take n == fast.take n do
      throw <| IO.userError s!"Wrong common history for {name}"
    if n < 128 then
      let [path, "swift", "default", "fast", idx, "248320", x, _, y, _] :=
          witnesses[atRow]!.splitOn "\t" | throw <| IO.userError "Invalid fast counterexample"
      unless path == name ++ ".first" && idx == toString n && ref[n]! != fast[n]! &&
          x == toString ref[n]! && y == toString fast[n]! do
        throw <| IO.userError "Wrong first difference"
      atRow := atRow + 1
  let mut old := []
  let mut new := []
  for j in [:10] do
    let ["fast_verify", pair, order, flag, "tokens=762", steps, ns] :=
      runs[6+j]!.splitOn " " | throw <| IO.userError "Bad fast verification timing"
    let m := (j/2 + j%2) % 2
    unless pair == s!"pair={j/2+1}" && order == s!"order={j%2}" && flag == s!"fast={m}" &&
        steps == s!"steps={239+m}" do throw <| IO.userError "Different verifier workload"
    let t ← digits "ns=" ns
    if m == 0 then old := t :: old else new := t :: new
  bound "Swift fast verifier (four changed histories)" old new 107 5 12


-- Read the reported ratios as exact thousandths. Validate the workload
-- and pairing before trying the bounds, with ±1 ns per printed duration.
def workers (dir : System.FilePath) : IO Unit := do
  let table := (← IO.FS.lines (dir / "WORKERS.md")).filter (·.startsWith "| [")
  unless table.size == 12 do throw <| IO.userError "Incomplete worker report"
  for name in ["qwen4", "unbound", "swift", "dense"], k in [:4] do
    let file := s!"batch-{name}.txt"
    let runs ← IO.FS.lines (dir / "workers" / file)
    let w8 := if name == "dense" then 1 else 0
    unless runs.size == 39 && runs[0]! ==
        s!"Qwen4 paged K8V5 ctx=128 chunk=64 pool_tokens=1024 dense8={w8} no draft, forced histories" do
      throw <| IO.userError "Wrong worker settings"
    for i in [:8] do
      let b := if i == 0 then 8 else i+1
      let batch := if i == 0 then 0 else 1
      unless runs[i+1]! == s!"batch_parity B={b} batch={batch} prefix={b} decode={32*b} continuation={b} vocab=248320 EXACT" do
        throw <| IO.userError "Missing worker parity"
    for b in [2,4,8], i in [:3] do
      let mut serial := []
      let mut grouped := []
      for j in [:10] do
        let ["batch_decode", width, "steps=32", pair, order, batch, time, "EXACT"] :=
            runs[9 + 10*i + j]!.splitOn " " | throw <| IO.userError "Malformed batch sample"
        let m := (j/2 + 1 + j%2) % 2
        unless width == s!"B={b}" && pair == s!"pair={j/2+1}" &&
               order == s!"order={j%2}" && batch == s!"batch={m}" do
          throw <| IO.userError "Wrong batch workload or order"
        let t ← digits "ns=" time
        if m == 0 then serial := t :: serial else grouped := t :: grouped
      let ["", label, width, baseRate, batchRate, speed, boundText, ""] :=
          (table[3*k+i]!.splitOn "|").map String.trim | throw <| IO.userError "Malformed worker table"
      unless label.endsWith s!"(workers/{file})" && width == toString b &&
             speed.endsWith "×" && boundText.endsWith "×" do throw <| IO.userError "Wrong worker row"
      let ratio ← duration "" (speed.dropRight 1) 3
      let lower ← duration ">" (boundText.dropRight 1) 3
      let a := serial.mergeSort[2]!
      let z := grouped.mergeSort[2]!
      -- Each displayed rate divides the same number of predictions by
      -- median nanoseconds, rounded to two decimal places.
      for (r, ns) in [(baseRate, a), (batchRate, z)] do
        let rate ← duration "" r 2
        let num := 2 * 100 * 32 * b * 10^9
        unless (2*rate - 1)*ns < num && num < (2*rate+1)*ns do
          throw <| IO.userError "Wrong worker rate"
      Timing.bound s!"Workers {name} B={b}" serial grouped lower 1000 5 2
      unless Work.timingCheck [a] [z] (2*ratio-1) 2000 1 2 &&
             Work.timingCheck [z] [a] 2000 (2*ratio+1) 1 2 &&
             !(Work.timingCheck serial grouped (lower+1) 1000 5 2) do
        throw <| IO.userError "Wrong worker speedup or lower bound"
      IO.println s!"{name}, B={b}, median ratio rounds to {ratio}/1000, all 25 > {lower}/1000"

def paired (file : System.FilePath) : IO Unit := do
  let lines ← IO.FS.lines file
  unless lines.size == 22 do throw <| IO.userError "Incomplete paired reductions"
  for (threads, offset, limit) in [(128,0,123), (256,11,105)] do
    let results := 2 * threads * 257 * 8
    unless lines[offset]! == s!"Paired sums vs separate, {threads} threads, {results} component results EXACT" do
      throw <| IO.userError "Missing paired sum comparison"
    let mut old := []
    let mut new := []
    for j in [:10] do
      let [n, pair, order, fused, "launches=256", us, "EXACT"] :=
          lines[offset+j+1]!.splitOn " " | throw <| IO.userError "Invalid timing or failed parity"
      let m := (j/2 + j%2) % 2
      unless n == s!"threads={threads}" && pair == s!"pair={j/2+1}" &&
             order == s!"order={j%2}" && fused == s!"fused={m}" do
        throw <| IO.userError "Wrong paired workload or order"
      let t ← duration "us=" us 6
      if m == 0 then old := t :: old else new := t :: new
    bound s!"{threads}-thread pair" old new limit 5

def main (args : List String) : IO Unit := do
  let [path] := args | throw <| IO.userError "Expected a measurements directory"
  let dir : System.FilePath := path
  keys (dir / "keys.txt")
  keySamples (dir / "recheck" / "keys.txt")
  qsa (dir / "qsa.txt")
  qsa (dir / "recheck" / "qsa.txt") true
  longDecode dir
  fastVerify dir
  workers (dir / "..")
  paired (dir / "paired.txt")
  inkling (dir / "inkling.txt") 115
  inkling (dir / "recheck" / "inkling.txt") 114
  inkling (dir / "final" / "inkling.txt") 114 (some (dir / ".."))
  vision (dir / "vision.txt")
