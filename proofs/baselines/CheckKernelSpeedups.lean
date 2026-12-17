import Timing

/-!
Reconstruct the exact schedules of the microbenchmarks. Each source row
already reports an average per call, except AttnRes and W4 Marlin which
report a whole graph. Treat a printed microsecond as 10^6 integer units.
The bounds cover only the readings, widened by half a final decimal place.
-/
namespace KernelSpeedups

abbrev Capture := StateT (List String) IO
abbrev Samples := List Nat × List Nat

def read {A : Type} (dir : System.FilePath) (file : String) (parse : Capture A) : IO A := do
  let (result, rest) ← parse.run (← IO.FS.lines (dir / file)).toList
  unless rest.isEmpty do throw <| IO.userError s!"Unexpected rows in {file}"
  return result

def row : Capture String := do
  let s :: rest ← get | throw <| IO.userError "Truncated kernel capture"
  set rest
  return s

def expect (text : String) : Capture Unit := do
  unless (← row) == text do throw <| IO.userError s!"Expected {text}"

def fixed (x : Nat) := s!"{x/1000000}." ++ (toString (1000000 + x%1000000)).drop 1

def sample (start stop : String) : Capture Nat := do
  let line ← row
  let [whole, frac] := ((line.drop start.length).dropRight stop.length).splitOn "."
    | throw <| IO.userError s!"Missing decimal point in {line}"
  let some x := whole.toNat? | throw <| IO.userError line
  let some y := frac.toNat? | throw <| IO.userError line
  let value := x*1000000 + y
  unless value > 0 && line == start ++ fixed value ++ stop do
    throw <| IO.userError s!"Mismatched kernel workload, parity or precision in {line}"
  return value

-- Inkling prints one-based pair numbers and runs the baseline first.
-- GDN (Qwen3.8) and QSA omit warmup pair zero and run the candidate first.
def trials (shape : String) (pairs calls : Nat) (field := "tuned") (first := 0)
    (exact := false) : Capture Samples := do
  let ink := field == "warp" || field == "cached"
  let unit := if ink then "launches" else "calls"
  let mut runs := #[[], []]
  for p in [:pairs] do
    let number := if ink then p+1 else p+first
    for order in [:2] do
      let side := (p + first + order) % 2
      let start := s!"{shape} pair={number} order={order} {field}={side} {unit}={calls} us="
      let time ← sample start (if exact then " EXACT" else "")
      runs := runs.set! side (time :: runs[side]!)
  return (runs[0]!.reverse, runs[1]!.reverse)

def compare (name : String) (runs : Samples) : IO Unit := do
  let (a,b) := runs
  let (lo, hi) ← Timing.extrema a b 1
  Timing.bound name a b lo 1000 a.length 1
  Timing.bound (name ++ " inverse") b a 1000 hi a.length 1
  if lo < 1000 then
    IO.println s!"{name} all ratios in ({lo}/1000, {hi}/1000), no strict improvement"

-- Binary search is a CPU-checked control in both files. Compare only
-- radix=1 across the two executables, with the same rows and context.
def radix : Capture (List (String × List Nat)) := do
  let mut groups := []
  for rows in [1,512] do
    for ctx in [2563,4096,16384,65536,262144] do
      let shape := s!"rows={rows} ctx={ctx}"
      let (control, times) ← trials ("qsa " ++ shape) 5 (if rows == 1 then 50 else 5) "radix" 1 true
      let median := fun xs => fixed (Timing.twiceMedian xs / 2)
      expect s!"{shape} median us binary={median control} radix={median times} CPU exact"
      groups := (shape, times) :: groups
  return groups.reverse

def check (dir : System.FilePath) : IO Unit := do
  read dir "inkling_route.txt" do
    for t in [1,8,512] do
      expect s!"Inkling route T={t} direct + graph IDs and FP32 weight bits EXACT"
      compare s!"Inkling route T={t}" (← trials s!"T={t}" 6 256 "warp" 0 true)
  read dir "attn_res.txt" do
    expect "Inkling AttnRes T=2 H=513 raw FP32 and normalized BF16 EXACT"
    for t in [1,8,512] do
      expect s!"Inkling AttnRes T={t} H=2304 raw FP32 and normalized BF16 EXACT"
      compare s!"Inkling AttnRes T={t}" (← trials s!"T={t}" 6 119 "cached")
  read dir "gdn.txt" do
    for (n,warp,compact) in [(1,0,0),(2,1,1),(5,1,1),(8,1,1),(4,0,1),(5,0,1),
                               (6,0,1),(2,0,0),(8,0,0)] do
      let shape := s!"gdn rows={n} old_warp={warp} compact={compact}"
      compare ("Qwen3.8 " ++ shape) (← trials shape 10 48 "tuned" 1 true)
  for (file, label) in [("marlin_w4.txt","pilot"),("w4expanded.log","final")] do
    read dir file do
      expect "Marlin W4 inputs 1..8, 5 projections, split FP32 and final BF16, 11 fallbacks EXACT"
      for n in [1,5,8] do
        let shape := s!"marlin_w4 rows={n}"
        compare s!"Qwen3.8 {label} {shape}" (← trials shape 10 256)
  read dir "marlin_w8.txt" do
    for (m,n) in [(1,81920),(1,34816),(5,81920),(5,34816),(8,81920),(8,34816),(1,40960)] do
      let shape := s!"marlin_w8 M={m} N={n} K=5120"
      compare ("Qwen3.8 " ++ shape) (← trials shape 10 4)
    expect "W8 Marlin staging, tails and split fallback M=1..8 EXACT"
  read dir "qwen4_route.txt" do
    for k in [1,4,8,16,31,32,33,65,256] do
      expect s!"router k={k} rows=1024 eager + 2 changed-input graph replays IDs and FP32 weights EXACT"
    for n in [1,8] do
      let shape := s!"router rows={n}"
      compare ("Qwen4 " ++ shape) (← trials shape 10 128)
  read dir "gdn_m1.txt" do
    for (k,v) in [(16,32),(1,1),(1,32),(2,6),(4,4)] do
      expect s!"GDN M1 K={k} V={v} eager and 7 graph replays, FP32 state and BF16 output EXACT"
    for mode in ["sweep","reuse"] do
      let shape := s!"gdn_m1 mode={mode}"
      compare ("Qwen4 " ++ shape) (← trials shape 10 1200)
      expect s!"GDN M1 {mode} graph warm-up and final state and outputs EXACT"
  read dir "moe.txt" do
    for n in [1,2,4,8] do
      for b in [4,8] do
        expect s!"MoE shared W{b} rows={n} frames=16 activation, gate and output bits EXACT"
        let shape := s!"moe shared={b} rows={n}"
        compare ("Qwen4 " ++ shape) (← trials shape 16 16)
  let old ← read dir "radix_before.txt" radix
  let new ← read dir "radix_after.txt" radix
  for (shape,a) in old, (shape',b) in new do
    unless shape == shape' do throw <| IO.userError "Mismatched radix inputs"
    compare ("Qwen4 radix " ++ shape) (a,b)

end KernelSpeedups

def main (args : List String) : IO Unit := do
  let [dir] := args | throw <| IO.userError "Expected baseline directory"
  KernelSpeedups.check (System.FilePath.mk dir / "speedups" / "kernels")
