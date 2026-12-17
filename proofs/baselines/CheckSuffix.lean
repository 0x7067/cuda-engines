import Timing
import Generation

-- Unbound v1.4 at 256K capacity. The Python replay also reconstructs the
-- suffix matches and cooldown from the prompt and generated IDs.
namespace Suffix

def control (rows : Array String) (name : String) : IO (List Nat) := do
  let #[row] := rows.filter (·.startsWith s!"unbound/{name}.decode\t248320\t")
    | throw <| IO.userError "Missing or duplicate Unbound reference"
  let some ids := ((row.splitOn "\t").drop 2).mapM String.toNat?
    | throw <| IO.userError "Invalid reference"
  unless ids.length == 384 && ids.all (· < 248320) do throw <| IO.userError "Invalid shape"
  return ids

def seeded (name : String) (xs ys : List Nat) (a b : Nat) : IO Unit := do
  unless xs == ys && a == b && a == Generation.draws 128 42 do
    throw <| IO.userError "Seeded token or RNG drift"
  let some path ← IO.getEnv "CUDA_TIMING_LEAN" | return
  IO.FS.withFile path .append fun out => do
    out.putStrLn s!"-- Unbound v1.4 suffix {name} sampled IDs and final RNG"
    out.putStrLn s!"example : Generation.Seeded {xs} {ys} 248320 128 42 {a} {b} := Generation.sampled rfl"

def check (dir : System.FilePath) : IO Unit := do
  let refs ← IO.FS.lines (dir / "continuations.tsv")
  let serial ← control refs "serial"
  let source ← control refs "bf16"
  let rows ← IO.FS.lines (dir / "unbound-suffix.txt")
  unless rows.size == 49 && rows[48]! == "suffix_parity EXACT" do
    throw <| IO.userError "Incomplete suffix replay"
  let mut times : Array (List Nat) := #[[], []]
  let mut outputs : Array (List (List Nat)) := #[[], []]
  let mut sampled : Array (List Nat × Nat) := #[]
  for pass in [:8] do
    for order in [:2] do
      let mode := if pass == 7 then order else (pass+order)%2
      let mut total := 0
      let mut allIds := []
      for name in #["chat", "code", "math"], i in [:3] do
        let row := rows[6*pass+3*order+i]!
        let "suffix_trial" :: p :: o :: m :: n :: duration :: state :: count :: rest :=
          row.splitOn " " | throw <| IO.userError "Malformed suffix trial"
        let some ns := duration.toNat? | throw <| IO.userError "Malformed time"
        let some rng := state.toNat? | throw <| IO.userError "Malformed RNG"
        let some k := count.toNat? | throw <| IO.userError "Malformed event count"
        let some ids := (rest.drop k).mapM String.toNat? | throw <| IO.userError "Malformed IDs"
        unless p == toString pass && o == toString order && m == toString mode && n == name &&
            ns > 1 && ids.length == 128 && ids.all (· < 248320) &&
            (mode == 1 || k == 0) && (pass == 7 || rng == 42) do
          throw <| IO.userError "Wrong suffix configuration or shape"
        if pass == 7 then
          if mode == 0 then sampled := sampled.push (ids, rng)
          else seeded name sampled[i]!.1 ids sampled[i]!.2 rng
        total := total + ns
        allIds := allIds ++ ids
      if pass < 7 && allIds != serial then throw <| IO.userError "Greedy drift"
      if 1 ≤ pass && pass ≤ 6 then
        times := times.modify mode (total :: ·)
        outputs := outputs.modify mode (allIds :: ·)
  -- Six trials of three truncated durations. Widen by one ns each,
  -- expressed in the half-nanosecond units of Work.timingCheck.
  let x := times[0]!
  let y := times[1]!
  let label := "Unbound v1.4 K8V5 suffix"
  Timing.compare label x y 977 1000 6 6 ⟨serial, outputs[0]!, outputs[1]!, 248320, 384, 1⟩ (some source)
  Timing.bound (label ++ " inverse") y x 1000 988 6 6
  unless Trace.matchCount serial source == 330 && !Work.timingCheck x y 978 1000 6 6 &&
      !Work.timingCheck y x 1000 987 6 6 do throw <| IO.userError "Unexpected source or bounds"
  IO.println "Checked 6144 Unbound IDs, 3 seeded suffix pairs and all 36 greedy timing ratios"

end Suffix

def main (args : List String) : IO Unit := do
  let [dir] := args | throw <| IO.userError "Expected baseline directory"
  Suffix.check dir
