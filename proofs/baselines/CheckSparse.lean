import Sparse

/-!
Check the little-endian records produced by qwen4/tests/test_sparse_replay.cpp.
Keep the captured binary32 and BF16 words intact, including both zero signs.
The file contains block IDs. The capture hook checks four-key expansion and
the incomplete tail on device readback. This checker does not see those slots.
-/
namespace SparseReplay

def phases := #["cold", "restored", "accept7", "reject2"]
def layers := 10
def width := 4096
def budget := 512
def firstLen := 2051
def endLen := 2065

def scored (len : Nat) := if len / 4 > budget then len / 4 else 0
def kept (len : Nat) := min (len / 4) budget
def rowSize (len : Nat) := 20 + 4 * (scored len + 2 * kept len + width)
def fileSize := phases.size * layers *
  ((List.range' firstLen (endLen - firstLen)).map rowSize).sum

@[inline] def word16 (data : ByteArray) (p : Nat) :=
  data[p]!.toNat + 256 * data[p+1]!.toNat

def words (data : ByteArray) (p n : Nat) :=
  (Array.range n).map fun i => word16 data (p + 4*i) + 65536 * word16 data (p + 4*i + 2)

def attention (data : ByteArray) (p : Nat) :=
  (Array.range width).map fun i => word16 data (p + 2*i)

structure Row where
  scores : Array Nat
  binary : Array Nat
  radix : Array Nat
  binaryOut : Array Nat
  radixOut : Array Nat
  deriving Inhabited

-- Offsets and sizes depend only on the required record sequence. An
-- altered header cannot change subsequent parsing or skip a comparison.
def readRow (data : ByteArray) (atByte phase len layer : Nat) (tag : String) : IO Row := do
  let n := scored len
  let k := kept len
  unless words data atByte 5 == #[phase, len, layer, n, k] do
    throw <| IO.userError s!"{tag} invalid row header"
  let p := atByte + 20
  let q := p + n*4
  let r := q + k*8
  return { scores := words data p n, binary := words data q k, radix := words data (q + k*4) k,
           binaryOut := attention data r, radixOut := attention data (r + 2*width) }

def members (ids : Array Nat) (n : Nat) (tag : String) : IO (Array Bool) := do
  let mut seen := Array.replicate n false
  for id in ids do
    if id ≥ n || seen[id]! then
      throw <| IO.userError s!"{tag} repeated or out-of-range block {id}"
    seen := seen.set! id true
  return seen

structure Stats where
  rows : Nat := 0
  sparse : Nat := 0
  cutoffTies : Nat := 0
  sets : Nat := 0
  orderOnly : Nat := 0
  changed : Nat := 0
  elements : Nat := 0
  coldScores : Nat := 0
  coldIDs : Nat := 0
  coldOut : Nat := 0

def Stats.report (s : Stats) (side phase : String) : IO Unit := do
  IO.println <| s!"QSA {side} {phase} rows={s.rows} scored={s.sparse} cutoff_ties={s.cutoffTies}" ++
    s!" set_diff={s.sets} order_only={s.orderOnly} bf16_rows={s.changed} bf16_elements={s.elements}" ++
    s!" vs_cold_scores={s.coldScores} vs_cold_ids={s.coldIDs} vs_cold_bf16={s.coldOut}"

-- The CPU sort oracle and the repaired binary search are independent
-- executable definitions in Sparse. The legacy path can reorder blocks
-- or take different cutoff ties, so also compare the full score multiset.
def inspect (r cold : Row) (n : Nat) (after : Bool) (tag : String) (s : Stats) : IO Stats := do
  let a ← members r.binary n s!"{tag} binary"
  let b ← members r.radix n s!"{tag} radix"
  let dense := n ≤ budget
  unless r.scores.all (fun x => x < 0x7f800000 || (after && x == 0x80000000)) do
    throw <| IO.userError s!"{tag} score outside the finite nonnegative domain"
  let raw := fun i => r.scores[i]!
  let key := if after then Sparse.encoded raw else raw
  let oracle := Sparse.reference key n budget
  unless r.radix == oracle.toArray do
    throw <| IO.userError s!"{tag} radix IDs disagree with the ordered CPU oracle"
  if after then
    unless r.binary == (Sparse.repairedBinary raw n budget).toArray && r.binary == r.radix do
      throw <| IO.userError s!"{tag} repaired ordered selection failed"
  else if dense then
    unless r.binary == r.radix do throw <| IO.userError s!"{tag} dense selection failed"
  else
    let chosen := (r.binary.map raw).qsort (· > ·)
    let best := (r.scores.qsort (· > ·)).extract 0 budget
    unless chosen == best do throw <| IO.userError s!"{tag} incorrect legacy top scores"
    -- Complete the observed order to a permutation of all block IDs.
    -- The legacy kernel still has to emit strict hits before cutoff ties.
    let arrivals := r.binary.toList ++ (List.range n).filter (fun i => !a[i]!)
    unless r.binary == (Sparse.legacy raw n budget arrivals arrivals).toArray do
      throw <| IO.userError s!"{tag} impossible legacy emission order"
  let mut tie := false
  if !dense then
    let cutoff := key r.radix[budget-1]!
    let count := (Array.range n).foldl (fun c i => if cutoff ≤ key i then c+1 else c) 0
    tie := count > budget
  let mut changes := 0
  for x in r.binaryOut, y in r.radixOut do
    if x / 128 % 256 == 255 || y / 128 % 256 == 255 then
      throw <| IO.userError s!"{tag} nonfinite BF16 attention"
    if x != y then changes := changes + 1
  -- Match the capture's cold comparisons on the binary path. In a
  -- repaired record both selectors must also agree with each other.
  let scoreDrift := r.scores != cold.scores
  let idDrift := r.binary != cold.binary
  let outDrift := r.binaryOut != cold.binaryOut
  if after && (changes != 0 || scoreDrift || idDrift || outDrift) then
    throw <| IO.userError s!"{tag} repaired BF16 or cold replay mismatch"
  return {
    rows := s.rows + 1
    sparse := s.sparse + (!dense).toNat
    cutoffTies := s.cutoffTies + tie.toNat
    sets := s.sets + (a != b).toNat
    orderOnly := s.orderOnly + (a == b && r.binary != r.radix).toNat
    changed := s.changed + (changes != 0).toNat
    elements := s.elements + changes
    coldScores := s.coldScores + scoreDrift.toNat
    coldIDs := s.coldIDs + idDrift.toNat
    coldOut := s.coldOut + outDrift.toNat }

structure Capture where
  cold : Array Row
  stats : Array Stats

def checkFile (root : System.FilePath) (after : Bool) : IO Capture := do
  let side := if after then "after" else "before"
  let path := root / side / "rows.bin"
  unless (← path.metadata).byteSize.toNat == fileSize do
    throw <| IO.userError s!"{side} expected {fileSize} bytes"
  let data ← IO.FS.readBinFile path
  unless data.size == fileSize do throw <| IO.userError s!"{side} wrong byte count"
  let mut p := 0
  let mut cold := #[]
  let mut stats := #[]
  for name in phases, phase in [:phases.size] do
    let mut s : Stats := {}
    for len in [firstLen:endLen] do
      for fi in [:layers] do
        let layer := 4*fi + 3
        let tag := s!"{side} {name} length {len} layer {layer}"
        let r ← readRow data p phase len layer tag
        if phase == 0 then cold := cold.push r
        let ref := cold[(len - firstLen)*layers + fi]!
        s ← inspect r ref (len/4) after tag s
        p := p + rowSize len
    stats := stats.push s
  unless p == data.size do throw <| IO.userError s!"{side} trailing bytes"
  return ⟨cold, stats⟩

-- All ten dense layers and the first sparse layer precede any feedback
-- from a changed sparse selection. Later rows can have different inputs.
def check (root : System.FilePath) : IO Unit := do
  let old ← checkFile root false
  let new ← checkFile root true
  for i in [:layers+1] do
    let a := old.cold[i]!
    let b := new.cold[i]!
    unless a.scores == b.scores && a.radix == b.radix && a.radixOut == b.radixOut do
      throw <| IO.userError s!"Across builds, cold radix mismatch at length {firstLen+i/layers} layer {4*(i%layers)+3}"
  for (side, cap) in [("before", old), ("after", new)] do
    for name in phases, s in cap.stats do s.report side name
  IO.println "Checked 560 records per build and 11 common cold rows"

end SparseReplay

def main (args : List String) : IO Unit := do
  let [dir] := args | throw <| IO.userError "Expected a sparse capture directory"
  SparseReplay.check dir
