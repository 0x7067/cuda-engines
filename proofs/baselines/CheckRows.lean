import FastScores

-- Stream one row per input. A single Swift capture can exceed a GiB.
-- Paired checks compare the very bytes passed to Trace.check.
structure Capture where
  name : String
  width : Nat
  ids : List String
  file : IO.FS.Handle

-- Each line contains a relative path, vocabulary width and one proposed
-- winner per row. Fail on a partial file, a nonfinite score or a bad pick.
def openCapture (root : System.FilePath) (line : String) (longQsa := false)
    (dispatch := false) : IO Capture := do
  let name :: rawWidth :: ids := line.splitOn "\t"
    | throw <| IO.userError "Invalid index"
  let some width := rawWidth.toNat?
    | throw <| IO.userError "Invalid width"
  let ink := name.startsWith "inkling/"
  let panel := name.endsWith ".panel"
  let pre := name.endsWith ".prefix"
  let greedy := !ink && name.endsWith ".greedy"
  let first := name.endsWith ".first"
  let decode := name.endsWith ".decode"
  let decodeRows := if ink then 167 else if name.startsWith "swift/" then 1152 else 384
  let preRows := if dispatch || ink || name.startsWith "qwen/" then 4 else 1
  unless (pre || panel || greedy || first || decode || (!ink && name.endsWith ".f32")) &&
         width == (if ink then 200058 else 248320) &&
         ids.length == (if longQsa then 65 else if first then 2 else if pre then preRows else if panel then 128
           else if greedy then 256 else if decode then decodeRows else 127) do
    throw <| IO.userError s!"Invalid dimensions for {name}"
  let path := root / name
  unless (← path.metadata).byteSize.toNat == ids.length * 4 * width do
    throw <| IO.userError s!"Wrong size for {path}"
  return ⟨name, width, ids, ← IO.FS.Handle.mk path .read⟩

def Capture.read (c : Capture) (i : Nat) : IO ByteArray := do
  let row ← c.file.read (4 * c.width).toUSize
  unless row.size == 4 * c.width do throw <| IO.userError s!"Short row {i} in {c.name}"
  return row

def Capture.next (c : Capture) (i : Nat) (rawId : String) : IO ByteArray := do
  let some id := rawId.toNat?
    | throw <| IO.userError s!"Invalid ID at {c.name} row {i}"
  let row ← c.read i
  -- FastScores.check_eq covers malformed dimensions and every word pattern.
  unless FastScores.check row c.width id do
    throw <| IO.userError s!"Rejected {c.name} row {i}, ID {id}"
  if c.name == "pi-prefill-1-0.first" then
    -- Units are 2^-149. The split and full prompt passes each win by
    -- exactly 1/8, with the two IDs reversing roles.
    let (best, second, eighths) := if i == 0 then (198, 271, 198) else (271, 198, 194)
    unless Trace.strict row c.width best second &&
        Trace.score row best == (eighths : Int) * 2^146 &&
        Trace.score row second == (eighths - 1) * 2^146 do
      throw <| IO.userError "Wrong Pi JSON winners or margins"
  return row

def Capture.finish (c : Capture) : IO Unit := do
  unless (← c.file.read 1).size == 0 do throw <| IO.userError s!"Extra data in {c.name}"
  IO.println s!"{c.name} checked {c.ids.length} rows"

def checkLine (root : System.FilePath) (line : String) (dispatch := false) : IO Nat := do
  let c ← openCapture root line (dispatch := dispatch)
  for raw in c.ids, i in [:c.ids.length] do discard <| c.next i raw
  c.finish
  return c.ids.length

def checkBoth (a b : Capture) (winners bytes : Bool) : IO Unit := do
  unless a.width == b.width && a.ids.length == b.ids.length do
    throw <| IO.userError "Incompatible score captures"
  if winners && a.ids != b.ids then
    throw <| IO.userError s!"Different winners in {a.name} and {b.name}"
  for left in a.ids, right in b.ids, i in [:a.ids.length] do
    let x ← a.next i left
    -- Trace.paired_check permits one argmax scan only when the proposed
    -- winners match and the complete byte comparison is mandatory.
    let y ← if bytes && winners then b.read i else b.next i right
    if bytes && !FastScores.sameBytes x y then
      throw <| IO.userError s!"Different bytes in {a.name} and {b.name} row {i}"
  a.finish
  b.finish

-- A single-mode candidate still validates the other mode's predictions.
-- The archived Qwen4 comparisons require byte parity in both modes.
def compareRows (root : System.FilePath) (lines : Array String)
    (engine mode stage parity : String) : IO Unit := do
  let q4 := engine == "qwen4"
  let both := q4 && mode == "both" && stage == "prefill" && parity == "bytes"
  unless (both || (q4 && (mode == "bf16" || mode == "wht4")) ||
          (engine == "qwen" && mode == "bf16") ||
          (engine == "inkling" && (mode == "wht4-swa-bf16" || mode == "fp8"))) &&
         (stage == "prefill" || stage == "decode") && (parity == "bytes" || parity == "top1") do
    throw <| IO.userError "Invalid candidate contract"
  let base := if q4 then 8 else 2
  let prefixes := lines.size == base + (if both then 4 else 2)
  unless prefixes || (stage == "decode" && lines.size == base) do
    throw <| IO.userError "Wrong number of captures"
  let read := fun (path : String) => do
    let [line] := lines.toList.filter (·.startsWith (path ++ "\t"))
      | throw <| IO.userError s!"Missing or duplicate capture {path}"
    openCapture root line
  let modes := if q4 then ["bf16", "wht4"] else [mode]
  for m in modes do
    let selected := both || m == mode
    let mut checked := 0
    let name := fun side => if q4 then s!"{side}/{m}" else s!"{engine}/{side}"
    let suffixes := if q4 then [".f32", ".panel"] else [".panel"]
    for ext in suffixes ++ (if prefixes && selected then [".prefix"] else []) do
      let a ← read (name "before" ++ ext)
      let b ← read (name "after" ++ ext)
      checkBoth a b selected (selected && parity == "bytes")
      checked := checked + a.ids.length
    if selected then IO.println s!"Verified {checked} paired rows under {engine} {m} {parity}"

def readNat (s : String) : IO Nat := do
  let some n := s.toNat? | throw <| IO.userError "Expected a natural number"
  return n

-- Each portable file contains two entire rows, reference first. The
-- sidecar has the best and second-best token ID for each. No tolerance.
def disagreements (root : System.FilePath) (index : String) : IO Unit := do
  let lines ← IO.FS.lines index
  if lines.isEmpty then throw <| IO.userError "Empty witness list"
  for line in lines do
    let [name, _, src, dst, pos, size, a, b, c, d] := line.splitOn "\t"
      | throw <| IO.userError "Invalid witness"
    let width ← readNat size
    let data ← IO.FS.readBinFile (root / name)
    let x ← readNat a
    let y ← readNat c
    unless (width == 248320 || width == 200058) && data.size == 8 * width && x != y &&
        Trace.strict (data.extract 0 (4 * width)) width x (← readNat b) &&
        Trace.strict (data.extract (4 * width) data.size) width y (← readNat d) do
      throw <| IO.userError s!"Rejected strict disagreement {name}"
    IO.println s!"{src} vs {dst} row {pos} strict winners {x} / {y}"
  IO.println s!"Verified {lines.size} strict disagreements"

-- Read the IDs directly from each timing run, not a separate winner file.
-- Row zero is the final prefill prediction, excluded from decode timing.
def longQsa (root : System.FilePath) (log : String) : IO Unit := do
  let lines ← IO.FS.lines log
  unless lines.size == 24 do throw <| IO.userError "Expected two QSA decode captures"
  for n in [4096, 16384], i in [:2] do
    let read := fun (mode : String) (index : Nat) => do
      let "qsa_ids" :: flag :: ids := lines[i*12+index]!.splitOn " "
        | throw <| IO.userError "Missing QSA continuation"
      unless flag == s!"radix={index}" do throw <| IO.userError "Wrong QSA selector"
      openCapture root (String.intercalate "\t" ([s!"{n}/{mode}.f32", "248320"] ++ ids)) true
    checkBoth (← read "binary" 0) (← read "radix" 1) true true
    IO.println s!"Verified {n}-token QSA prompt, 65 identical full score rows and all 130 winners"

-- test_sparse_verifier writes 11 cold BF16 rows, then 11 sampled i32
-- choices and a u64 RNG state, in that order for each of the five modes.
private def sampleRecord (data : ByteArray) (pos : Nat) : String :=
  let tail := data.extract pos (pos+52)
  let ids := (List.range 11).map fun i => toString (Reference.word tail i)
  let rng := Reference.word tail 11 + 2^32 * Reference.word tail 12
  s!"{String.intercalate "," ids}\t{rng}"

private def boundary (root dir : System.FilePath) : IO Unit := do
  let width := 248320
  let stride := 2 * width
  let block := 11 * stride + 52
  let greedy ← IO.FS.lines (dir / "sparse" / "verifier.txt")
  let samples ← IO.FS.lines (dir / "speedups" / "boundary.tsv")
  unless samples.size == 10 do throw <| IO.userError "Expected ten sparse controls"
  for pack in ["unbound", "dense8"] do
    let a ← IO.FS.readBinFile (root / pack / "before.bin")
    let b ← IO.FS.readBinFile (root / pack / "after.bin")
    unless a.size == 5 * block && FastScores.sameBytes a b do
      throw <| IO.userError s!"Wrong size or changed sparse trace for {pack}"
    for mode in ["k8v5", "bf16", "int8", "wht4", "k8v4"], i in [:5] do
      let #[line] := greedy.filter (·.startsWith s!"pack={pack} sparse_verifier kv={mode} ")
        | throw <| IO.userError "Missing or duplicate sparse verifier result"
      let [_, result] := line.splitOn " greedy=" | throw <| IO.userError "Missing greedy IDs"
      let [raw, "EXACT"] := result.splitOn " " | throw <| IO.userError "Sparse verifier mismatch"
      let ids := raw.splitOn ","
      let stop := i * block + 11 * stride
      let record := s!"{pack}\t{mode}\t{sampleRecord a stop}\t{sampleRecord b stop}"
      unless ids.length == 11 && samples.contains record do
        throw <| IO.userError s!"Sparse IDs or RNG drift for {pack} {mode}"
      for text in ids, j in [:11] do
        let some id := text.toNat? | throw <| IO.userError "Bad sparse ID"
        let start := i * block + j * stride
        -- BF16 occupies the high two bytes of little-endian binary32.
        let mut row := ByteArray.emptyWithCapacity (4 * width)
        for k in [:width] do
          let p := start + 2*k
          row := (((row.push 0).push 0).push a[p]!).push a[p+1]!
        unless FastScores.check row width id do
          throw <| IO.userError s!"Wrong sparse winner {pack} {mode} row {j}"
    IO.println s!"Verified {pack} at the sparse boundary, 55 identical BF16 rows, choices and RNG"

def main (args : List String) : IO Unit := do
  if let [root, dir, "--boundary"] := args then return ← boundary root dir
  if let [root, log, "--long"] := args then return ← longQsa root log
  if let [root, index, "--serial-pair"] := args then
    let dir : System.FilePath := root
    let lines ← IO.FS.lines index
    let mut count := 0
    for path in ["inkling/serial.decode", "unbound/serial.decode", "pi/serial.greedy", "terminal/serial.greedy"] do
      let #[line] := lines.filter (·.startsWith (path ++ "\t"))
        | throw <| IO.userError s!"Missing or duplicate serial capture {path}"
      let before ← openCapture (dir / "before") line
      checkBoth before (← openCapture (dir / "after") line) true true
      count := count + before.ids.length
    IO.println s!"Verified {count} paired serial generation rows"
    return
  if let [root, index, "--dispatch"] := args then
    -- The control driver names its files after the dispatch mask,
    -- without the engine folder used by the revision observer.
    let #[pre, panel] := (← IO.FS.lines index)
      | throw <| IO.userError "Missing dispatch scores"
    unless pre.startsWith "0.prefix\t" && panel.startsWith "0.panel\t" do
      throw <| IO.userError "Unexpected dispatch control"
    for line in [pre, panel] do
      discard <| checkLine root line (dispatch := true)
    IO.println "Verified 132 Qwen3.8 dispatch argmax decisions"
    return
  if let [root, index, "--paired"] := args then
    let lines ← IO.FS.lines index
    unless lines.size == 16 do throw <| IO.userError "Missing paired sum captures"
    for order in ["paired", "paired-reverse"] do
      for (engine, mode) in [("qwen", "bf16"), ("inkling", "wht4-swa-bf16")] do
        let subset := lines.filter (·.startsWith s!"{order}/{engine}/")
        compareRows ((root : System.FilePath) / order)
          (subset.map (·.drop (order.length+1))) engine mode "prefill" "bytes"
    return
  if let [root, index, "--candidate", engine, mode, stage, parity] := args then
    return ← compareRows root (← IO.FS.lines index) engine mode stage parity
  if let [root, index, "--strict"] := args then return ← disagreements root index
  let [root, index] := args
    | throw <| IO.userError "Expected a logit root and an index"
  let mut count := 0
  for line in ← IO.FS.lines index do
    count := count + (← checkLine root line)
  if count == 0 then throw <| IO.userError "Empty index"
  IO.println s!"Verified {count} full-vocabulary argmax decisions"
