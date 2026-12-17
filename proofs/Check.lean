import Lean
import Admission
import Algebra
import Arithmetic
import Attention
import BatchSplit
import Binary32
import Boundary
import Cdf
import DFlashSample
import DraftState
import Experts
import Fusion
import Gated
import Graph
import Marlin
import Memory
import Midpoint
import Online
import Packing
import PageRestore
import PagedSnapshot
import Penalty
import Position
import Quantization
import Qwen4DraftKey
import Rates
import Reduction
import Reference
import Replay
import Retirement
import Rollback
import Routing
import Sampling
import Selection
import Sparse
import Speculative
import Target5120
import TieOrder
import Tiles
import TopK
import Trace
import Uniform
import Vision
import Work
import WorkerPool
import WY

open Lean

-- Audit each module, including dependencies hidden behind helper lemmas.
-- Reject native reduction, sorry and additional axioms.
set_option maxHeartbeats 8000000 in
run_cmd do
  let env ← getEnv
  let root : System.FilePath := "."
  let mut count := 0
  for file in (← root.readDir).toList.mergeSort (fun a b => a.fileName ≤ b.fileName) do
    if file.path.extension != some "lean" || file.fileName == "Check.lean" then continue
    let mod := (file.path.fileStem.getD "").toName
    let some idx := env.getModuleIdx? mod | throwError "Missing proof module {mod}"
    let mut proved := 0
    for decl in env.header.moduleData[idx]!.constNames do
      if decl.isInternal then continue
      match env.find? decl with
      | some (.axiomInfo _) => throwError "Axiom declared in {mod}: {decl}"
      | some (.thmInfo _) =>
        let primary := decl.getPrefix == (if mod == `Qwen4DraftKey then `Draft else mod)
        for ax in ← collectAxioms decl do
          unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
            throwError "{decl} depends on unexpected axiom {ax}"
        if primary then proved := proved + 1
      | _ => pure ()
    if proved == 0 then throwError "No theorems in {mod}"
    logInfo m!"{mod}: {proved} theorems"
    count := count + proved
  logInfo m!"Checked {count} theorems"
