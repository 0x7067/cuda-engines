import Lean
import Adaptive
import Admission
import Algebra
import Arithmetic
import Attention
import AttnRes
import BatchSplit
import Binary32
import Boundary
import Captured
import Cdf
import DensePrefix
import DFlashSample
import DraftState
import FastScores
import Experts
import Fusion
import Gated
import GdnDot
import Glimmer
import GlimmerFour
import GlimmerLookup
import GlimmerRows
import GlimmerSelect
import GdnM1
import FirstChoice
import Generation
import Graph
import Marlin
import MarlinW4
import MarlinW8
import Memory
import Midpoint
import MoeDecode
import NemoPacked
import Online
import Packing
import PageRestore
import PagedSnapshot
import Penalty
import Position
import Quantization
import Qwen4DraftKey
import RadixRank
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
import StrictPair
import Target5120
import TieOrder
import Timing
import Tiles
import TopK
import Trace
import Uniform
import Vision
import WarpRoute
import WordCap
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
      match env.find? decl with
      | some (.axiomInfo _) =>
        -- The compiler emits internal executable specializations such as
        -- List.flatMapTR.go._at.*._spec_*. No theorem may depend on them.
        unless decl.isInternal do throwError "Axiom declared in {mod}: {decl}"
      | some (.thmInfo _) =>
        -- Audit helper declarations too. Count only public statements
        -- in the named proof namespaces, excluding generated recursors.
        let primary := !decl.isInternal &&
          (decl.getPrefix == (if mod == `Qwen4DraftKey then `Draft else mod) ||
           (mod == `WorkerPool && decl.getPrefix == `WorkerPool.AdmissionId))
        for ax in ← collectAxioms decl do
          unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
            throwError "{decl} depends on unexpected axiom {ax}"
        if primary then proved := proved + 1
      | _ => pure ()
    if proved == 0 then throwError "No theorems in {mod}"
    logInfo m!"{mod}: {proved} theorems"
    count := count + proved
  logInfo m!"Checked {count} theorems"
