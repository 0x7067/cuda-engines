import Marlin

-- Emit addresses in the same units as the codes, including both outer
-- tile dimensions. The C++ test fills distinct coordinates independently.
def main : IO Unit := do
  for n in [:32] do
    for k in [:256] do
      IO.println s!"{Marlin.index4 256 n k} {Marlin.index8 256 n k}"
    for g in [:2] do
      IO.println (Marlin.scaleIndex 256 n g)
