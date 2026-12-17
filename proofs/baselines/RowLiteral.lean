import Lean

-- Input to the elaborators. A balanced tree avoids copying the entire
-- preceding prefix when adding a new byte to a million-byte literal.
-- The independent executable checker uses four single-byte lookups per
-- score and does not use this representation.
partial def rowLiteral (data : ByteArray) (start len : Nat) : Nat := Id.run do
  if len ≤ 64 then
    let mut n := 0
    for i in [:len] do
      n := (n <<< 8) + data[start + len - 1 - i]!.toNat
    return n
  let k := len / 2
  return rowLiteral data start k + (rowLiteral data (start+k) (len-k) <<< (8*k))
