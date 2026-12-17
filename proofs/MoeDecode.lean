import Reference

/-!
Qwen4 fixed 2048 × 512, eight routed experts. A router ID is required
to name a real expert. The invalid-row sentinel 256 is outside this domain.

The coefficient certificate interprets finite BF16 words by exact widening
to binary32. It assumes round-to-nearest subtraction (positive zero on exact
cancellation). The schedule treats the original ordered dots, scales, BF16
rounds and final mix as arbitrary deterministic functions. This models the
CUDA source, not the compiler or hardware timings.
-/
namespace MoeDecode

-- Pair i carries nibbles i and i+4 after the (word >> 4*i) mask.
-- The first four results use the low half, the next four the high half.
def nibble (word i : Nat) : Fin 16 := ⟨word / 16^i % 16, by omega⟩
def fromPair (word i : Nat) : Fin 16 :=
  ⟨word / 16^(i%4) / 65536^(i/4) % 16, by omega⟩

theorem nibble_order (word : Nat) (i : Fin 8) :
    fromPair word i = nibble word i := by
  have h : ∀ j : Fin 8, 16^(j.val%4) * 65536^(j.val/4) = 16^j.val := by decide
  apply Fin.ext
  simp only [fromPair, nibble, Nat.div_div_eq_div_mul, h i]

-- The exact BF16 encodings of -8 through +7, including positive zero.
def centered (q : Fin 16) : Nat :=
  [0xc100,0xc0e0,0xc0c0,0xc0a0,0xc080,0xc040,0xc000,0xbf80,
   0x0000,0x3f80,0x4000,0x4040,0x4080,0x40a0,0x40c0,0x40e0][q.val]'q.isLt

def widen (b : Nat) := b * 65536

-- Both subtraction orders have exactly representable results. All scores
-- are in units of 2^-149, including the binary32 encoding of 136.
set_option maxRecDepth 8192 in
theorem exact_coefficients : ∀ q : Fin 16,
    let x := widen (0x4300 + q.val)
    let y := widen (centered q)
    Reference.expField x < 255 ∧ Reference.expField y < 255 ∧
    centered q < 65536 ∧ (q.val = 8 → centered q = 0) ∧
    Reference.units x = (128 + (q.val : Int)) * 2^149 ∧
    Reference.units x - Reference.units 0x43080000 = Reference.units y ∧
    Reference.units y = ((q.val : Int) - 8) * 2^149 := by decide

-- Keeping the entire operand vector identical works even when dot8 is
-- sensitive to rounding at every multiply and add.
theorem same_dot {A : Type} (dot8 : (Fin 8 → Int) → A) (word : Nat) :
    dot8 (fun i => Reference.units (widen (centered (fromPair word i)))) =
    dot8 (fun i => Reference.units (widen (0x4300 + (nibble word i).val)) -
                   Reference.units 0x43080000) := by
  apply congrArg dot8
  funext i
  rw [nibble_order]
  exact (exact_coefficients (nibble word i)).2.2.2.2.2.1.symm

-- The gate/up loop assigns 32 coefficients per lane per pass. For each
-- hidden coordinate, choose its unique lane, pass and 32-wide offset.
theorem gate_slice (d : Fin 2048) :
    let idx := d.val / 32
    let lane := idx % 32
    let pass := idx / 32
    pass < 2 ∧ lane + 32 * pass = idx ∧ idx < 64 ∧
    idx / 4 = d.val / 128 ∧ idx * 32 + d.val % 32 = d.val ∧
    (∀ (p : Fin 2) (l offset : Fin 32), (l.val + 32*p.val) * 32 + offset.val = d.val →
      l.val = lane ∧ p.val = pass ∧ offset.val = d.val % 32) := by
  dsimp
  refine ⟨by omega, by omega, by omega, by omega, by omega, ?_⟩
  intro p l offset eq
  omega

-- Swift's four-channel CTA runs two passes with the same 320 threads.
-- Routed slots use the leader of a half warp, shared slots a full warp.
def writes (k row t pass : Nat) : Prop :=
  t < 320 ∧ pass < 2 ∧
  ((t / 32 < 8 ∧ t % 16 = 0 ∧ k = t / 32 ∧ row = (t / 16) % 2 + 2 * pass) ∨
   (8 ≤ t / 32 ∧ t % 32 = 0 ∧ k = 8 ∧ row = t / 32 - 8 + 2 * pass))

theorem one_writer (k : Fin 9) (row : Fin 4) :
    let t := if k.val < 8 then 32*k.val + 16*(row.val%2) else 256 + 32*(row.val%2)
    let p := row.val/2
    writes k row t p ∧ ∀ t' p', writes k row t' p' → t' = t ∧ p' = p := by
  dsimp [writes]
  split <;> constructor <;> intros <;> omega

-- One old two-channel CTA for each pass of the four-channel CTA.
def narrow (block row : Nat) := (2 * block + row / 2) * 2 + row % 2
def wide (block row : Nat) := 4 * block + row

theorem channel (b : Fin 512) (r : Fin 4) :
    2 * b.val + r.val / 2 < 1024 ∧ wide b r < 2048 ∧ wide b r = narrow b r := by
  unfold wide narrow
  omega

theorem covers_once (n : Fin 2048) :
    n.val / 4 < 512 ∧ wide (n.val / 4) (n.val % 4) = n.val ∧
    (∀ b : Nat, ∀ r : Fin 4, wide b r = n.val → b = n.val / 4 ∧ r.val = n.val % 4) := by
  unfold wide
  refine ⟨by omega, by omega, ?_⟩
  intro b r eq
  omega

theorem packed_bounds (b : Fin 512) (r : Fin 4) (e : Fin 256) (lane : Fin 16) :
    let off := 2048 * e.val + wide b r
    off * 16 + lane.val < 256 * 2048 * 16 ∧
    off * 4 + lane.val / 4 < 256 * 2048 * 4 ∧ lane.val * 4 + 3 < 512 / 8 := by
  have := (channel b r).2.1
  dsimp
  omega

-- The rank selects the activation slice. The packed weight and scale row
-- both use 2048*expert + channel. mix can include all original rounding.
theorem same_output {A B : Type} (b : Fin 512) (r : Fin 4) (ids : Fin 8 → Fin 256)
    (routed : Fin 8 → Nat → A) (shared : Nat → A) (mix : (Fin 8 → A) → A → B) :
    mix (fun k => routed k (2048 * (ids k).val + wide b r)) (shared (wide b r)) =
    mix (fun k => routed k (2048 * (ids k).val + narrow b r)) (shared (narrow b r)) := by
  rw [(channel b r).2.2]

end MoeDecode
