import Cdf

/-!
Qwen3.8 qwen/src/dflash2.cu. Acceptance uses strict comparison after
widening each operand. The candidate and residual loops use last-match
lookup. For selection we take the stored probabilities and the cumulative
comparison results as inputs, including any rounding in normalization
and addition. No assumption about a random law or exact softmax.
-/
namespace DFlashSample
open Reference Binary32
set_option maxRecDepth 16384
set_option exponentiation.threshold 2048

-- Binary64 values in units of 2^-1074. The first case is zero or a
-- subnormal. In the second case e is the biased exponent, m includes
-- the leading one, and either sign is allowed.
def fits64 (x : Int) :=
  x.natAbs < 2^52 ∨ ∃ e m : Nat, 1 ≤ e ∧ e ≤ 2046 ∧
    2^52 ≤ m ∧ m < 2^53 ∧ x.natAbs = m * 2^(e-1)

-- No midpoint convention is needed when an exact value exists.
def nearest64 (x z : Int) :=
  fits64 z ∧ ∀ v, fits64 v → (z-x).natAbs ≤ (v-x).natAbs

theorem exact64 {x z : Int} (fit : fits64 x) : nearest64 x z ↔ z = x := by
  constructor
  · intro round
    have := round.2 x fit
    omega
  · rintro rfl
    exact ⟨fit, fun _ _ => by simp⟩

theorem split32 {w : Nat} (h : finite w) :
    ∃ m s : Nat, m < 2^24 ∧ s ≤ 253 ∧ (units w).natAbs = m * 2^s := by
  have := h.2
  refine ⟨if expField w = 0 then w%8388608 else 8388608 + w%8388608, expField w-1,
    by split <;> omega, by omega, ?_⟩
  by_cases z : expField w = 0 <;> by_cases pos : w < 2147483648 <;>
    simp only [units, z, pos, if_false, if_true, Nat.shiftLeft_eq, Int.natAbs_neg,
      Int.natAbs_ofNat, Nat.zero_sub, Nat.pow_zero, Nat.mul_one]

-- Normalize at most 48 significant bits. The interval covers the
-- smallest product of subnormals through the largest finite product.
theorem normalize64 {x : Int} {m s : Nat} (mant : m < 2^48)
    (lo : 776 ≤ s) (hi : s ≤ 1282) (mag : x.natAbs = m * 2^s) : fits64 x := by
  by_cases zero : m = 0
  · left; rw [mag, zero, Nat.zero_mul]; decide
  let k := m.log2
  have small : k < 48 := (Nat.log2_lt zero).mpr mant
  have lower := Nat.mul_le_mul_right (2^(52-k)) (Nat.log2_self_le zero)
  have upper := (Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2) (n := 52-k))).mpr
    (Nat.lt_log2_self (n := m))
  rw [← Nat.pow_add, show m.log2 + (52-k) = 52 by omega] at lower
  rw [← Nat.pow_add, show m.log2 + 1 + (52-k) = 53 by omega] at upper
  refine Or.inr ⟨s+k-51, m*2^(52-k), by omega, by omega, lower, upper, ?_⟩
  rw [mag, Nat.mul_assoc, ← Nat.pow_add, show 52-k + (s+k-51-1) = s by omega]

-- A binary32 operand uses 2^-149 units. Expressing it in binary64
-- units shifts by 1074 - 149 = 925. A product shifts by 1074 - 298 = 776.
theorem cast64 {w : Nat} (h : finite w) : fits64 (units w * 2^925) := by
  obtain ⟨m, s, hm, hs, mag⟩ := split32 h
  apply normalize64 (m := m) (s := s+925) (by omega) (by omega) (by omega)
  rw [Int.natAbs_mul, mag, show (2^925 : Int).natAbs = 2^925 by decide,
    Nat.mul_assoc, Nat.pow_add]

theorem product64 {u q : Nat} (hu : finite u) (hq : finite q) :
    fits64 (units u * units q * 2^776) := by
  obtain ⟨a, s, ha, hs, xa⟩ := split32 hu
  obtain ⟨b, t, hb, ht, xb⟩ := split32 hq
  have ab := Nat.mul_lt_mul_of_lt_of_lt ha hb
  change a * b < 2^48 at ab
  apply normalize64 (s := s+t+776) ab (by omega) (by omega)
  rw [Int.natAbs_mul, Int.natAbs_mul, xa, xb, show (2^776 : Int).natAbs = 2^776 by decide,
    Nat.pow_add, Nat.pow_add, ← Nat.mul_assoc (a * 2^s), Nat.mul_right_comm a _ b,
    Nat.mul_assoc (a*b), Nat.mul_assoc (a*b)]

-- The scale change in the product is exact, even for the smallest
-- nonzero inputs. Thus no discarded remainder enters the comparison.
theorem rescale (a b : Int) :
    a * 2^925 * (b * 2^925) = a * b * 2^776 * 2^1074 := by
  rw [← Int.mul_assoc, Int.mul_right_comm a _ b, Int.mul_assoc (a*b),
    show (2^925 : Int) * 2^925 = 2^776 * 2^1074 by decide, Int.mul_assoc (a*b)]

theorem compare64 {u q p : Nat} {a b c z : Int}
    (hu : finite u) (hq : finite q) (hp : finite p)
    (cu : nearest64 (units u * 2^925) a) (cq : nearest64 (units q * 2^925) b)
    (cp : nearest64 (units p * 2^925) c) (mul : nearest64 (a*b / 2^1074) z) :
    (z < c ↔ units u * units q < units p * 2^149) ∧
    (z = c ↔ units u * units q = units p * 2^149) := by
  rw [(exact64 (cast64 hu)).mp cu, (exact64 (cast64 hq)).mp cq,
      rescale, Int.mul_ediv_cancel _ (by decide)] at mul
  rw [(exact64 (product64 hu hq)).mp mul, (exact64 (cast64 hp)).mp cp,
    show (2^925 : Int) = 2^149 * 2^776 by decide, ← Int.mul_assoc]
  exact ⟨⟨fun h => Int.lt_of_mul_lt_mul_right h (by decide),
          fun h => Int.mul_lt_mul_of_pos_right h (by decide)⟩,
    Int.mul_eq_mul_right_iff (by decide)⟩

-- test_dflash2.cu::test_accept_boundary. 0.1f (0x3dcccccd) times
-- 0.75f is exactly 2^-29 below 0.075f, one quarter of its local ulp.
def boundary : Int := units 0x3d99999a - 2^120

theorem rounded_product (w : Nat) : rounds boundary w ↔ w = 0x3d99999a := by
  have strict (v : Nat) (different : v ≠ 0x3d99999a) :
      (units 0x3d99999a - boundary).natAbs < (units v - boundary).natAbs := by
    have near : units 0x3d99999a = boundary + 2^120 := by decide
    have lower : units 0x3d999999 = boundary - 3*2^120 := by decide
    by_cases pos : v < 2^31
    · by_cases low : v < 0x3d999999
      · have := positive_order v _ low (by decide)
        omega
      by_cases eq : v = 0x3d999999
      · subst v; omega
      have := positive_order 0x3d99999a v (by omega) pos
      omega
    · have neg : units v ≤ 0 := by
        unfold units
        rw [if_neg (show ¬ v < 2147483648 from pos)]
        omega
      have : 0 < units 0x3d999999 := by decide
      omega
  constructor
  · intro r
    by_cases eq : w = 0x3d99999a
    · exact eq
    have := r.2 0x3d99999a (by unfold finite; decide)
    have := strict w eq
    omega
  · rintro rfl
    refine ⟨by unfold finite; decide, ?_⟩
    intro v _
    by_cases eq : v = 0x3d99999a
    · subst v; exact Or.inr ⟨rfl, Nat.le_refl _⟩
    exact Or.inl (strict v eq)

def accept (u q p : Nat) := units u * units q < units p * 2^149

-- The previous comparison stops at row zero. The widened comparison
-- accepts row zero, then rejects the actual tie 0.5f * 0.75f = 0.375f.
theorem witness :
    units 0x3dcccccd * units 0x3f400000 = boundary * 2^149 ∧
    rounds boundary 0x3d99999a ∧
    (∀ w, rounds boundary w → ¬ units w < units 0x3d99999a) ∧
    accept 0x3dcccccd 0x3f400000 0x3d99999a ∧
    units 0x3f000000 * units 0x3f400000 = units 0x3ec00000 * 2^149 ∧
    ¬ accept 0x3f000000 0x3f400000 0x3ec00000 := by
  refine ⟨by decide, (rounded_product _).mpr rfl, ?_, ?_⟩
  · intro w h
    rw [(rounded_product _).mp h]
    exact Int.lt_irrefl _
  · unfold accept; decide

-- Both acceptance and residual construction run this last-match loop.
-- Mass is in binary32 units. Duplicate -1 entries are permitted.
variable (ids mass : Nat → Int)

def lookup (token : Int) : Nat → Int
  | 0 => 0
  | n+1 => if ids n = token then mass n else lookup token n

def dense (token : Int) : Nat → Int
  | 0 => 0
  | n+1 => dense token n + (if ids n = token then mass n else 0)

-- test_selector row 4. A single real token 0 has probability one.
-- All fifteen following entries have zero mass.
theorem shadow :
    let q := fun i : Nat => if i = 0 then units 0x3f800000 else 0
    let old := fun _ : Nat => (0 : Int)
    let fixed := fun i : Nat => if i = 0 then (0 : Int) else -1
    dense old q 0 16 = 2^149 ∧ lookup old q 0 16 = 0 ∧
    lookup fixed q 0 16 = 2^149 ∧ dense fixed q 0 16 = 2^149 := by decide

def unique (n : Nat) :=
  ∀ i, i < n → ∀ j, j < i → 0 ≤ ids i → ids j ≠ ids i

theorem missing (token : Int) (n : Nat) (absent : ∀ i, i < n → ids i ≠ token) :
    dense ids mass token n = 0 ∧ lookup ids mass token n = 0 := by
  induction n with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    have h := ih (fun i hi => absent i (by omega))
    simp [dense, lookup, absent n (by omega), h]

-- This holds for *all* vocabulary tokens, including outside the
-- support. The dense baseline adds all matching contributions.
theorem lookup_eq (token : Int) (real : 0 ≤ token) (n : Nat) (u : unique ids n) :
    lookup ids mass token n = dense ids mass token n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold lookup dense
    by_cases hit : ids n = token
    · subst token
      have h := missing ids mass _ n fun j hj => u n (by omega) j hj real
      simp [h]
    · simp [hit, ih (fun i hi => u i (by omega))]

theorem lookup_at {i n : Nat} (real : 0 ≤ ids i) (hi : i < n) (u : unique ids n) :
    lookup ids mass (ids i) n = mass i := by
  induction n with
  | zero => omega
  | succ n ih =>
    by_cases eq : i = n
    · subst i; simp [lookup]
    have miss : ids n ≠ ids i := by
      intro h
      exact u n (by omega) i (by omega) (by omega) h.symm
    rw [lookup, if_neg miss]
    exact ih (by omega) fun j hj => u j (by omega)

-- Candidate order, not vocabulary order. 'reaches' is the inclusive
-- comparison cumulative >= u, evaluated with the kernel's own sums.
variable (pos reaches : Nat → Bool)

def scan : Nat → Nat × Bool
  | 0 => (0, false)
  | n+1 =>
    let s := scan n
    if ¬s.2 ∧ pos n then (n, reaches n) else s

theorem invariant (n : Nat) :
    let s := scan pos reaches n
    ((∃ j, j < n ∧ pos j) → s.1 < n ∧ pos s.1) ∧
    (s.2 → s.1 < n ∧ pos s.1 ∧ reaches s.1 ∧
      ∀ j, j < n → pos j → reaches j → s.1 ≤ j) ∧
    (¬s.2 → ∀ j, j < n → pos j → ¬reaches j ∧ j ≤ s.1) := by
  induction n with
  | zero => simp [scan]
  | succ n ih =>
    simp only [scan]
    obtain ⟨support, hit, miss⟩ := ih
    by_cases found : (scan pos reaches n).2
    · obtain ⟨lt, hp, hr, early⟩ := hit found
      rw [if_neg (by simp [found])]
      refine ⟨fun _ => ⟨by omega, hp⟩, fun _ => ⟨by omega, hp, hr, ?_⟩, by simp [found]⟩
      intro j hj pj rj
      by_cases eq : j = n
      · omega
      exact early j (by omega) pj rj
    have previous := miss found
    by_cases positive : pos n
    · rw [if_pos ⟨found, positive⟩]
      refine ⟨fun _ => ⟨by simp, positive⟩, fun hr => ⟨by simp, positive, hr, ?_⟩, ?_⟩
      · intro j hj pj rj
        by_cases eq : j = n
        · exact Nat.le_of_eq eq.symm
        exact False.elim ((previous j (by omega) pj).1 rj)
      · intro hr j hj pj
        by_cases eq : j = n
        · subst j; exact ⟨hr, Nat.le_refl _⟩
        exact ⟨(previous j (by omega) pj).1, Nat.le_of_lt_succ hj⟩
    · rw [if_neg (by simp [positive])]
      have prior (j) (hj : j < n+1) (pj : pos j) : j < n := by
        have ne : j ≠ n := fun h => positive (h ▸ pj)
        omega
      refine ⟨?_, by simp [found], fun _ j hj pj => previous j (prior j hj pj) pj⟩
      rintro ⟨j, hj, pj⟩
      obtain ⟨lt, hp⟩ := support ⟨j, prior j hj pj, pj⟩
      exact ⟨by omega, hp⟩

theorem selector (support : ∃ i, i < 16 ∧ pos i) :
    let i := (scan pos reaches 16).1
    i < 16 ∧ pos i ∧ Cdf.index 16 (Cdf.best 16 pos reaches (List.range 16)) = i := by
  obtain ⟨valid, hit, miss⟩ := invariant pos reaches 16
  obtain ⟨hi, hp⟩ := valid support
  refine ⟨hi, hp, ?_⟩
  by_cases found : (scan pos reaches 16).2
  · obtain ⟨_, _, hr, early⟩ := hit found
    rw [Cdf.first 16 _ _ (List.mem_range.mpr hi) hi hp hr early]
    unfold Cdf.index; split <;> repeat' split
    all_goals omega
  · exact Cdf.last 16 _ _ (List.mem_range.mpr hi) hi hp
      (fun j hj pj => (miss found j hj pj).1) (fun j hj pj => (miss found j hj pj).2)

-- Under exact accumulation this recovers the usual integer CDF rule,
-- including at a zero draw and on exact cumulative boundaries.
theorem exact_cut (m : Nat → Nat) (draw i : Nat) (hi : i < 16)
    (lo : Cdf.before m i < max 1 draw) (up : max 1 draw ≤ Cdf.before m (i+1)) :
    (scan (fun j => decide (0 < m j))
      (fun j => decide (draw ≤ Cdf.before m (j+1))) 16).1 = i := by
  have hp : 0 < m i := by rw [Cdf.before] at up; omega
  exact (selector (fun j => decide (0 < m j)) _
    ⟨i, hi, decide_eq_true hp⟩).2.2.symm.trans (Cdf.choose 16 m draw i hi lo up)

-- No monotonicity or exact total is needed for a valid lookup. For an
-- empty top-k row, the fallback supplies one real ID 0 with mass one.
theorem selected_mass (u : unique ids 16)
    (valid : ∀ i, i < 16 →
      (ids i = -1 ∧ mass i = 0) ∨ (0 ≤ ids i ∧ ids i < 248320))
    (support : ∃ i, i < 16 ∧ 0 < mass i) :
    let i := (scan (fun j => decide (0 < mass j)) reaches 16).1
    i < 16 ∧ 0 ≤ ids i ∧ ids i < 248320 ∧ 0 < mass i ∧
      lookup ids mass (ids i) 16 = mass i ∧ dense ids mass (ids i) 16 = mass i := by
  obtain ⟨j, hj, hp⟩ := support
  obtain ⟨hi, positive, _⟩ := selector (fun k => decide (0 < mass k)) reaches
    ⟨j, hj, decide_eq_true hp⟩
  have posMass := of_decide_eq_true positive
  have real := (valid _ hi).resolve_left fun pad => Int.ne_of_gt posMass pad.2
  have eq := lookup_at ids mass real.1 hi u
  exact ⟨hi, real.1, real.2, posMass, eq, (lookup_eq ids mass _ real.1 16 u).symm.trans eq⟩

end DFlashSample
