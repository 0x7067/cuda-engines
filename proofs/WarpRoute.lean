import Binary32
import Reduction

/-!
From the binary32 score words at the entrance to the router to the ordered
normalization inputs. Inkling scans from -∞ with a strict comparison.
Qwen4 starts at (-FLT_MAX, 256) and uses an explicit lower-ID tie break.
The two different masking values matter when fewer than k scores qualify.

Assume IEEE comparisons without flushing subnormals, converged warp
collectives, and identical operations producing input scores. All arithmetic
in the normalization itself can be rounded and non-associative.
-/
namespace WarpRoute

abbrev Word := BitVec 32
abbrev Lane := Fin 32
abbrev Scores := Nat → Nat

-- Magnitudes up to +∞ on the positive side, strictly below ∞ on the
-- negative side. Reference.units measures finite words in 2^-149 units.
-- Its extension at +∞ is larger than every finite value by positive_order.
def eligible (w : Word) :=
  w.toNat ≤ 0x7f800000 ∨ (0x80000000 ≤ w.toNat ∧ w.toNat < 0xff800000)
instance (w : Word) : Decidable (eligible w) := by unfold eligible; infer_instance

def ordered (w : Word) : Word :=
  if w = 0 ∨ w = 0x80000000 then 0x80000000
  else if w < 0x80000000 then w ^^^ 0x80000000 else ~~~w

-- Qwen4 uses XOR with all ones where Inkling complements the bits.
theorem ordered_bits (w : Word) : ordered w =
    if w = 0 ∨ w = 0x80000000 then 0x80000000
    else w ^^^ (if w &&& 0x80000000 = 0 then 0x80000000 else 0xffffffff) := by
  have sign : w &&& 0x80000000 = 0 ↔ w < 0x80000000 := by
    rw [BitVec.lt_def]
    constructor
    · intro h
      have eq := congrArg BitVec.msb h
      rw [BitVec.msb_and, show BitVec.msb (0x80000000 : Word) = true by decide,
        Bool.and_true, show BitVec.msb (0 : Word) = false by decide] at eq
      exact BitVec.toNat_lt_of_msb_false eq
    · intro h
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_and]
      change w.toNat &&& 2^31 = 0
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_and, Nat.testBit_two_pow]
      by_cases hi : 31 = i
      · subst i; rw [Nat.testBit_lt_two_pow (i := 31) h]; simp
      · simp [hi]
  unfold ordered
  simp only [sign]
  split
  · rfl
  · split
    · rfl
    · exact BitVec.xor_allOnes.symm

def key (w : Word) := if eligible w then (ordered w).toNat else 0

private theorem flip {z : Nat} (h : z < 2^31) : z ^^^ 2^31 = 2^31 + z := by
  rw [show 2^31 + z = 2^31 ||| z by
    simpa using Nat.two_pow_add_eq_or_of_lt h 1]
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : 31 = i
  · subst i
    simp [Nat.testBit_two_pow, Nat.testBit_lt_two_pow h]
  · rw [Nat.testBit_xor, Nat.testBit_or, Nat.testBit_two_pow]; simp [hi]

theorem ordered_value (w : Word) : (ordered w).toNat =
    if w.toNat ≤ 0x80000000 then 0x80000000 + w.toNat % 0x80000000
    else 0xffffffff - w.toNat := by
  unfold ordered
  simp only [BitVec.toNat_eq, BitVec.lt_def,
    show (0 : Word).toNat = 0 from rfl,
    show (0x80000000 : Word).toNat = 0x80000000 from rfl]
  split
  · change 0x80000000 = _
    split <;> omega
  · split
    · rw [BitVec.toNat_xor, show (0x80000000 : Word).toNat = 2^31 from rfl, flip (by assumption)]
      change 2^31 + w.toNat = _
      split <;> omega
    · rw [BitVec.toNat_not]
      split <;> omega

theorem positive (w : Word) : 0 < key w ↔ eligible w := by
  unfold key
  rw [ordered_value]
  unfold eligible
  split <;> (try split) <;> omega

private theorem negative (w : Word) (h : 0x80000000 ≤ w.toNat) :
    Reference.units w.toNat = -Reference.units (w.toNat - 0x80000000) := by
  have e : Reference.expField w.toNat =
      Reference.expField (w.toNat - 0x80000000) := by unfold Reference.expField; omega
  simp only [Reference.units, e, if_neg (Nat.not_lt_of_le h),
    if_pos (show w.toNat - 0x80000000 < 0x80000000 by omega),
    show w.toNat % 8388608 = (w.toNat - 0x80000000) % 8388608 by omega]

private theorem signedOrder (x y : Word) :
    (ordered x).toNat < (ordered y).toNat ↔ Reference.units x.toNat < Reference.units y.toNat := by
  have mono {a b : Nat} (ha : a < 2^31) (hb : b < 2^31) :
      Reference.units a < Reference.units b ↔ a < b := by
    rcases Nat.lt_trichotomy a b with lt | eq | gt
    · have := Binary32.positive_order a b lt hb; omega
    · rw [eq]; simp
    · have := Binary32.positive_order b a gt ha; omega
  have nz {a : Nat} (ha : a < 2^31) :
      (0 ≤ Reference.units a ∧ (0 < Reference.units a ↔ 0 < a)) := by
    have := mono (a := 0) (by decide) ha
    rw [show Reference.units 0 = 0 by decide] at this
    by_cases h : a = 0
    · subst a; decide
    · omega
  rw [ordered_value, ordered_value]
  by_cases hx : x.toNat < 2^31 <;> by_cases hy : y.toNat < 2^31
  · rw [mono hx hy]; split <;> split <;> omega
  · rw [negative y (by omega)]
    have := nz hx
    have := nz (a := y.toNat - 0x80000000) (by omega)
    split <;> split <;> omega
  · rw [negative x (by omega)]
    have := nz hy
    have := nz (a := x.toNat - 0x80000000) (by omega)
    split <;> split <;> omega
  · rw [negative x (by omega), negative y (by omega), Int.neg_lt_neg_iff,
      mono (by omega) (by omega)]
    split <;> split <;> omega

-- An incumbent can be -∞, never NaN. An incoming NaN or -∞ never wins.
def greater (x y : Word) :=
  eligible x ∧ (y = 0xff800000#32 ∨ (eligible y ∧ Reference.units y.toNat < Reference.units x.toNat))
instance (x y : Word) : Decidable (greater x y) := by unfold greater; infer_instance

theorem greater_iff (x y : Word) (incumbent : eligible y ∨ y = 0xff800000#32) :
    greater x y ↔ key y < key x := by
  have h : y = 0xff800000#32 ↔ ¬eligible y := by
    constructor
    · rintro rfl; decide
    · exact incumbent.resolve_left
  unfold greater
  by_cases hx : eligible x <;> by_cases hy : eligible y
  · simp [key, hx, hy, h, signedOrder]
  · simpa [hx, hy, h, show key y = 0 by simp [key, hy]] using (positive x).symm
  all_goals simp [key, hx]

theorem equal_iff (x y : Word) (hy : eligible y) :
    (eligible x ∧ Reference.units x.toNat = Reference.units y.toNat) ↔ key x = key y := by
  by_cases hx : eligible x
  · have a := signedOrder x y
    have b := signedOrder y x
    simp [hx, hy, key]
    omega
  · simp [hx, key, hy, show 0 ≠ (ordered y).toNat by
      have h := (positive y).mpr hy
      rw [key, if_pos hy] at h
      omega]

-- The winner maximizes its score, then minimizes its ID. Duplication is
-- harmless, so membership suffices even for a butterfly reduction.
def dominates (s : Scores) (i j : Nat) := s j < s i ∨ (s j = s i ∧ i ≤ j)
def wins (s : Scores) (xs : List Nat) (i : Nat) := i ∈ xs ∧ ∀ j ∈ xs, dominates s i j

theorem unique {s : Scores} {xs : List Nat} {i j : Nat} (a : wins s xs i) (b : wins s xs j) :
    i = j := by
  have h := a.2 j b.1
  have k := b.2 i a.1
  unfold dominates at *
  omega

def maximum (s : Nat → Nat) (xs : List Nat) := (xs.map s).foldr max 0
def minimum (f : Nat → Nat) (cap : Nat) (xs : List Nat) := (xs.map f).foldr min cap
def matchId (s : Scores) (target cap i : Nat) := if s i = target then i else cap

private theorem maximum_le {s : Scores} {xs : List Nat} {n : Nat} :
    maximum s xs ≤ n ↔ ∀ i ∈ xs, s i ≤ n := by
  induction xs <;> simp_all [maximum, Nat.max_le]

private theorem le_minimum {f : Nat → Nat} {xs : List Nat} {cap n : Nat} :
    n ≤ minimum f cap xs ↔ n ≤ cap ∧ ∀ i ∈ xs, n ≤ f i := by
  induction xs <;> simp_all [minimum, Nat.le_min, and_left_comm]

def warpPick (s : Scores) (cap : Nat) (rows : List (List Nat)) :=
  let peak := (rows.map (maximum s)).foldr max 0
  (rows.map (minimum (matchId s peak cap) cap)).foldr min cap

private theorem grouped (s f : Scores) (cap : Nat) (rows : List (List Nat)) :
    (rows.map (maximum s)).foldr max 0 = maximum s rows.flatten ∧
    (rows.map (minimum f cap)).foldr min cap = minimum f cap rows.flatten := by
  suffices h : ∀ n, ((rows.map (maximum s)).foldr max 0 ≤ n ↔ maximum s rows.flatten ≤ n) ∧
      (n ≤ (rows.map (minimum f cap)).foldr min cap ↔ n ≤ minimum f cap rows.flatten) from
    ⟨Nat.le_antisymm ((h _).1.mpr (Nat.le_refl _)) ((h _).1.mp (Nat.le_refl _)),
     Nat.le_antisymm ((h _).2.mp (Nat.le_refl _)) ((h _).2.mpr (Nat.le_refl _))⟩
  intro n
  induction rows with
  | nil => simp [maximum, minimum]
  | cons xs rest ih =>
    simp only [List.map_cons, List.foldr_cons, Nat.max_le, Nat.le_min, ih.1, ih.2,
      List.flatten_cons, maximum_le, le_minimum, List.mem_append]
    simp [or_imp, forall_and, and_assoc, and_left_comm]

-- Covers an unsigned max per lane and a max across lanes, followed by
-- the smallest matching expert per lane and an integer min across lanes.
theorem warp_pick {s : Scores} {rows : List (List Nat)} {i cap : Nat}
    (h : wins s rows.flatten i) (bound : i ≤ cap) : warpPick s cap rows = i := by
  have peak : maximum s rows.flatten = s i := by
    apply Nat.le_antisymm (maximum_le.mpr ?_) (maximum_le.mp (Nat.le_refl _) _ h.1)
    intro j hj
    have := h.2 j hj
    unfold dominates at this
    omega
  unfold warpPick
  rw [(grouped s s cap rows).1, peak]
  dsimp only
  rw [(grouped s _ _ _).2]
  apply Nat.le_antisymm
  · have le := (le_minimum.mp (Nat.le_refl (minimum (matchId s (s i) cap) cap rows.flatten))).2 i h.1
    simpa [matchId] using le
  · apply le_minimum.mpr
    refine ⟨bound, fun j hj => ?_⟩
    have := h.2 j hj
    unfold dominates at this
    unfold matchId
    split <;> omega

def stripe (n : Nat) (l : Lane) := (List.range n).map (fun j => 32*j + l.val)

theorem interleaved (n i : Nat) :
    i ∈ (List.ofFn (stripe n)).flatten ↔ i < 32*n := by
  simp only [List.mem_flatten, List.mem_ofFn]
  constructor
  · rintro ⟨_, ⟨l,rfl⟩, h⟩
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp h
    have := List.mem_range.mp hj
    omega
  · intro hi
    let l : Lane := ⟨i%32, by omega⟩
    exact ⟨_, ⟨l,rfl⟩, List.mem_map.mpr ⟨i/32, List.mem_range.mpr (by omega), Nat.div_add_mod _ _⟩⟩

-- In each Inkling lane the four keys use a balanced max. The descending
-- scan overwrites matching IDs until the smallest remains.
theorem four_max (s : Scores) (l : Lane) : maximum s (stripe 4 l) =
    max (max (s l) (s (32+l.val))) (max (s (64+l.val)) (s (96+l.val))) := by
  change max (s (0+l.val)) (max (s (32+l.val)) (max (s (64+l.val)) (max (s (96+l.val)) 0))) = _
  rw [Nat.zero_add]
  omega

theorem overwrite (s : Scores) (target cap : Nat) (xs : List Nat) (asc : xs.Pairwise (· < ·))
    (bound : ∀ i ∈ xs, i ≤ cap) :
    xs.foldr (fun i prev => if s i = target then i else prev) cap =
    minimum (matchId s target cap) cap xs := by
  induction xs with
  | nil => rfl
  | cons i rest ih =>
    obtain ⟨lo, a⟩ := List.pairwise_cons.mp asc
    have hi := bound i (by simp)
    rw [List.foldr_cons, ih a (fun j hj => bound j (by simp [hj]))]
    change _ = min (matchId s target cap i) (minimum _ _ _)
    have ge : i ≤ minimum (matchId s target cap) cap rest := by
      apply le_minimum.mpr
      refine ⟨hi, fun j hj => ?_⟩
      have := lo j hj
      unfold matchId
      split <;> omega
    have le := (le_minimum.mp (Nat.le_refl (minimum (matchId s target cap) cap rest))).1
    unfold matchId at *
    split <;> omega

theorem stripe_order (n : Nat) (l : Lane) :
    (stripe n l).Pairwise (· < ·) ∧ ∀ i ∈ stripe n l, i < 32*n := by
  constructor
  · apply List.pairwise_map.mpr
    exact List.pairwise_lt_range.imp fun {i j} h => by omega
  · exact fun i hi => (interleaved n i).mp <|
      List.mem_flatten.mpr ⟨_, List.mem_ofFn.mpr ⟨l, rfl⟩, hi⟩

def scan (w : Nat → Word) : Nat → Word × Nat
  | 0 => (0xff800000#32, 0)
  | n+1 => if greater (w n) (scan w n).1 then (w n, n) else scan w n

theorem incumbent (w : Nat → Word) (n : Nat) :
    eligible (scan w n).1 ∨ (scan w n).1 = 0xff800000#32 := by
  induction n with
  | zero => exact Or.inr rfl
  | succ n ih =>
    rw [scan]
    split
    · rename_i h; exact Or.inl h.1
    · exact ih

-- Once expert 0 was visited the running maximum has the key of the
-- selected expert, even when its word is NaN and the incumbent stays -∞.
theorem scan_wins (w : Nat → Word) (n : Nat) :
    key (scan w (n+1)).1 = key (w (scan w (n+1)).2) ∧
    wins (key ∘ w) (List.range (n+1)) (scan w (n+1)).2 := by
  induction n with
  | zero =>
    rw [scan]
    simp only [greater_iff _ _ (incumbent w 0)]
    simp only [scan, show key 0xff800000#32 = 0 by decide]
    split <;> simp [wins, dominates, show key 0xff800000#32 = 0 by decide] <;> omega
  | succ n ih =>
    obtain ⟨eq, mem, prior⟩ := ih
    simp only [List.mem_range, Function.comp_apply, dominates] at mem prior
    rw [scan]
    simp only [greater_iff _ _ (incumbent w (n+1)), eq]
    simp only [wins, dominates, Function.comp_apply, List.mem_range]
    split
    · dsimp only
      refine ⟨rfl, by simp, fun j hj => ?_⟩
      by_cases h : j = n+1
      · subst j; simp
      · have := prior j (by omega)
        omega
    · refine ⟨eq, by omega, fun j hj => ?_⟩
      by_cases h : j = n+1
      · subst j; omega
      · exact prior j (by omega)

private theorem mapFn {A B : Type} {n : Nat} (f : Fin n → A) (g : A → B) :
    (List.ofFn f).map g = List.ofFn (g ∘ f) := by
  apply List.ext_getElem (by simp)
  intros
  simp

def inkPick (s : Scores) :=
  let peak := (List.ofFn (fun l : Lane => max (max (s l.val) (s (32+l.val)))
    (max (s (64+l.val)) (s (96+l.val))))).foldr max 0
  (List.ofFn (fun l : Lane =>
    (stripe 4 l).foldr (fun i prev => if s i = peak then i else prev) 128)).foldr min 128

theorem ink_round (w : Nat → Word) :
    inkPick (key ∘ w) = (scan w 128).2 := by
  have h : wins (key ∘ w) (List.ofFn (stripe 4)).flatten (scan w 128).2 := by
    simpa only [wins, List.mem_range, interleaved] using (scan_wins w 127).2
  have b := (interleaved 4 _).mp h.1
  rw [← warp_pick h (cap := 128) (by omega)]
  unfold inkPick warpPick
  simp only [mapFn, Function.comp_def, four_max]
  congr 3
  funext l
  exact overwrite _ _ _ _ (stripe_order 4 l).1 fun j hj => Nat.le_of_lt ((stripe_order 4 l).2 j hj)

def replace {A : Type} (f : Nat → A) (i : Nat) (v : A) := fun j => if j = i then v else f j

def inkSerial : Nat → (Nat → Word) → List Nat
  | 0, _ => []
  | k+1, w => let i := (scan w 128).2; i :: inkSerial k (replace w i 0xff800000#32)

def inkWarp : Nat → Scores → List Nat
  | 0, _ => []
  | k+1, s => let i := inkPick s; i :: inkWarp k (replace s i 0)

theorem ink_rounds (k : Nat) (w : Nat → Word) : inkWarp k (key ∘ w) = inkSerial k w := by
  induction k generalizing w with
  | zero => rfl
  | succ k ih =>
    have mask (i : Nat) : replace (key ∘ w) i 0 = key ∘ replace w i 0xff800000#32 := by
      funext j
      by_cases h : j = i <;> simp [replace, h, show key 0xff800000#32 = 0 by decide]
    simp only [inkWarp, inkSerial, ink_round, mask, ih]

-- The masks are listed from the final XOR step back to the first.
def sources (l : Lane) : List Lane → List Lane
  | [] => [l]
  | off :: rest => sources l rest ++ sources (l ^^^ off) rest

private theorem shift (l j : Lane) (steps : List Lane) :
    sources (l ^^^ j) steps = (sources j steps).map (l ^^^ ·) := by
  induction steps generalizing j with
  | nil => rfl
  | cons off rest ih =>
    have assoc : l ^^^ j ^^^ off = l ^^^ (j ^^^ off) := by
      apply Fin.ext
      simp only [Reduction.xor_address, Nat.xor_assoc]
    simp only [sources, List.map_append, assoc, ih]

theorem xor_coverage (l j : Lane) : j ∈ sources l [1, 2, 4, 8, 16] := by
  have zero : ∀ i : Lane, i ∈ sources 0 [1, 2, 4, 8, 16] := by decide
  have h := shift l 0 [1,2,4,8,16]
  rw [show l ^^^ (0 : Lane) = l by apply Fin.ext; simp [Reduction.xor_address]] at h
  rw [h]
  refine List.mem_map.mpr ⟨_, zero (l ^^^ j), ?_⟩
  apply Fin.ext
  simp [Reduction.xor_address, ← Nat.xor_assoc]

-- The extra index stands for the incumbent and is never a memory read.
def raw (w : Nat → Word) (i : Nat) : Word := if i = 256 then 0xff7fffff else w i
def rank (w : Nat → Word) := key ∘ raw w

def choose (w : Nat → Word) (a b : Nat) :=
  if greater (raw w b) (raw w a) ∨ (eligible (raw w b) ∧
      Reference.units (raw w b).toNat = Reference.units (raw w a).toNat ∧ b < a)
  then b else a

def descending (w : Nat → Word) (b a : Nat) :=
  if eligible (raw w b) ∧ Reference.units (raw w a).toNat ≤ Reference.units (raw w b).toNat
  then b else a

private theorem floor_pos (w : Nat → Word) : 0 < rank w 256 := by
  change 0 < key (raw w 256)
  rw [positive]
  change eligible 0xff7fffff
  decide

private theorem contest (w : Nat → Word) {a : Nat} (ok : 0 < rank w a) (b : Nat) :
    wins (rank w) [a,b] (choose w a b) ∧ (b < a → descending w b a = choose w a b) := by
  change 0 < key (raw w a) at ok
  have ha := (positive _).mp ok
  have eq := equal_iff (raw w b) (raw w a) ha
  have gt := greater_iff (raw w b) (raw w a) (Or.inl ha)
  have hn : raw w a ≠ 0xff800000#32 := by
    intro e; rw [e] at ha; exact (by decide : ¬eligible 0xff800000#32) ha
  unfold greater at gt
  simp only [wins, List.mem_cons, List.not_mem_nil, or_false, List.forall_mem_cons,
    List.forall_mem_nil, and_true, dominates, rank, Function.comp_apply, choose, descending,
    greater_iff _ _ (Or.inl ha)]
  by_cases hb : eligible (raw w b) <;> simp [ha, hb, hn] at eq gt ⊢
  all_goals (repeat' split) <;> omega

private theorem merge {s : Scores} {xs ys : List Nat} {a b c : Nat}
    (ha : wins s xs a) (hb : wins s ys b) (hc : wins s [a,b] c) :
    wins s (xs ++ ys) c := by
  obtain ⟨m,u,v⟩ : (c = a ∨ c = b) ∧ dominates s c a ∧ dominates s c b := by
    simpa [wins] using hc
  constructor
  · rw [List.mem_append]
    rcases m with rfl|rfl
    · exact Or.inl ha.1
    · exact Or.inr hb.1
  · intro j hj
    rcases List.mem_append.mp hj with h|h
    · have := ha.2 j h; unfold dominates at *; omega
    · have := hb.2 j h; unfold dominates at *; omega

private theorem forward (w : Nat → Word) (xs : List Nat) (a : Nat) (ok : 0 < rank w a) :
    wins (rank w) (a :: xs) (xs.foldl (choose w) a) := by
  induction xs generalizing a with
  | nil => simp [wins, dominates]
  | cons b xs ih =>
    have h := (contest w ok b).1
    obtain ⟨m,u,v⟩ : (choose w a b = a ∨ choose w a b = b) ∧
        dominates (rank w) (choose w a b) a ∧ dominates (rank w) (choose w a b) b :=
      by simpa [wins] using h
    have p := ih (choose w a b) (by unfold dominates at u; omega)
    rw [List.foldl_cons]
    simp only [wins, List.forall_mem_cons] at p ⊢
    simp only [List.mem_cons] at p ⊢
    refine ⟨?_, ?_, ?_, p.2.2⟩
    · rcases p.1 with eq|mem
      · omega
      · exact Or.inr (Or.inr mem)
    all_goals unfold dominates at *; omega

private theorem backward (w : Nat → Word) (xs : List Nat) (asc : xs.Pairwise (· < ·))
    (bound : ∀ i ∈ xs, i < 256) :
    wins (rank w) (256 :: xs) (xs.foldr (descending w) 256) := by
  induction xs with
  | nil => simp [wins, dominates]
  | cons b xs ih =>
    obtain ⟨before, asc⟩ := List.pairwise_cons.mp asc
    have hb := bound b (by simp)
    have h := ih asc fun j hj => bound j (by simp [hj])
    let a := xs.foldr (descending w) 256
    have start := h.2 256 (by simp)
    have ok : 0 < rank w a := by
      have := floor_pos w
      unfold dominates at start
      unfold a
      omega
    have lt : b < a := by
      rcases List.mem_cons.mp h.1 with eq|mem
      · change b < xs.foldr (descending w) 256; rw [eq]; exact hb
      · exact before _ mem
    have hi := (contest w ok b)
    rw [List.foldr_cons, hi.2 lt]
    have same := merge h (show wins (rank w) [b] b by simp [wins, dominates]) hi.1
    simpa [wins, or_comm, or_assoc, or_left_comm, and_comm, and_assoc, and_left_comm] using same

def oldLane (w : Nat → Word) (l : Lane) := (stripe 8 l).foldl (choose w) 256
def newLane (w : Nat → Word) (l : Lane) := (stripe 8 l).foldr (descending w) 256

theorem qwen_lane (w : Nat → Word) (l : Lane) : newLane w l = oldLane w l := by
  obtain ⟨asc, bound⟩ := stripe_order 8 l
  exact unique (backward w _ asc bound) (forward w _ 256 (floor_pos w))

-- The last shuffle reads two subtrees already reduced with larger offsets.
def tree (w : Nat → Word) (l : Lane) : List Lane → Nat
  | [] => oldLane w l
  | off :: rest => choose w (tree w l rest) (tree w (l ^^^ off) rest)

private theorem local_ok (w : Nat → Word) (l : Lane) :
    dominates (rank w) (oldLane w l) 256 ∧
    (oldLane w l = 256 ∨ (oldLane w l < 256 ∧ oldLane w l % 32 = l.val)) := by
  have h := forward w (stripe 8 l) 256 (floor_pos w)
  refine ⟨h.2 256 (by simp), ?_⟩
  rcases List.mem_cons.mp h.1 with eq|mem
  · exact Or.inl eq
  · right
    refine ⟨(stripe_order 8 l).2 _ mem, ?_⟩
    obtain ⟨j,_,eq⟩ := List.mem_map.mp mem
    change 32*j + l.val = oldLane w l at eq
    omega

private theorem tree_wins (w : Nat → Word) (l : Lane) (steps : List Lane) :
    wins (rank w) ((sources l steps).map (oldLane w)) (tree w l steps) ∧
    0 < rank w (tree w l steps) := by
  induction steps generalizing l with
  | nil =>
    have h := (local_ok w l).1
    have := floor_pos w
    unfold dominates at h
    exact ⟨by simp [wins, sources, tree, dominates], by rw [tree]; omega⟩
  | cons off rest ih =>
    obtain ⟨a, ok⟩ := ih l
    have c := (contest w ok (tree w (l ^^^ off) rest)).1
    rw [tree, sources, List.map_append]
    refine ⟨merge a (ih _).1 c, ?_⟩
    have := c.2 _ (by simp : tree w l rest ∈ [tree w l rest,tree w (l ^^^ off) rest])
    unfold dominates at this
    omega

def qwenPick (w : Nat → Word) :=
  let seen := fun l => (ordered (raw w (newLane w l))).toNat
  let peak := (List.ofFn seen).foldr max 0
  (List.ofFn (fun l => if seen l = peak then newLane w l else 256)).foldr min 256

private theorem qwen_grouped (w : Nat → Word) : qwenPick w =
    warpPick (rank w) 256 (List.ofFn (fun l => [oldLane w l])) := by
  have score (l : Lane) : (ordered (raw w (oldLane w l))).toNat =
      maximum (rank w) [oldLane w l] := by
    have ok : eligible (raw w (oldLane w l)) := by
      apply (positive _).mp
      have h := (local_ok w l).1
      have := floor_pos w
      unfold dominates at h
      change 0 < rank w (oldLane w l)
      omega
    simp [maximum, rank, key, ok]
  unfold qwenPick warpPick
  simp only [mapFn, Function.comp_def, qwen_lane, score]
  congr 3
  funext l
  have := (local_ok w l).2
  simp only [maximum, minimum, List.map_singleton, List.foldr_cons, List.foldr_nil, Nat.max_zero,
    matchId]
  split <;> omega

def oldPick (w : Nat → Word) (l : Lane) := tree w l [1,2,4,8,16]

theorem qwen_round (w : Nat → Word) (l : Lane) : qwenPick w = oldPick w l := by
  rw [qwen_grouped]
  have h := (tree_wins w l [1,2,4,8,16]).1
  have mem (i : Nat) : i ∈ (List.ofFn (fun lane => [oldLane w lane])).flatten ↔
      i ∈ (sources l [1,2,4,8,16]).map (oldLane w) := by
    rw [List.mem_map, List.mem_flatten]
    simp only [List.mem_ofFn, xor_coverage, true_and]
    constructor
    · rintro ⟨_,⟨j,rfl⟩,hj⟩; exact ⟨j, (List.mem_singleton.mp hj).symm⟩
    · rintro ⟨j,rfl⟩; exact ⟨_,⟨j,rfl⟩,List.mem_singleton.mpr rfl⟩
  apply warp_pick
  · simp only [wins, mem, oldPick]
    exact h
  · obtain ⟨j,_,eq⟩ := List.mem_map.mp h.1
    rw [oldPick, ← eq]
    have := (local_ok w j).2
    omega

-- The owner supplies the original float bits, even for signed-zero ties.
-- For winner 256 all lanes hold the sentinel, including lane zero.
def owner (i : Nat) : Lane := ⟨i % 32, by omega⟩

theorem slot_address (i : Nat) : (i &&& 31) = (owner i).val ∧ i >>> 5 = i / 32 :=
  ⟨Nat.and_two_pow_sub_one_eq_mod i 5, Nat.shiftRight_eq_div_pow ..⟩

theorem shuffle (w : Nat → Word) : newLane w (owner (qwenPick w)) = qwenPick w := by
  rw [qwen_lane]
  have h := (tree_wins w 0 [1,2,4,8,16]).1
  rw [show tree w 0 [1,2,4,8,16] = qwenPick w from (qwen_round w 0).symm] at h
  obtain ⟨j,_,eq⟩ := List.mem_map.mp h.1
  rcases (local_ok w j).2 with sentinel|⟨_,id⟩
  · have ge := (local_ok w (owner (qwenPick w))).1
    have le := h.2 _ (List.mem_map.mpr ⟨_, xor_coverage 0 (owner (qwenPick w)), rfl⟩)
    have eid : qwenPick w = 256 := eq.symm.trans sentinel
    rw [eid] at ge le ⊢
    unfold dominates at *
    omega
  · rw [show owner (qwenPick w) = j by apply Fin.ext; rw [← eq]; exact id]
    exact eq

def oldMask (w : Nat → Word) (e : Nat) :=
  let i := oldPick w (owner e)
  if e < 256 ∧ e % 32 = i % 32 ∧ e / 32 = i / 32 then (0xff7fffff : Word) else w e

def newMask (w : Nat → Word) (e : Nat) :=
  if e < 256 ∧ e = qwenPick w then (0xff7fffff : Word) else w e

theorem mask (w : Nat → Word) : newMask w = oldMask w := by
  funext e
  unfold oldMask newMask
  rw [← qwen_round]
  dsimp only
  split <;> split <;> first | rfl | omega

abbrev Slot := Nat × Word
def qwenOld : Nat → (Nat → Word) → List Slot
  | 0, _ => []
  | k+1, w => let i := oldPick w 0; (i, raw w i) :: qwenOld k (oldMask w)
def qwenWarp : Nat → (Nat → Word) → List Slot
  | 0, _ => []
  | k+1, w => let i := qwenPick w
              (i, raw w (newLane w (owner i))) :: qwenWarp k (newMask w)

theorem qwen_rounds (k : Nat) (w : Nat → Word) : qwenWarp k w = qwenOld k w := by
  induction k generalizing w with
  | zero => rfl
  | succ k ih =>
    simp only [qwenWarp, qwenOld, shuffle, mask, ih, ← qwen_round]

-- Lane j retains only slot j. It sees the entire ordered sum, including
-- the nonstandard k > 32 tail which Qwen4 still stores via lane 0.
variable {A S : Type}
def laneState (add : S → A → S) (j : Nat) : Nat → S → A → List A → S × A
  | _, total, held, [] => (total, held)
  | k, total, held, x :: rest =>
    laneState add j (k+1) (add total x) (if k = j then x else held) rest

theorem lane_state (add : S → A → S) (j k : Nat) (total : S) (held : A) (xs : List A) :
    laneState add j k total held xs =
    (xs.foldl add total, if k ≤ j ∧ j < k + xs.length then xs[j-k]?.getD held else held) := by
  induction xs generalizing k total held with
  | nil => simp; rfl
  | cons x xs ih =>
    rw [laneState, ih, List.foldl_cons, List.length_cons]
    rcases Nat.lt_trichotomy k j with lt | eq | gt
    · have e : j-k = j-(k+1)+1 := by omega
      simp [e, Nat.ne_of_lt lt, Nat.le_of_lt lt, show k+1 ≤ j by omega,
        show k+1+xs.length = k+(xs.length+1) by omega]
    · subst j; simp [show ¬k+1 ≤ k by omega]
    · simp [Nat.ne_of_gt gt, show ¬k+1 ≤ j by omega, Nat.not_le_of_gt gt]

def publish (add : S → A → S) (zero : S) (initial : A) (finish : S → A → A)
    (xs : List A) :=
  List.ofFn (fun j : Fin xs.length =>
    let state := laneState add (if j.val < 32 then j.val else 0) 0 zero initial xs
    finish state.1 (if j.val < 32 then state.2 else xs[j.val]))

theorem published (add : S → A → S) (zero : S) (initial : A) (finish : S → A → A)
    (xs : List A) : publish add zero initial finish xs =
    xs.map (finish (xs.foldl add zero)) := by
  apply List.ext_getElem (by simp [publish])
  intro j _ hj
  have bound : j < xs.length := by simpa using hj
  by_cases reg : j < 32 <;> simp [publish, lane_state, bound, reg, List.getElem?_eq_getElem]

-- Inkling transforms the selected *original* logits independently in
-- lanes 0..7 before the unchanged ordered reduction. Allow any log_sigmoid
-- and any shared serial max / logsumexp / rescaling routine.
theorem inkling (w logit : Nat → Word) (logP : Word → Word) (norm : List Word → List Word) :
    let ids := publish (fun (_ : Unit) _ => ()) () 0 (fun _ i => i) (inkWarp 8 (key ∘ w))
    (ids, norm (ids.map (logP ∘ logit))) =
    (inkSerial 8 w, norm ((inkSerial 8 w).map (logP ∘ logit))) := by
  simp [published, ink_rounds]

-- weight x m stands for __expf(x-m). finish s w includes the s>0 guard
-- and the rounded reciprocal and multiply, or leaves the raw weight.
def weights (weight : Word → Word → Word) (xs : List Slot) :=
  xs.map (fun p => (p.1, weight p.2 (xs.headD (256,0)).2))

theorem qwen4 (w : Nat → Word) (k : Nat) (weight add finish : Word → Word → Word) :
    let baseline := weights weight (qwenOld k w)
    let candidate := weights weight (qwenWarp k w)
    let total := baseline.foldl (fun s p => add s p.2) 0
    publish (fun s p => add s p.2) 0 (256,0) (fun s p => (p.1, finish s p.2)) candidate =
    baseline.map (fun p => (p.1, finish total p.2)) := by
  simp only [qwen_rounds, published]

end WarpRoute
