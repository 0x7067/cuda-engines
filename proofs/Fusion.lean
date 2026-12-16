import Std

/-!
Qwen4 hc_full_m1_coop_kernel. The cooperative grid uses a half warp
per pair of streams and shuffles the partner's data into lane zero.
We can preserve the precise order of the four multiply-adds without
assuming associativity, or even specifying a scalar number system.
-/
namespace Fusion

def stream (lane ds : Nat) := lane / 16 * 2 + ds

theorem partner (lane : Fin 16) :
    (lane.val ^^^ 16) = lane.val + 16 := by
  have all : ∀ i : Fin 16, (i.val ^^^ 16) = i.val + 16 := by decide
  exact all lane

theorem stream_order (lane : Fin 16) (ds : Fin 2) :
    stream lane.val ds.val = ds.val ∧
    stream (lane.val ^^^ 16) ds.val = 2 + ds.val := by
  rw [partner]
  unfold stream
  omega

theorem output (group : Fin 256) (warp : Fin 8) :
    let d := group.val * 8 + warp.val
    d < 2048 ∧ d / 8 = group.val ∧ d % 8 = warp.val := by
  dsimp
  omega

-- Every one of the four rows feeding coordinate d is in H_norm.
theorem row (lane : Fin 32) (ds : Fin 2) (d : Fin 2048) :
    let r := stream lane.val ds.val * 2048 + d.val
    r < 8192 ∧ r % 2048 = d.val ∧ r / 2048 = stream lane.val ds.val := by
  dsimp [stream]
  omega

-- W_up reads 16 BF16 inputs per half-warp lane. Each group of 128
-- features uses a common scale. uint2 reads four BF16 coefficients.
theorem up_index (lane : Fin 16) (word item : Fin 4) :
    let i := (lane.val * 4 + word.val) * 4 + item.val
    i < 256 ∧ i / 128 = lane.val / 8 ∧ i / 16 = lane.val ∧
      i / 4 % 4 = word.val ∧ i % 4 = item.val := by
  dsimp
  omega

variable {A B : Type}

def stagedMix (mac : A → A → B → B) (gate value : Nat → A) (zero : B) :=
  [0, 1, 2, 3].foldl (fun s i => mac (gate i) (value i) s) zero

def fusedMix (mac : A → A → B → B) (gate value : Nat → A) (zero : B) (lane : Nat) :=
  let mate := lane ^^^ 16
  let consume := fun (l j : Nat) => mac (gate (stream l j)) (value (stream l j))
  consume mate 1 (consume mate 0 (consume lane 1 (consume lane 0 zero)))

theorem mix (mac : A → A → B → B) (gate value : Nat → A) (zero : B) (lane : Fin 16) :
    fusedMix mac gate value zero lane.val = stagedMix mac gate value zero := by
  have h0 := stream_order lane 0
  have h1 := stream_order lane 1
  change stream lane.val 0 = 0 ∧ stream (lane.val ^^^ 16) 0 = 2 at h0
  change stream lane.val 1 = 1 ∧ stream (lane.val ^^^ 16) 1 = 3 at h1
  unfold fusedMix
  simp only [h0.1, h0.2, h1.1, h1.2]
  rfl

-- A launch boundary or a full grid barrier separates two phases.
-- Even if prev_inject_w and inject_out alias, an update of a gate
-- after the barrier cannot change a completed residual read.
structure State (H G : Type) where
  hidden : H
  gates : G

variable {H G N : Type}
def injectPhase (inject : H → G → H) (s : State H G) : State H G :=
  { s with hidden := inject s.hidden s.gates }

def gatePhase (norm : H → N) (project : N → G) (s : State H G) : State H G :=
  { s with gates := project (norm s.hidden) }

theorem read_before_write (inject : H → G → H) (norm : H → N) (project : N → G)
    (s : State H G) :
    gatePhase norm project (injectPhase inject s) =
      let h := inject s.hidden s.gates
      (⟨h, project (norm h)⟩ : State H G) := by rfl

theorem unsafe_reorder :
    let s : State Nat Nat := ⟨0, 1⟩
    gatePhase id id (injectPhase Nat.add s) ≠ injectPhase Nat.add (gatePhase id id s) := by
  intro s eq
  have : (1 : Nat) = 0 := congrArg State.hidden eq
  contradiction

-- Independent grid-stride loops cover all output groups, down rows and
-- router rows, even if there are fewer resident blocks than rows.
theorem grid (blocks : Nat) (positive : 0 < blocks) (row : Nat) :
    row % blocks < blocks ∧ row % blocks + blocks * (row / blocks) = row :=
  ⟨Nat.mod_lt _ positive, Nat.mod_add_div _ _⟩

theorem grid_unique (blocks b c i j : Nat) (hb : b < blocks) (hc : c < blocks)
    (eq : b + blocks * i = c + blocks * j) : b = c ∧ i = j := by
  have h := congrArg (· % blocks) eq
  simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb, Nat.mod_eq_of_lt hc] at h
  subst c
  exact ⟨rfl, Nat.eq_of_mul_eq_mul_left (by omega) (Nat.add_left_cancel eq)⟩

end Fusion
