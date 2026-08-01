import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
from .simulator import Simulator

@dataclass
class SampledMDP(Simulator):
    """Eagerly sampled MDP with full transition matrix."""
    base: Simulator
    T_samp: np.ndarray

    def __init__(self, base: Simulator, T_samp: np.ndarray):
        super().__init__(base.num_actions, base.num_states, base.discount)
        self.base = base
        self.T = T_samp
        self.R = base.R
        self.rsas = base.rsas

    def create_start_state(self) -> int:
        return self.base.create_start_state()

    def step(self, state: int, action: int):
        probs = self.T[state, action]
        next_state = int(np.random.choice(self.num_states, p=probs))
        reward = float(self.R[state, action]) if not self.rsas else float(self.R[state, action, next_state])
        terminal = False
        return next_state, reward, terminal

    def get_transition_probs(self, state: int, action: int) -> np.ndarray:
        return self.T[state, action]


class LazyMDP(Simulator):
    """Lazily sampled MDP - samples transitions on-demand and caches them."""
    
    def __init__(self, base: Simulator, transition_sampler):
        super().__init__(base.num_actions, base.num_states, base.discount)
        self.base = base
        self.R = base.R
        self.rsas = base.rsas
        self.transition_sampler = transition_sampler
        self._cache: Dict[Tuple[int, int], np.ndarray] = {}
       
    
    def create_start_state(self) -> int:
        return self.base.create_start_state()
    
    def step(self, state: int, action: int):
        key = (state, action)
        if key not in self._cache:
            # Sample transition distribution for this (s,a) on first visit
            self._cache[key] = self.transition_sampler.sample_transition(state, action)
        
        probs = self._cache[key]
        next_state = int(np.random.choice(self.num_states, p=probs))
        reward = float(self.R[state, action]) if not self.rsas else float(self.R[state, action, next_state])
        terminal = False
        return next_state, reward, terminal

    def get_transition_probs(self, state: int, action: int) -> np.ndarray:
        key = (state, action)
        if key not in self._cache:
            self._cache[key] = self.transition_sampler.sample_transition(state, action)
        return self._cache[key]


class TransitionSampler:
    """Base class for sampling transition distributions."""
    
    def sample_transition(self, s: int, a: int) -> np.ndarray:
        """Sample P(s'|s,a) and return as probability vector."""
        raise NotImplementedError

## this sampled full MDP and return it
class FDMSampler:
    """Eager FDM sampler - samples full MDP."""
    
    def __init__(self, S: int, A: int, alpha_mean: float = 0.0, base: Optional[Simulator] = None):
        self.S = S
        self.A = A
        self.alpha_mean = alpha_mean if alpha_mean > 0 else 1.0 / max(1, S)
        self.counts = np.zeros((S, A, S), dtype=np.int64)
        self.base = base

    def update_counts(self, s: int, a: int, sp: int):
        self.counts[s, a, sp] += 1

    def reset(self):
        self.counts[:] = 0

    def sample_mdp(self) -> SampledMDP:
        alpha = np.full((self.S, self.A, self.S), self.alpha_mean, dtype=float)
        params = alpha + self.counts
        T_samp = np.zeros_like(params, dtype=float)
        for s in range(self.S):
            for a in range(self.A):
                T_samp[s, a] = np.random.dirichlet(params[s, a])
        return SampledMDP(self.base, T_samp)



class SFDMTransitionSampler(TransitionSampler):
    """Sparse FDM transition sampler - samples over active set."""
    
    def __init__(self, S: int, A: int, alpha: float, beta: float, counts: np.ndarray):
        self.S = S
        self.A = A
        self.alpha = alpha
        self.beta = beta
        self.counts = counts
    
    def _active_set(self, s: int, a: int) -> List[int]:
        nonzero = np.flatnonzero(self.counts[s, a])
        k = int(max(1, min(self.S, round(self.beta))))
        active = list(nonzero)
        if len(active) < k:
            candidates = np.setdiff1d(np.arange(self.S), nonzero, assume_unique=False)
            if len(candidates) > 0:
                add_n = min(k - len(active), len(candidates))
                extra = np.random.choice(candidates, size=add_n, replace=False)
                active.extend(int(x) for x in extra)
        if not active:
            active = [int(np.random.randint(self.S))]
        return active
    
    def sample_transition(self, s: int, a: int) -> np.ndarray:
        active = self._active_set(s, a)
        params = self.alpha + self.counts[s, a, active].astype(float)
        probs_active = np.random.dirichlet(params)
        probs = np.zeros(self.S, dtype=float)
        probs[active] = probs_active
        return probs


class LazySFDMSampler:
    """Lazy SFDM sampler - samples transitions on-demand (FACT=3)."""
    
    def __init__(self, S: int, A: int, alpha: float = 0.2, beta: float = 2.0, base: Optional[Simulator] = None):
        self.S = S
        self.A = A
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.counts = np.zeros((S, A, S), dtype=np.int64)
        self.base = base

    def update_counts(self, s: int, a: int, sp: int):
        self.counts[s, a, sp] += 1

    def reset(self):
        self.counts[:] = 0

    def sample_mdp(self) -> LazyMDP:
        transition_sampler = SFDMTransitionSampler(self.S, self.A, self.alpha, self.beta, self.counts)
        return LazyMDP(self.base, transition_sampler)


class HNGBTransitionSampler(TransitionSampler):
    """Neighbourhood sampler with configurable transition sampling methods."""

    SUPPORTED_METHODS = ("dirichlet", "det_local", "det_global")

    # DEFAULT_SPECIAL_NAMES = {"U", "D", "UL", "UR", "DL", "DR"} # Horizontal wall: moves which encounters walls more often
    # DEFAULT_SPECIAL_NAMES = {"L", "R", "UL", "UR", "DL", "DR"} # Vertical wall: moves which encounters walls more often
    DEFAULT_SPECIAL_NAMES = {"L", "R", "UL", "UR", "DL", "DR", "U", "D"} # Both wall orientations: moves which encounters walls more often

    def __init__(
        self,
        base: Simulator,
        special_move_alpha: float = 0.0,
        special_stay_alpha: float = 0.0,
        default_move_alpha: float = 0.0,
        default_stay_alpha: float = 0.0,
        special_names: Optional[set] = None,
        method: str = "dirichlet",
        prob_type=0
        
    ):
        self.base = base
        self.S = base.num_states
        self.action_deltas = getattr(base, "ACTION_DELTAS", None)
        action_names = getattr(base, "ACTION_NAMES", None)
        if self.action_deltas is None or action_names is None:
            raise ValueError("LazyHNGBSampler requires base simulator with ACTION_DELTAS and ACTION_NAMES")
        self.rows = getattr(base, "rows", None)
        self.cols = getattr(base, "cols", None)
        if self.rows is None or self.cols is None:
            raise ValueError("LazyHNGBSampler requires 'rows' and 'cols' on the base simulator")
        selected = special_names or self.DEFAULT_SPECIAL_NAMES
        self.special_indices = {idx for idx, name in enumerate(action_names) if name in selected}

        self.active_sets: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.counts = np.zeros((self.S, base.num_actions, 2), dtype=np.int64)
        self.special_move_alpha = float(special_move_alpha)
        self.special_stay_alpha = float(special_stay_alpha)
        self.default_move_alpha = float(default_move_alpha)
        self.default_stay_alpha = float(default_stay_alpha)

        self.known_wall_row = None  # type: Optional[int]
        self.detected_wall_grid = np.zeros((self.rows, self.cols))  # grid to mark known wall blocks
        self.visited_states = set()
        method_norm = method.lower()
        if method_norm not in self.SUPPORTED_METHODS:
            raise ValueError(f"HNGBTransitionSampler method must be one of {self.SUPPORTED_METHODS}, got '{method}'")
        self.sample_method = method_norm
        self.prob_type = prob_type  # type of probability assignment in alphas

    # return the next state, None state if move is not feasible
    def _candidate_next_state(self, state: int, action: int) -> int:
        """Get candidate next state for (s,a), None if action leads outside grid."""
        r, c = self.base._state_to_coord(state)
        dr, dc = self.action_deltas[action]
        nr, nc = r + dr, c + dc

        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            return self.base._coord_to_state((nr, nc)) # if next_state is inside grid
        return None # if next_state is outside grid

    def _active_pair(self, state: int, action: int) -> Tuple[int, int]:
        """Get active (next_state, stay_state) pair for (s,a).
        If the action leads outside grid, next_state is None and stay_state is state itself.
        """
        key = (state, action)
        if key not in self.active_sets:
            next_state = self._candidate_next_state(state, action)
            self.active_sets[key] = (next_state, state)
        return self.active_sets[key]


    def sample_transition(self, s: int, a: int) -> np.ndarray:
        if self.sample_method == 'dirichlet':
            return self._sample_transition_dirichlet(s, a)
        if self.sample_method == 'det_local':
            return self._sample_transition_det_local(s, a)
        if self.sample_method == 'det_global':
            return self._sample_transition_det_global(s, a)
        raise RuntimeError(f"Unsupported sampling method '{self.sample_method}'")

    # with dirichlet sampling
    def _sample_transition_dirichlet(self, s: int, a: int) -> np.ndarray:
        next_state, stay_state = self._active_pair(s, a)
        probs = np.zeros(self.S, dtype=float)
        if next_state is None: # this at border states
            probs[stay_state] = 1.0
            return probs
        
        move_count, stay_count = self.counts[s, a]
        # assert either move_count or stay_count is zero not both cant be non zero simultaneously
        assert not (move_count > 0 and stay_count > 0), "Both move_count and stay_count cannot be non-zero simultaneously"

        # For Visited States (Deterministic Next/Stay)
        if move_count > 0 and stay_count == 0:
            probs[next_state] = 1.0
            return probs
        elif stay_count > 0 and move_count == 0:
            probs[stay_state] = 1.0
            # assert there is actualy a wall block in the detected wall grid
            r, c = self.base._state_to_coord(s)
            dr, dc = self.action_deltas[a]
            nr, nc = r + dr, c + dc
            if 0 < nr < self.rows - 1 and 0 <= nc < self.cols:
                assert self.detected_wall_grid[nr, nc] == 1, "Inconsistent wall detection!"
            return probs

        if a in self.special_indices:
            alpha_move = self.special_move_alpha + self.counts[s, a, 0]
            alpha_stay = self.special_stay_alpha + self.counts[s, a, 1]
        else:
            alpha_move = self.default_move_alpha + self.counts[s, a, 0]
            alpha_stay = self.default_stay_alpha + self.counts[s, a, 1]
        dirichlet_sample = np.random.dirichlet(np.array([alpha_move, alpha_stay], dtype=float))
        probs[next_state] = dirichlet_sample[0]
        probs[stay_state] = dirichlet_sample[1]
        return probs

    
    def _alphas(self, s: int, a: int):
        if a in self.special_indices:
            if self.prob_type == 0:
                move_prior = np.random.uniform(0.4, 0.7) #np.random.uniform(0.4, 0.7)
            elif self.prob_type == 1:
                move_prior = np.random.uniform(0.9, 1.0) #np.random.uniform(0.6, 0.9)
            elif self.prob_type == 2:
                move_prior = 1.0
            else:
                raise ValueError("Invalid prob_type")
        else:
            if self.prob_type == 0:
                move_prior = np.random.uniform(0.9, 1.0) #np.random.uniform(0.9, 1.0)
            elif self.prob_type == 1:
                move_prior = np.random.uniform(0.98, 1.0) #np.random.uniform(0.4, 0.7)
            elif self.prob_type == 2:
                move_prior = 1.0
            else:
                raise ValueError("Invalid prob_type")

        stay_prior = 1.0 - move_prior
        return (move_prior, stay_prior)
        


    # with hard counts (deterministic)
    def _sample_transition_det_local(self, s: int, a: int) -> np.ndarray:
        next_state, stay_state = self._active_pair(s, a)
        probs = np.zeros(self.S, dtype=float)

        if next_state is None: # BORDER STATE ONLY
            probs[stay_state] = 1.0
            return probs

        move_count, stay_count = self.counts[s, a]
        # assert either move_count or stay_count is zero not both cant be non zero simultaneously
        assert not (move_count > 0 and stay_count > 0), "Both move_count and stay_count cannot be non-zero simultaneously"

        # For Visited States (Deterministic Next/Stay)
        if move_count > 0 and stay_count == 0:
            probs[next_state] = 1.0
            # assert there is actualy no wall block in the detected wall grid
            r, c = self.base._state_to_coord(s)
            dr, dc = self.action_deltas[a]
            nr, nc = r + dr, c + dc
            if 0 < nr < self.rows - 1 and 0 <= nc < self.cols:
                assert self.detected_wall_grid[nr, nc] == 0, "Inconsistent Probability Assignment!"
            return probs
        elif stay_count > 0 and move_count == 0:
            probs[stay_state] = 1.0
            # assert there is actualy a wall block in the detected wall grid
            r, c = self.base._state_to_coord(s)
            dr, dc = self.action_deltas[a]
            nr, nc = r + dr, c + dc
            if 0 < nr < self.rows - 1 and 0 <= nc < self.cols:
                assert self.detected_wall_grid[nr, nc] == 1, "Inconsistent Probability Assignment!"
            return probs

        # For Never Visited States (in real experience), use priors
        p_move, p_stay = self._alphas(s, a)
        probs[next_state] = p_move
        probs[stay_state] = p_stay
        return probs


    def _sample_transition_det_global(self, s: int, a: int) -> np.ndarray:
        probs = np.zeros(self.S, dtype=float)
        next_state, stay_state = self._active_pair(s, a)

        # FOR BORDER STATES: Stay with prob 1
        if next_state is None:
            probs[stay_state] = 1.0
            return probs
        
        # Already visited this (s,a) pair
        move_count, stay_count = self.counts[s, a]
        if move_count > stay_count:
            probs[next_state] = 1.0
            return probs
            
        elif stay_count > move_count:
            probs[stay_state] = 1.0
            return probs
        # -------------------------------
        # Case 1: Wall row already known
        # -------------------------------
        if self.known_wall_row is not None:
            # If attempting to enter the known wall row
            r, c = self.base._state_to_coord(s)
            dr, dc = self.action_deltas[a]
            nr, nc = r + dr, c + dc
            # unvisited (in real-world) (s,a) pair where move_count == stay_count == 0
            assert move_count == 0 and stay_count == 0, "Conflict in counts!"   
            # Interacting with wall row
            if nr == self.known_wall_row:
                assert (move_count == 0 or stay_count == 0), "Conflict in wall row detection!"
                # never visited this state before and moving into wall row
                if r==nr: # already on wall row
                    # for R, L
                    assert self.base.action_name(a) in {"R", "L"}, "On wall row but action not horizontal!"
                    probs[stay_state] = np.random.uniform(0.8, 1.0) # horizontal move on wall row not allowed
                    probs[next_state] = 1.0 - probs[stay_state]
                    
                else:
                    # for others
                    assert self.base.action_name(a) in {"U", "D", "UL", "UR", "DL", "DR"}, "Not on wall row but action horizontal!"
                    # count number of wall blocks detected in this row
                    wall_blocks_in_row = int(np.sum(self.detected_wall_grid[nr, :]))
                    free_blocks_in_row = self.cols - wall_blocks_in_row
                    # there will be only one opening in the wall row
                    p_move = np.clip(
                                np.round(1.0 / free_blocks_in_row + np.random.uniform(0.0, 0.1), 2),
                                0.0, 0.70
                            )

                    # p_move = np.random.uniform(0.1, 0.4)
                    # print('Estimated p_move into wall row:', p_move)
                    p_stay = 1.0 - p_move
                    probs[stay_state] = p_stay
                    probs[next_state] = p_move
            # not interacting with wall row  
            else:
                # Not interacting with wall row → guaranteed free motion
                # probs[next_state] = np.random.uniform(0.4, 1.0)
                # probs[stay_state] = 1.0 - probs[next_state]
                p_move, p_stay = self._alphas(s, a)
                probs[next_state] = p_move
                probs[stay_state] = p_stay
            
            assert np.isclose(np.sum(probs), 1.0), f"Probs do not sum to 1: {probs}"
            return probs
       
        # -----------------------------------
        # Case 2: Wall row not yet discovered use default priors
        # -----------------------------------
        # Otherwise use original movement priors
        p_move, p_stay = self._alphas(s, a)
        probs[next_state] = p_move
        probs[stay_state] = p_stay
        return probs


    def update_counts(self, s: int, a: int, sp: int):
        next_state, stay_state = self._active_pair(s, a)
        # mark visited states
        self.visited_states.add(s)
        
        if sp == next_state:
            self.counts[s, a, 0] += 1
        elif sp == stay_state: # did not move
            self.counts[s, a, 1] += 1
            if next_state is not None:
                # if agent did not move and the next_state is feasible (next_state None means the state is outside of grid)
                # need to update wall detection here:
                r, c = self.base._state_to_coord(s)
                dr, dc = self.action_deltas[a]
                nr, nc = r + dr, c + dc
                if 0 < nr < self.rows - 1 and 0 <= nc < self.cols:
                    if self.known_wall_row is None:
                        self.known_wall_row = nr
                        # print('Discovered wall row at:', self.known_wall_row)
                    ## Need to keep current mapping of wall blocks (map known till now)
                    self.detected_wall_grid[nr, nc] = 1
                    # print(self.detected_wall_grid)
                    # print probability of current state action pair leading to wall

               
    def reset_counts(self):
        self.counts.fill(0)


class LazyHNGBSampler:
    """Lazy sampler with static neighbour/stay outcome pairs."""

    def __init__(
        self,
        base: Simulator,
        special_move_alpha: float = 0.6,
        special_stay_alpha: float = 0.4,
        default_move_alpha: float = 0.9,
        default_stay_alpha: float = 0.1,
        special_names: Optional[set] = None,
        method: str = "dirichlet",
        prob_type=0
    ):
        self.base = base
        self.method = method.lower()
        self.transition_sampler = HNGBTransitionSampler(
            base=base,
            special_move_alpha=special_move_alpha,
            special_stay_alpha=special_stay_alpha,
            default_move_alpha=default_move_alpha,
            default_stay_alpha=default_stay_alpha,
            special_names=special_names,
            method=method,
            prob_type=prob_type
        )

    def sample_mdp(self) -> LazyMDP:
        return LazyMDP(self.base, self.transition_sampler)

    def update_counts(self, s: int, a: int, sp: int):
        self.transition_sampler.update_counts(s, a, sp)

    def reset(self):
        self.transition_sampler.reset_counts()
