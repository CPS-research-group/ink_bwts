import math
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

from .simulator import Simulator

if TYPE_CHECKING:
    from .sampler import FDMSampler

@dataclass
class ValueStat:
    count: int = 0
    value: float = 0.0

    def add(self, v: float):
        self.count += 1
        self.value += (v - self.value) / self.count

class QNode:
    """Q-node stores value stats and lazily allocated V-node children."""
    def __init__(self, num_obs: int):
        self.value = ValueStat()
        self.children: List[Optional['VNode']] = [None] * num_obs

class VNode:
    """V-node stores value stats and eagerly allocated Q-node children."""
    def __init__(self, num_actions: int, num_obs: int):
        self.value = ValueStat()
        # Eagerly create QNode children (like C++)
        self.children: List[QNode] = [QNode(num_obs) for _ in range(num_actions)]


RolloutStep = Tuple[int, int, int, float, float, bool]

class BAMCPParams:
    def __init__(self):
        self.verbose = 0
        self.max_depth = 100
        self.num_simulations = 1000
        self.expand_count = 1
        self.exploration_constant = 1.0
        self.reuse_tree = False
        self.eps = 0.5
        self.loop_penalty = 0.0 # negative value discourages cycling during rollouts

class BAMCP:
    def __init__(self, simulator: Simulator, params: BAMCPParams, sampler: 'FDMSampler'):
        self.simulator = simulator
        self.params = params
        self.root = VNode(simulator.num_actions, simulator.num_states)
        self.S = simulator.num_states
        self.A = simulator.num_actions
        self.sampler = sampler
        # Q-learning for rollout policy
        self.Q = np.zeros((self.S, self.A), dtype=float)
        self.greedyA: List[List[int]] = [list(range(self.A)) for _ in range(self.S)]
        self.q_lr = 0.2
        self.tree_logger: Optional[Callable[[int, float], None]] = None
        self.transition_logger: Optional[Callable[[int, int, int, np.ndarray, int, float], None]] = None
        self.rollout_logger: Optional[Callable[[int, int, int, float, int, List[RolloutStep]], None]] = None
        self.blocked_actions: Dict[Tuple[int, int], bool] = {}

    def set_tree_logger(self, logger: Optional[Callable[[int, float], None]]):
        """Configure a callback for tracking root value during search."""
        self.tree_logger = logger

    def set_transition_logger(self, logger: Optional[Callable[[int, int, int, np.ndarray, int, float], None]]):
        """Log per-simulation sampled transitions (sim, state, action, probs, next state, q)."""
        self.transition_logger = logger

    def set_rollout_logger(self, logger: Optional[Callable[[int, int, int, float, int, List[RolloutStep]], None]]):
        """Log rollout trajectories (sim, state, depth, return, steps, path)."""
        self.rollout_logger = logger

    def update(self, s: int, a: int, sp: int, r: float):
        """Update posterior counts and Q-values from real environment transition."""
        # Update posterior (matches C++ Update)
        self.sampler.update_counts(s, a, sp)
        
        # Q-learning update for rollout policy
        best_next = self.greedyA[sp][0]
        td_target = r + self.simulator.discount * self.Q[sp, best_next]
        self.Q[s, a] += self.q_lr * (td_target - self.Q[s, a])
        
        # Update greedy action list
        q_row = self.Q[s]
        maxQ = np.max(q_row)
        self.greedyA[s] = [i for i in range(self.A) if q_row[i] >= maxQ - 1e-12]
        
        # Rebuild tree (C++ deletes and recreates unless ReuseTree)
        self.root = VNode(self.A, self.S)

    def select_action(self, current_state: int) -> int:
        """Run UCT search and return best action."""
        self.uct_search(current_state)
        return self._greedy_ucb(self.root, ucb=False, state=current_state)

    def _feasible_actions(self, state: Optional[int]) -> List[int]:
        if state is None:
            return list(range(self.A))
        feasible = [a for a in range(self.A) if not self.blocked_actions.get((state, a), False)]
        return feasible or list(range(self.A))

    def _greedy_ucb(self, vnode: VNode, ucb: bool, state: Optional[int] = None) -> int:
        """Select action greedily or with UCB bonus."""
        candidate_actions = self._feasible_actions(state)
        best_actions = []
        best_q = -float('inf')
        N = vnode.value.count
        logN = math.log(N + 1)
        
        for a in candidate_actions:
            qnode = vnode.children[a]
            q = qnode.value.value
            n = qnode.value.count
            
            if ucb:
                # FastUCB bonus
                if n == 0:
                    q += float('inf')
                else:
                    q += self.params.exploration_constant * math.sqrt(logN / n)
            
            if q >= best_q:
                if q > best_q:
                    best_actions.clear()
                best_q = q
                best_actions.append(a)
        
        return best_actions[np.random.randint(len(best_actions))]

    def _record_blocked_action(self, state: int, action: int, probs: np.ndarray):
        if state is None or probs is None:
            return
        stay_prob = probs[state]
        if stay_prob >= 1.0 - 1e-12:
            nonzero = np.count_nonzero(probs > 1e-12)
            if nonzero == 1:
                self.blocked_actions[(state, action)] = True

    def uct_search(self, state: int):
        """Run num_simulations UCT simulations, each with a fresh MDP sample."""
        for sim in range(1, self.params.num_simulations + 1):
            # Sample new MDP from posterior (matches C++ UCTSearch)
            mdp = self.sampler.sample_mdp()
            self._simulate_v(mdp, state, self.root, depth=0, sim_index=sim)
            if self.tree_logger and sim % 10 == 0 and self.root.value.count > 0:
                self.tree_logger(sim, self.root.value.value)

    def _simulate_v(self, mdp, state: int, vnode: VNode, depth: int, sim_index: int) -> float:
        """Simulate from a V-node (state node)."""
        action = self._greedy_ucb(vnode, ucb=True, state=state)
        
        if depth >= self.params.max_depth:
            return 0.0
        
        qnode = vnode.children[action]
        total = self._simulate_q(mdp, state, qnode, action, depth, sim_index)
        vnode.value.add(total)
        return total

    def root_children_summary(self):
        """Return basic stats for each root child Q-node."""
        summary = []
        for action, qnode in enumerate(self.root.children):
            summary.append(
                {
                    "action": action,
                    "value": qnode.value.value,
                    "count": qnode.value.count,
                }
            )
        return summary

    def _simulate_q(self, mdp, state: int, qnode: QNode, action: int, depth: int, sim_index: int) -> float:
        """Simulate from a Q-node (action node)."""
        # Step in sampled MDP
        current_q = qnode.value.value
        sp, r, terminal, probs = self._mdp_step_with_probs(mdp, state, action)
        if self.transition_logger:
            self.transition_logger(sim_index, state, action, probs, sp, current_q)
        
        # Get or create child V-node
        vnode = qnode.children[sp]
        if vnode is None and not terminal and qnode.value.count >= self.params.expand_count:
            vnode = VNode(self.A, self.S)
            qnode.children[sp] = vnode
        
        delayed = 0.0
        if not terminal:
            if vnode is not None:
                delayed = self._simulate_v(mdp, sp, vnode, depth + 1, sim_index)
            else:
                # Rollout with learned Q policy
                delayed = self._rollout(mdp, sp, depth + 1, sim_index)
        
        total = r + mdp.discount * delayed
        qnode.value.add(total)
        return total

    def _mdp_step_with_probs(self, mdp, state: int, action: int):
        """Step and also fetch the prob vector if available (LazyMDP)."""
        
        probs = mdp.get_transition_probs(state, action)
        sp, r, terminal = mdp.step(state, action)
        self._record_blocked_action(state, action, probs)
        return sp, r, terminal, probs

    def _rollout(self, mdp, state: int, depth: int, sim_index: int) -> float:
        """Epsilon-greedy rollout using learned Q-values."""
        total = 0.0
        discount = 1.0
        steps = 0
        start_state = state
        visited_counts = {state: 1}
        trajectory_steps: List[RolloutStep] = []
        
        while steps + depth < self.params.max_depth:
            # Epsilon-greedy action selection
            if np.random.rand() < self.params.eps:
                a = int(np.random.randint(self.A))
            else:
                # if not hasattr(mdp, "R"):
                greedy = self.greedyA[state]
                a = greedy[np.random.randint(len(greedy))]
                # else:
                # state_rewards = np.asarray(mdp.R[state], dtype=float)
                # a = int(np.argmax(state_rewards))
                
            
            sp, r, terminal = mdp.step(state, a)
            ######################
            # PENALTY FOR LOOPS
            penalty = 0.0
            if self.params.loop_penalty != 0.0:
                prior_visits = visited_counts.get(sp, 0)
                if prior_visits > 0:
                    penalty = self.params.loop_penalty
            total += discount * (r + penalty)
            # total += discount * r
            ######################
            trajectory_steps.append((state, a, sp, r, penalty, bool(terminal)))
            
            discount *= mdp.discount
            visited_counts[sp] = visited_counts.get(sp, 0) + 1
            state = sp
            steps += 1
            
            if terminal:
                break
        
        #####################
        # after rollout is state not equal to goal add heurisitc reward based on distance
        # if state != mdp.base.goal_state:
        #     heuristic_reward = -0.5 * mdp.base._octile_distance(mdp.base._state_to_coord(state), mdp.base._state_to_coord(mdp.base.goal_state))
        #     total += discount * heuristic_reward
        #####################
        
        if self.rollout_logger:
            self.rollout_logger(sim_index, start_state, depth, total, steps, trajectory_steps)
        
        return total
