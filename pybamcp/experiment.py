import numpy as np
from typing import Callable, List, Optional, Sequence, Tuple
from .bamcp import BAMCP, BAMCPParams, VNode, RolloutStep
from .simulator import Simulator
from .sampler import FDMSampler

TransitionLogger = Callable[[int, int, int, int, float, Optional[float]], None]
TreeLoggerFactory = Callable[[int], Optional[Callable[[int, float], None]]]
TransitionLoggerFactory = Callable[[int], Optional[Callable[[int, int, int, np.ndarray, int, float], None]]]
RolloutLoggerFactory = Callable[[int], Optional[Callable[[int, int, int, float, int, List[RolloutStep]], None]]]
TreeVizFactory = Callable[[int], Optional[Callable[[int, VNode], None]]]
RootStatsLogger = Callable[[int, Sequence[dict]], None]

class Experiment:
    def __init__(self, real: Simulator, simulator: Simulator, params: BAMCPParams, sampler: FDMSampler):
        self.real = real
        self.simulator = simulator
        self.params = params
        self.sampler = sampler

    def run(
        self,
        T: int,
        on_transition: Optional[TransitionLogger] = None,
        tree_logger_factory: Optional[TreeLoggerFactory] = None,
        on_root_stats: Optional[RootStatsLogger] = None,
        transition_logger_factory: Optional[TransitionLoggerFactory] = None,
        rollout_logger_factory: Optional[RolloutLoggerFactory] = None,
        tree_viz_factory: Optional[TreeVizFactory] = None,
    ) -> List[Tuple[int, int, float]]:
        trajectory: List[Tuple[int, int, float]] = []
        mcts = BAMCP(self.simulator, self.params, self.sampler)
        if hasattr(self.real, "curr_cost"):
            self.real.curr_cost = 0.0
        state = self.real.create_start_state()
        for step in range(T):
            if tree_logger_factory is not None:
                mcts.set_tree_logger(tree_logger_factory(step))
            else:
                mcts.set_tree_logger(None)
            if transition_logger_factory is not None:
                mcts.set_transition_logger(transition_logger_factory(step))
            else:
                mcts.set_transition_logger(None)
            if rollout_logger_factory is not None:
                mcts.set_rollout_logger(rollout_logger_factory(step))
            else:
                mcts.set_rollout_logger(None)
            if tree_viz_factory is not None:
                tree_viz_callback = tree_viz_factory(step)
            else:
                tree_viz_callback = None
            action = mcts.select_action(state)
            if on_root_stats is not None:
                on_root_stats(step, mcts.root_children_summary())
            if tree_viz_callback is not None:
                tree_viz_callback(state, mcts.root)
            
            next_state, reward, terminal = self.real.step(state, action)
     
            trajectory.append((state, action, next_state, reward, getattr(self.real, "curr_cost", None)))
            
            if on_transition is not None:
                curr_cost = getattr(self.real, "curr_cost", None)
                on_transition(step, state, action, next_state, reward, curr_cost)
                print(f"Step {step}: state {state}, action {self.real.action_name(action)}, next_state {next_state}, curr_cost {getattr(self.real, 'curr_cost', None):.2f}")
            mcts.update(state, action, next_state, reward)
            
            state = next_state
            if terminal:
                break
            
            
            
        mcts.set_tree_logger(None)
        mcts.set_transition_logger(None)
        mcts.set_rollout_logger(None)
        return trajectory
