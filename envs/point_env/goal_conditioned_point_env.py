import numpy as np
from .point_env import PointEnv
from .utils.indexes import Colors
from ..maps.maps_index import MapsIndex


class GoalConditionedPointEnv(PointEnv):
    def __init__(self, map_name:str = MapsIndex.EMPTY.value, action_noise=1.0, reset_anywhere=True,
                 reachability_threshold=0.7, dense_reward=False, sg_pair=None):
        
        self.goal = None
        self.reachability_threshold = reachability_threshold
        self.dense_reward = dense_reward
        self.sg_pair = sg_pair
        if self.sg_pair is not None:
            self.goal = self.sg_pair[1].copy()
        super().__init__(map_name=map_name, action_noise=action_noise, reset_anywhere=reset_anywhere)

        

    def reset(self) -> tuple:
        """
        Return the initial state, and the selected goal.
        """
        
        if self.sg_pair is not None:
            r_start, r_goal = self.sg_pair
            self.goal = r_goal.copy()
            self.agent_state = r_start.copy()
            return self.agent_state, self.goal
        
        if self.map_name == MapsIndex.FOUR_ROOMS.value:
            # define start and goal pairs here
            # by default sg_pair_ix = 0
            self.goal = np.array([17, -17], dtype=np.float32) if not self.reset_anywhere else self._sample_empty_state().copy()
        elif self.map_name == MapsIndex.MEDIUM.value:
            self.goal = np.array([-8, -12], dtype=np.float32) if not self.reset_anywhere else self._sample_empty_state().copy()
        elif self.map_name == MapsIndex.HARD.value:
            self.goal = np.array([25, -12], dtype=np.float32) if not self.reset_anywhere else self._sample_empty_state().copy()
            # self.goal = self._sample_empty_state().copy()
        elif self.map_name in [MapsIndex.FOUR_ROOMS_PRIOR.value, MapsIndex.MEDIUM_PRIOR.value, MapsIndex.HARD_PRIOR.value]:
            self.goal = np.array([8, -6], dtype=np.float32) if not self.reset_anywhere else self._sample_empty_state().copy()
        else:
            # raise ValueError("GoalConditionedPointEnv: map_name not recognized.")
            self.goal = self._sample_empty_state().copy()
        return super().reset(), self.goal
        

    def reached(self, state=None, goal=None):
        """
        Return True if the goal is considered as reached according to the environment reachability threshold.
        The state used is the current agent state if the state parameter if left empty.
        The goal used id the current episode goal if the goal parameter is left empty.
        """
        state = self.agent_state.copy() if state is None else state
        goal = self.goal.copy() if goal is None else goal
        return np.linalg.norm(state - goal) < self.reachability_threshold

    def step(self, action):
        super().step(action)

        done = self.reached()
        if self.dense_reward:
            reward = - np.linalg.norm(self.agent_state - self.goal)
        else:
            reward = 0 if done else -1
        return self.agent_state.copy(), reward, done

    def render(self, ignore_rewards=True, ignore_goal=False, grid_size=10) -> np.ndarray:
        """
        Render the whole-grid human view (get view from super class then add the goal over the image)
        """
        img = super().render(ignore_rewards=ignore_rewards, grid_size=grid_size)
        if not ignore_goal:
            self.place_point(img, self.goal.copy(), Colors.GOAL.value)
        return img
    
    
