import math
from typing import Tuple

class Simulator:
    def __init__(self, num_actions: int, num_states: int, discount: float = 1.0):
        self.num_actions = num_actions
        self.num_states = num_states
        self.discount = discount
        self.reward_range = 1.0
        self.T = None  # optional transitions
        self.R = None  # optional rewards
        self.rsas = False
        self.curr_cost = 0.0  # cumulative real-environment cost tracker

    def create_start_state(self) -> int:
        raise NotImplementedError

    def step(self, state: int, action: int) -> Tuple[int, float, bool]:
        raise NotImplementedError

    def validate(self, state: int) -> None:
        pass

    def select_random(self, state: int) -> int:
        import random
        return random.randrange(self.num_actions)

    def get_horizon(self, accuracy: float, undiscounted_horizon: int = 100) -> int:
        if self.discount == 1.0:
            return undiscounted_horizon
        return int(math.ceil(math.log(accuracy) / math.log(self.discount)))
