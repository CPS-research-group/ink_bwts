import numpy as np
from .simulator import Simulator

class Grid(Simulator):
    def __init__(self, L: int, discount: float):
        super().__init__(num_actions=4, num_states=L * L, discount=discount)
        self.L = L
        S = self.num_states
        A = self.num_actions
        self.R = np.zeros((S, A), dtype=float)
        self.R[S - 1, :] = 1.0
        self.rsas = False
        self.tc_success = 0.8

    def create_start_state(self) -> int:
        return 0

    def step(self, state: int, action: int):
        if np.random.rand() >= self.tc_success:
            if np.random.rand() < 0.5:
                action = (action + 1) % self.num_actions
            else:
                action = (action - 1) % self.num_actions
        L = self.L
        x = state // L
        y = state - L * x
        next_state = state
        if action == 0 and y < L - 1:
            next_state = x * L + (y + 1)
        elif action == 1 and x < L - 1:
            next_state = (x + 1) * L + y
        elif action == 2 and y > 0:
            next_state = x * L + (y - 1)
        elif action == 3 and x > 0:
            next_state = (x - 1) * L + y
        if x == L - 1 and y == L - 1:
            next_state = 0
        reward = float(self.R[state, action])
        terminal = False
        return next_state, reward, terminal
