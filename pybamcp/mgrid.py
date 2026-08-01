import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .simulator import Simulator


Coord = Tuple[int, int]
GridTuple = Tuple[int, np.ndarray]


## grid with single wall and variable hole position
def _grid_with_single_hole(
    size: int,
    START: Coord,
    GOAL: Coord,
    *,
    orientation: str,          # "horizontal" or "vertical"
    wall_index: int,           # row (if horizontal) or col (if vertical)
    hole_index: int            # col (if horizontal) or row (if vertical)
) -> np.ndarray:
    """
    Build a size×size grid with a single wall (horizontal or vertical) and a 1-cell hole.
    START/GOAL are always cleared.
    """
    grid = np.zeros((size, size), dtype=int)

    if orientation == "horizontal":
        grid[wall_index, :] = 1
        grid[wall_index, hole_index] = 0
    elif orientation == "vertical":
        grid[:, wall_index] = 1
        grid[hole_index, wall_index] = 0
    else:
        raise ValueError("orientation must be 'horizontal' or 'vertical'")

    # Ensure START/GOAL are always free
    grid[START] = 0
    grid[GOAL]  = 0
    return grid

## grid with variable wall position and variable hole position
def grid_config_vary_wall_hole(
    size: int,
    START: Coord,
    GOAL: Coord,
    *,
    orientation: str = "horizontal",
    wall_indices: Optional[List[int]] = None
) -> List[Tuple[int, np.ndarray]]:
    """
    Generate (id, grid) for all (wall_index, hole_index) pairs.

    orientation:
        - "horizontal": wall_index is a row, hole_index iterates over columns.
        - "vertical"  : wall_index is a column, hole_index iterates over rows.
        - "both"      : do both horizontal and vertical.
    """
    if orientation not in {"horizontal", "vertical", "both"}:
        raise ValueError("orientation must be 'horizontal', 'vertical', or 'both'")

    def _make(orient: str, start_idx=0) -> List[Tuple[int, np.ndarray]]:
        if wall_indices is None:
            if orient == "horizontal":
                banned = {START[0], GOAL[0]}
            else:  # vertical
                banned = {START[1], GOAL[1]}
            wi = [i for i in range(size) if i not in banned]
        else:
            wi = wall_indices

        grids: List[Tuple[int, np.ndarray]] = []
        idx = start_idx
        for wall_idx in wi:
            for hole_idx in range(size):
                grid = _grid_with_single_hole(
                    size, START, GOAL,
                    orientation=orient,
                    wall_index=wall_idx,
                    hole_index=hole_idx
                )
                grids.append((idx, grid))
                idx += 1
        return grids

    if orientation == "both":
        hgrid = _make("horizontal", start_idx=0)
        vgrid = _make("vertical", start_idx=len(hgrid))
        return hgrid + vgrid
    else:
        return _make(orientation)

## grid with variable wall position and variable hole position, along with axis distance
def grid_config_vary_wall_hole_dist(
    size: int,
    START: Coord,
    GOAL: Coord,
    *,
    orientation: str = "horizontal",
    wall_indices: Optional[List[int]] = None
) -> List[Tuple[int, np.ndarray, float]]:
    """
    Generate (id, grid, axis_dist) where axis_dist is a SINGLE scalar:
      - horizontal wall at row w: axis_dist = |START[0] - w|
      - vertical   wall at col w: axis_dist = |START[1] - w|
    """
    if orientation not in {"horizontal", "vertical", "both"}:
        raise ValueError("orientation must be 'horizontal', 'vertical', or 'both'")

    def _make(orient: str, start_idx=0) -> List[Tuple[int, np.ndarray, float]]:
        if wall_indices is None:
            banned = {START[0], GOAL[0]} if orient == "horizontal" else {START[1], GOAL[1]}
            wi = [i for i in range(size) if i not in banned]
        else:
            wi = wall_indices

        out: List[Tuple[int, np.ndarray, float]] = []
        idx = start_idx
        for wall_idx in wi:
            for hole_idx in range(size):
                grid = _grid_with_single_hole(
                    size, START, GOAL,
                    orientation=orient,
                    wall_index=wall_idx,
                    hole_index=hole_idx
                )
                axis_dist = abs(START[0] - wall_idx) if orient == "horizontal" else abs(START[1] - wall_idx)
                out.append((idx, grid, float(axis_dist)))
                idx += 1
        return out

    if orientation == "both":
        h = _make("horizontal", start_idx=0)
        v = _make("vertical",   start_idx=500)
        return h + v
    elif orientation == "horizontal":
        return _make(orientation)
    else:  # vertical
        return _make(orientation, start_idx=500)



def _ensure_goal(size: int, goal: Optional[Coord]) -> Coord:
    if goal is not None:
        return goal
    last = size - 1
    return (last, last)


def load_grid_configs(
    *,
    size: int = 10,
    start: Coord = (0, 0),
    goal: Optional[Coord] = None,
    orientation: str = "horizontal",
) -> List[GridTuple]:
    """Return (ix, grid) configs for the requested mini-grid orientation."""
    resolved_goal = _ensure_goal(size, goal)
    return grid_config_vary_wall_hole(
        size,
        START=start,
        GOAL=resolved_goal,
        orientation=orientation,
    )


def load_grid_config_by_index(
    ix: int,
    *,
    size: int = 10,
    start: Coord = (0, 0),
    goal: Optional[Coord] = None,
    orientation: str = "horizontal",
) -> GridTuple:
    """Return (ix, grid) for the requested configuration index."""
    configs = load_grid_configs(
        size=size,
        start=start,
        goal=goal,
        orientation=orientation,
    )
    for grid_ix, grid in configs:
        if grid_ix == ix:
            return grid_ix, grid
    raise ValueError(f"No grid configuration with index {ix} for orientation '{orientation}'.")


class MiniGrid(Simulator):
    """Episodic grid world with 8-connected moves and cost-based rewards."""

    ACTION_DELTAS: Sequence[Tuple[int, int]] = (
        (1, 0),   # down
        (-1, 0),  # up
        (0, 1),   # right
        (0, -1),  # left
        (1, 1),   # down-right
        (1, -1),  # down-left
        (-1, 1),  # up-right
        (-1, -1), # up-left
    )
    ACTION_COSTS: Sequence[float] = (
        1.0,
        1.0,
        1.0,
        1.0,
        math.sqrt(2.0),
        math.sqrt(2.0),
        math.sqrt(2.0),
        math.sqrt(2.0),
    )
    ACTION_NAMES: Sequence[str] = (
        "D",
        "U",
        "R",
        "L",
        "DR",
        "DL",
        "UR",
        "UL",
    )

    def __init__(
        self,
        grid_config: np.ndarray,
        *,
        start: Coord,
        goal: Coord,
        discount: float,
        use_rewpot: bool = True,
    ) -> None:
        grid = np.array(grid_config, dtype=int)
        if grid.ndim != 2:
            raise ValueError("grid_config must be a 2-D array")
        rows, cols = grid.shape
        num_states = rows * cols
        super().__init__(num_actions=len(self.ACTION_DELTAS), num_states=num_states, discount=discount)
        self.grid = grid
        self.rows = rows
        self.cols = cols
        self.start_coord = tuple(start)
        self.goal_coord = tuple(goal)
        self.start_state = self._coord_to_state(self.start_coord)
        self.goal_state = self._coord_to_state(self.goal_coord)
        self.goal_reward = 10.0
        self.curr_cost = 0.0
        self.use_reward_potential = bool(use_rewpot)
        self._potentials = self._compute_potential_grid() if self.use_reward_potential else None
        if self.use_reward_potential:
            self.R = self._build_reward_matrix_with_potential()
        else:
            self.R = self._build_reward_matrix_without_potential()
        self.rsas = False

        if self.grid[self.start_coord] == 1 or self.grid[self.goal_coord] == 1:
            raise ValueError("start or goal located inside an obstacle")

    def _build_reward_matrix_with_potential(self) -> np.ndarray:
        if self._potentials is None:
            raise RuntimeError("Potential grid not initialized for reward shaping")
        rewards = np.zeros((self.num_states, self.num_actions), dtype=float)
        for state in range(self.num_states):
            current = self._state_to_coord(state)
            current_phi = self._potentials[current]
            for action, delta in enumerate(self.ACTION_DELTAS):
                candidate = (current[0] + delta[0], current[1] + delta[1])
                blocked = not self._can_move(current, candidate)
                if blocked:
                    candidate = current
                next_phi = self._potentials[candidate]
                reaches_goal = candidate == self.goal_coord
                shaped_reward = -self.ACTION_COSTS[action]  + current_phi -  self.discount*next_phi
                if blocked:
                    shaped_reward -= 0.0
                if reaches_goal:
                    shaped_reward += self.goal_reward
                rewards[state, action] = shaped_reward
        return rewards

    def _build_reward_matrix_without_potential(self) -> np.ndarray:
        # rewards = np.zeros((self.num_states, self.num_actions), dtype=float)
        # for state in range(self.num_states):
        #     current = self._state_to_coord(state)
        #     for action, delta in enumerate(self.ACTION_DELTAS):
        #         candidate = (current[0] + delta[0], current[1] + delta[1])
        #         if not self._can_move(current, candidate):
        #             candidate = current
        #         reward = -self.ACTION_COSTS[action]
        #         if candidate == self.goal_coord:
        #             reward += self.goal_reward
        #         rewards[state, action] = reward
        # return rewards
        raise NotImplementedError("Reward matrix without potential shaping is Commented out.")

    def _coord_to_state(self, coord: Coord) -> int:
        r, c = coord
        return r * self.cols + c

    def _state_to_coord(self, state: int) -> Coord:
        if not 0 <= state < self.num_states:
            raise ValueError(f"state {state} out of bounds for grid with {self.num_states} states")
        r, c = divmod(state, self.cols)
        return (r, c)

    def _can_move(self, current: Coord, nxt: Coord) -> bool:
        nr, nc = nxt
        if not (0 <= nr < self.rows and 0 <= nc < self.cols):
            return False
        if self.grid[nr, nc] == 1:
            return False
        dr = nr - current[0]
        dc = nc - current[1]
        if dr != 0 and dc != 0:
            if self.grid[current[0], nc] == 1 and self.grid[nr, current[1]] == 1:
                return False
        return True

    def create_start_state(self) -> int:
        return self.start_state

    def step(self, state: int, action: int):
        if not 0 <= action < self.num_actions:
            raise ValueError(f"action {action} is invalid for MiniGrid")
        if state == self.goal_state:
            print('entering here? why calling step on goal state?')
            exit()
            return self.goal_state, 0, True

        current = self._state_to_coord(state)
        dr, dc = self.ACTION_DELTAS[action]
        candidate = (current[0] + dr, current[1] + dc)
        if not self._can_move(current, candidate):
            candidate = current

        next_state = self._coord_to_state(candidate)
        self.curr_cost += self.ACTION_COSTS[action]
        reward = float(self.R[state, action])
        terminal = next_state == self.goal_state
        return next_state, reward, terminal

    @staticmethod
    def _octile_distance(src: Coord, dst: Coord) -> float:
        dr = abs(src[0] - dst[0])
        dc = abs(src[1] - dst[1])
        return max(dr, dc) + (math.sqrt(2) - 1.0) * min(dr, dc)

    def _compute_potential_grid(self) -> np.ndarray:
        potentials = np.zeros((self.rows, self.cols), dtype=float)
        for r in range(self.rows):
            for c in range(self.cols):
                potentials[r, c] = self._octile_distance((r, c), self.goal_coord)
        return potentials

    def action_name(self, action: int) -> str:
        """Return the human-readable direction name for an action index."""
        if not 0 <= action < len(self.ACTION_NAMES):
            raise ValueError(f"action {action} is invalid for MiniGrid")
        return self.ACTION_NAMES[action]

