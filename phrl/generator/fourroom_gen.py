import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as patches
import random
from collections import deque


from typing import Tuple, List, Optional
import numpy as np

Coord = Tuple[int, int]  # (row, col)

def original_4rooms_env_11():
    grid = np.zeros((11, 11), dtype=int)

    # Horizontal wall at y = mid
    
    grid[5, :] = 1
    grid[:, 5] = 1

    # Create holes in the walls
    grid[5, 2] = 0  # Hole in horizontal wall
    grid[5, 8] = 0  # Hole in horizontal wall
    grid[2, 5] = 0  # Hole in vertical wall
    grid[8, 5] = 0  # Hole in vertical wall

    return grid

def original_4rooms_env_21():
    grid = np.zeros((21, 21), dtype=int)

    grid[10, :] = 1
    grid[:, 10] = 1

    # Create holes in the walls
    grid[10, 4:6] = 0  # Hole in horizontal wall
    grid[10, 15:17] = 0  # Hole in horizontal wall
    grid[4:6, 10] = 0  # Hole in vertical wall
    grid[15:17, 10] = 0  # Hole in vertical wall

    return grid


# !this one makes sure the smallest size if 6x6
def get_bbox_new(current_knowledge, planner, start, goal, min_size=8):
    """
    Returns:
        clipped              : np.ndarray subgrid (x_min:x_max+1, y_min:y_max+1)  # remember: grid[x, y]
        (x_offset, y_offset) : top-left origin of the subgrid in the original grid (x,y)
        start_rel            : start in clipped coordinates (x,y)
        goal_rel             : goal in clipped coordinates (x,y)
    Notes:
        - Enforces a minimum crop of (min_size x min_size) whenever the grid allows (no padding).
        - Preserves the grid[x, y] slicing convention used in the original code.
    """
    path, _ = planner.a_star(current_knowledge, start, goal, allow_corner_cut=False)
    if not path:
        path = [start]

    current_knowledge = current_knowledge.copy()  # copy to avoid modifying original

    H, W = current_knowledge.shape[:2]  # H = number of y rows, W = number of x cols
    xs, ys = zip(*path)
    x_min = max(0, min(xs))
    x_max = min(W - 1, max(xs))
    y_min = max(0, min(ys))
    y_max = min(H - 1, max(ys))

    def expand_and_shift(min_i, max_i, axis_len, target):
        """Expand [min_i, max_i] to at least 'target' length within [0, axis_len-1]."""
        cur = max_i - min_i + 1
        target = min(max(cur, target), axis_len)  # cannot exceed axis length

        if cur >= target:
            return min_i, max_i

        need = target - cur
        left = need // 2
        right = need - left

        new_min = max(0, min_i - left)
        new_max = min(axis_len - 1, max_i + right)

        # If still short due to hitting edges, shift to achieve as close to target as possible.
        cur = new_max - new_min + 1
        if cur < target:
            deficit = target - cur
            if new_min == 0:
                new_max = min(axis_len - 1, new_max + deficit)
            elif new_max == axis_len - 1:
                new_min = max(0, new_min - deficit)

        return new_min, new_max

    # Enforce minimum width/height (subject to bounds)
    x_min, x_max = expand_and_shift(x_min, x_max, W, min_size)
    y_min, y_max = expand_and_shift(y_min, y_max, H, min_size)

    # Clip grid (remember: grid[x, y])
    clipped = current_knowledge[x_min:x_max + 1, y_min:y_max + 1]

    # Offsets (origin of the clipped frame) — in (x,y)
    offset = (x_min, y_min)

    # Remap start/goal into clipped frame
    sx, sy = start
    gx, gy = goal
    start_rel = (sx - offset[0], sy - offset[1])
    goal_rel  = (gx - offset[0], gy - offset[1])

    return clipped, offset, start_rel, goal_rel



def get_bbox(current_knowledge, planner, start, goal):
    """
    Returns:
        clipped          : np.ndarray subgrid (y_min:y_max+1, x_min:x_max+1)
        (x_offset, y_offset): top-left origin of the subgrid in the original grid
        start_rel        : start in clipped coordinates
        goal_rel         : goal in clipped coordinates
    """
    path, _ = planner.a_star(current_knowledge, start, goal, allow_corner_cut=False)
    if not path:
        return None, None, None, None

    current_knowledge = current_knowledge.copy() # copy to ovoid modifying original

    H, W = current_knowledge.shape[:2]
    xs, ys = zip(*path)
    x_min = max(0, min(xs))
    x_max = min(W - 1, max(xs))
    y_min = max(0, min(ys))
    y_max = min(H - 1, max(ys))

    # increase bbox by 1 in all directions (if possible)
    # if x_min > 0:         x_min -= 1
    # if x_max < W - 1:     x_max += 1
    # if y_min > 0:         y_min -= 1
    # if y_max < H - 1:     y_max += 1
    # Clip grid (remember: grid[x, y])
    clipped = current_knowledge[x_min:x_max+1, y_min:y_max+1]

    # Offsets (origin of the clipped frame)
    offset = (x_min, y_min)

    # Remap start/goal into clipped frame
    sx, sy = start
    gx, gy = goal
    start_rel = (sx - offset[0], sy - offset[1])
    goal_rel  = (gx - offset[0], gy - offset[1])

    return clipped, offset, start_rel, goal_rel


##~ Generate hypothesis for 4-rooms environment ~##
## grid with single wall and variable hole position
def _grid_with_single_hole(
    grid,
    blank_canvas,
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
    if orientation == "horizontal":
        grid[wall_index, :] = 1
        if blank_canvas[wall_index, hole_index] == 0:
            grid[wall_index, hole_index] = 0
    elif orientation == "vertical":
        grid[:, wall_index] = 1
        if blank_canvas[hole_index, wall_index] == 0:
            grid[hole_index, wall_index] = 0
    else:
        raise ValueError("orientation must be 'horizontal' or 'vertical'")

    # Ensure START/GOAL are always free
    grid[START] = 0
    grid[GOAL]  = 0
    return grid

##############
##############
# ~ wall configuration global (printed in main)
wall_index = [1, 2, 5, 9]
hole_interval = {1: 1, 2: 2, 5: 2, 9: 2}
env_weight = {0: 'height', 1: 1, 2: 1, 5: 1, 9: 1}
hole_cap = 11
##############
##############

## grid with variable wall position and variable hole position, along with axis distance
def generate_beliefs(
    current_knowledge_bbox,
    START: Coord,
    GOAL: Coord,
    planner=None):
    """
    Generate (id, grid, axis_dist) where axis_dist is a SINGLE scalar:
    - Size is (h, w) tuple
      - horizontal wall at row w: axis_dist = |START[0] - w|
      - vertical   wall at col w: axis_dist = |START[1] - w|
    """
    blank_canvas = np.zeros_like(current_knowledge_bbox) # empty shape
    height, width = blank_canvas.shape
    #! change weight based on height and width
    if env_weight[0] == 'height':
        env_weight[0] = height
    elif env_weight[0] == 'width':
        env_weight[0] = width
    elif env_weight[0] == 'h+w':
        env_weight[0] = height + width
    
    # horizontal wall index is start from current x and do + wall index and - wall index and keep which ever feasible ignoring start and goal x
    wall_index_horizontal = []
    for k in wall_index:
        for x in [START[0] - k, START[0] + k]:   # inclusive of both sides
            if 0 <= x < height and x not in (START[0], GOAL[0], 0, height-1): # ignore start, goal and border walls
                wall_index_horizontal.append(x)
    

    wall_index_vertical = []
    for k in wall_index:
        for y in [START[1] - k, START[1] + k ]:   # inclusive of both sides
            if 0 <= y < width and y not in (START[1], GOAL[1], 0, width-1): # ignore start, goal and border walls
                wall_index_vertical.append(y)

    # empty_p = height   # works: max possible distance
    empty_p = env_weight[0]   # max possible distance
    empty_hypo = [(0, blank_canvas.copy(), empty_p)]  # id, grid, axis_dist
    empty_bw = [(0, current_knowledge_bbox.copy(), empty_p)]  # id, grid, axis_dist

    horizontal_hypo = []
    horizontal_bw = []
    idx = 1
    for wall_idx in wall_index_horizontal:
        for hole_idx in range(0, min(hole_cap, width), hole_interval[abs(wall_idx-START[0])]):
            bw = _grid_with_single_hole(
                current_knowledge_bbox.copy(), current_knowledge_bbox,
                START, GOAL,
                orientation="horizontal",
                wall_index=wall_idx,
                hole_index=hole_idx
            )
            path1, _ = planner.a_star(bw, START, GOAL, allow_corner_cut=False)
            path2, _ = planner.a_star(bw, START, (wall_idx, hole_idx), allow_corner_cut=False)
            if path1 and path2:

                hypo = _grid_with_single_hole(
                    blank_canvas.copy(), blank_canvas,
                START, GOAL,
                orientation="horizontal",
                wall_index=wall_idx,
                hole_index=hole_idx)

                horizontal_bw.append((idx, bw, env_weight[abs(wall_idx-START[0])]))
                horizontal_hypo.append((idx, hypo, env_weight[abs(wall_idx-START[0])]))

                idx += 1
    
    vertical_hypo = []
    vertical_bw = []
    idx = 500 # vertical start from 500 (easy to manage in bwts)
    for wall_idx in wall_index_vertical:
        for hole_idx in range(0, min(hole_cap, height), hole_interval[abs(wall_idx-START[1])]):
            bw = _grid_with_single_hole(
                current_knowledge_bbox.copy(), current_knowledge_bbox,
                START, GOAL,
                orientation="vertical",
                wall_index=wall_idx,
                hole_index=hole_idx
            )
            path1, _ = planner.a_star(bw, START, GOAL, allow_corner_cut=False)
            path2, _ = planner.a_star(bw, START, (hole_idx, wall_idx), allow_corner_cut=False)
            if path1 and path2:

                hypo = _grid_with_single_hole(
                    blank_canvas.copy(), blank_canvas,
                START, GOAL,
                orientation="vertical",
                wall_index=wall_idx,
                hole_index=hole_idx)

                vertical_bw.append((idx, bw, env_weight[abs(wall_idx-START[1])]))
                vertical_hypo.append((idx, hypo, env_weight[abs(wall_idx-START[1])]))

                idx += 1



    return empty_hypo + horizontal_hypo + vertical_hypo, empty_bw + horizontal_bw + vertical_bw



def normalize_probs_grids(
    triples: List[Tuple[int, np.ndarray, float]]
) -> List[Tuple[int, np.ndarray, float]]:
    """
    Take (ix, grid, prob) tuples and normalize the prob values so they sum to 1.
    If the sum is 0, return uniform distribution.
    """
    if not triples:
        return []

    probs = np.array([p for _, _, p in triples], dtype=float)
    total = probs.sum()

    # if sum is close to 1 already, return as is
    if np.isclose(total, 1.0, atol=1e-6):
        return triples

    if total <= 0.0:
        # fallback: uniform distribution
        # raise Warning("All probabilities are zero or negative; need uniform distribution?")
        n = len(triples)
        norm_probs = np.ones(n, dtype=float) / n
    else:
        norm_probs = probs / total

    return [(ix, grid, float(p)) for (ix, grid, _), p in zip(triples, norm_probs)]
