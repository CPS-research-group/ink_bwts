import numpy as np


def generate_grid(hole_start: int, hole_size: int, size: int, START, GOAL):
    grid = np.zeros((size, size), dtype=int)
    grid[GOAL] = 0  # Mark the goal position
    grid[START] = 0  # Mark the start position
    wall_y = size // 2
    for x in range(size):
        if not (hole_start <= x < hole_start + hole_size):
            grid[wall_y, x] = 1
    return grid

def generate_configurations(size: int, START, GOAL):
    configs = []
    for hole_size in [1]:
        for hole_start in range(0, size - hole_size + 1):
            grid = generate_grid(hole_start, hole_size, size, START, GOAL)
            configs.append((hole_start, hole_size, grid))
    grids = [(i, grid) for i, (_, _, grid) in enumerate(configs)]
    return grids



# from typing import Tuple, List, Optional

# Coord = Tuple[int, int]  # (row, col)

# def _grid_with_single_hole(wall_y: int, hole_col: int, size: int,
#                            START: Coord, GOAL: Coord) -> np.ndarray:
#     """Build a size×size grid with a horizontal wall at wall_y and a 1-cell hole at hole_col."""
#     grid = np.zeros((size, size), dtype=int)

#     # Lay the wall then punch the single-cell hole
#     if 0 <= wall_y < size:
#         grid[wall_y, :] = 1
#         if 0 <= hole_col < size:
#             grid[wall_y, hole_col] = 0

#     # Ensure START/GOAL remain free even if they lie on the wall row
#     grid[START] = 0
#     grid[GOAL] = 0
#     return grid

# def grid_cofig_vary_ht_hole(size: int,
#                             START: Coord,
#                             GOAL: Coord,
#                             wall_rows: Optional[List[int]] = None) -> List[Tuple[int, np.ndarray]]:
#     """
#     Generate (id, grid) for all combinations of:
#       - wall_y in allowed rows (default: all rows excluding {0, size-1, START[0], GOAL[0]})
#       - hole_col in 0..size-1
#     Hole size is fixed at 1.
#     """
#     if wall_rows is None:
#         banned = {0, size - 1, START[0], GOAL[0]}
#         wall_rows = [r for r in range(size) if r not in banned]

#     grids: List[Tuple[int, np.ndarray]] = []
#     idx = 0
#     for wall_y in wall_rows:
#         for hole_col in range(size):
#             grid = _grid_with_single_hole(wall_y, hole_col, size, START, GOAL)
#             grids.append((idx, grid))
#             idx += 1
#     return grids

from typing import Tuple, List, Optional
import numpy as np

Coord = Tuple[int, int]  # (row, col)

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


from typing import List, Tuple, Optional
import numpy as np

def scalar_distance_to_prob(
    triples: List[Tuple[int, np.ndarray, float]],
    mode: str = "linear", bin_range: float = 1.0,  # {"softmax","linear","power","inverse"}
) -> List[Tuple[int, np.ndarray, float]]:
    """
    Convert (ix, grid, dist) -> (ix, grid, prob), with larger distance => smaller probability.
    Always returns a normalized distribution (sum ~= 1).

    modes:
      - "softmax" : score_i = exp(-(d_i)/tau)
      - "linear"  : score_i = (d_max - d_i)/d_max, then normalized
    """
    if not triples:
        raise ValueError("triples must be non-empty")

    tau = 1.0          # softmax temperature

    d = np.array([dist for _, _, dist in triples], dtype=float)
    n = len(d)

    # If all distances equal -> uniform
    if np.allclose(d, d[0]):
        p = np.ones(n, dtype=float) / n
        return [(ix, grid, float(pi)) for (ix, grid, _), pi in zip(triples, p)]

    # Raw scores per mode
    if mode == "softmax":
        tau = max(float(tau), 1e-12)
        logits = -d / tau
        logits -= logits.max()               # stability
        s = np.exp(logits)

    elif mode == "linear":
        dmin, dmax = float(np.min(d)), float(np.max(d))
        range = dmax - dmin
        if range <= 0.0:
            s = np.ones(n, dtype=float)
        else:
            s = 1.0 + np.floor((dmax - d) / bin_range) 
            
    else:
        raise ValueError("mode must be one of {'softmax','linear','power','inverse','logistic','threshold','rank'}")

    # Normalize -> probabilities
    p = s / float(np.sum(s))
    p = np.clip(p, 0.0, 1.0)
    
    # Smooth towards uniform
    # smooth = 1.0  # smoothing factor 0: uniform, 1: original
    # p = smooth * p + (1-smooth)/n

    # assert sum of p is 1 or close to 1
    assert np.isclose(np.sum(p), 1.0, atol=1e-6), f"Probabilities do not sum to 1: got {np.sum(p)}"
    
    return [(ix, grid, float(pi)) for (ix, grid, _), pi in zip(triples, p)]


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
