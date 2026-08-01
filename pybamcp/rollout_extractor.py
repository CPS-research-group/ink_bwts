"""Utilities for reading rollout trajectories dumped by pybamcp run logs."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

StateCoord = Tuple[int, int]
Trajectory = List[StateCoord]
RolloutCollection = List[Trajectory]


def read_rollout(step_dir: Path, step_index: int) -> RolloutCollection:
    """Return all rollouts for a given planning step.

    Each rollout file produced by ``--rolloutviz`` follows the naming pattern
    ``step_{step_index:03d}_sim_{sim_index:04d}.txt``. This loader scans the
    directory for matching files, parses their state coordinates, and returns a
    list of trajectories (each trajectory is a list of ``(row, col)`` tuples in
    visitation order).
    """

    if not step_dir.exists():
        raise FileNotFoundError(f"Rollout directory {step_dir} does not exist")

    prefix = f"step_{step_index:03d}_sim_"
    trajectories: RolloutCollection = []

    for file in sorted(step_dir.glob(f"{prefix}*.txt")):
        with file.open("r") as fh:
            lines = fh.readlines()
        if not lines:
            continue
        header = lines[0].strip()
        coord_lines = [ln.strip() for ln in lines[2:] if ln.strip()]
        path: Trajectory = []
        for line in coord_lines:
            parts = line.split()
            if len(parts) < 4:
                continue
            state_token = parts[1]
            next_token = parts[3]
            state = _parse_coord(state_token)
            next_state = _parse_coord(next_token)
            if state:
                path.append(state)
            if next_state:
                path.append(next_state)
        if path:
            trajectories.append(path)
    return trajectories


def filter_incomplete_rollouts(rollouts: RolloutCollection, goal_state: StateCoord) -> RolloutCollection:
    """Return only those rollouts that do not visit the goal state."""

    incomplete: RolloutCollection = []
    for traj in rollouts:
        if not traj:
            incomplete.append(traj)
            continue
        if goal_state not in traj:
            incomplete.append(traj)
    return incomplete


def _parse_coord(token: str) -> StateCoord | None:
    token = token.strip()
    if not (token.startswith("(") and token.endswith(")")):
        return None
    try:
        row_str, col_str = token[1:-1].split(",")
        return int(row_str), int(col_str)
    except ValueError:
        return None
