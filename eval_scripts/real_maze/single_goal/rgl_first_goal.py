#!/usr/bin/env python3
"""Aggregate first-goal stats for RGL checkpoints.

Given an environment and map name, this script looks for
PROJECT_PATH/outputs/till_first_goal/<env>/<map>/RGL/simulation_*/first_goal.txt
files, collects the scalar recorded in each file, and prints publication-ready
statistics (mean and standard error) across all available simulations.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

from configs.config import PROJECT_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env",
        default="point_maze",
        help="Environment name under outputs/till_first_goal (default: point_maze)",
    )
    parser.add_argument(
        "--map",
        default="four_rooms",
        help="Map name under env directory (default: four_rooms)",
    )
    parser.add_argument(
        "--agent",
        default="RGL",
        help="Agent directory to inspect (default: RGL)",
    )
    parser.add_argument(
        "--filename",
        default="first_goal.txt",
        help="Filename containing the scalar metric (default: first_goal.txt)",
    )
    parser.add_argument(
        "--time-filename",
        default="simulation_time.txt",
        help="Filename containing the simulation runtime metric (default: simulation_time.txt)",
    )
    return parser.parse_args()


def collect_values(base_dir: Path, filename: str) -> List[float]:
    values: List[float] = []
    if not base_dir.exists():
        raise FileNotFoundError(f"Missing directory: {base_dir}")

    for sim_dir in sorted(base_dir.glob("simulation_*")):
        if not sim_dir.is_dir():
            continue
        metric_path = sim_dir / filename
        if not metric_path.exists():
            continue
        with metric_path.open("r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            continue
        first_entry = raw.split()[0]  # Only consider the first whitespace-delimited value.
        try:
            values.append(float(first_entry))
        except ValueError:
            raise ValueError(f"Non-numeric content in {metric_path}: {first_entry}")
    return values


def summarize(values: List[float]) -> Tuple[float, float]:
    if not values:
        raise ValueError("No valid first-goal metrics found.")
    mean = float(np.mean(values))
    stderr = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, stderr


def main() -> None:
    args = parse_args()
    base_dir = Path(PROJECT_PATH) / "outputs" / "till_first_goal" / args.env / args.map / args.agent
    values = collect_values(base_dir, args.filename)
    mean, stderr = summarize(values)

    time_values = collect_values(base_dir, args.time_filename)
    mean_time, stderr_time = summarize(time_values)

    summary_lines = [
        "=== RGL First-Goal Summary ===",
        f"Source directory : {base_dir}",
        f"Metric file      : {args.filename}",
        f"Simulations used : {len(values)}",
        f"Average steps    : {mean:.2f}",
        f"Std. error       : {stderr:.2f}",
        f"Average run time : {mean_time:.2f}",
        f"Std. error (time): {stderr_time:.2f}",
        "===============================",
    ]
    for line in summary_lines:
        print(line)

    summary_dir = Path(PROJECT_PATH) / "logs" / "submission" / args.env / args.map / "rgl_first_goal"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))


if __name__ == "__main__":
    main()
