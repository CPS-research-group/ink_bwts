import argparse
import csv
import time
import numpy as np

from contextlib import contextmanager
from pathlib import Path

from .bamcp import BAMCPParams
from .experiment import Experiment
from .mgrid import MiniGrid, load_grid_configs
from .sampler import LazySFDMSampler, LazyHNGBSampler


def _copy_numpy_state(state):
    kind, keys, pos, has_gauss, cached_gaussian = state
    return (kind, keys.copy(), pos, has_gauss, cached_gaussian)


@contextmanager
def _scoped_numpy_state(state):
    saved_state = np.random.get_state()
    np.random.set_state(_copy_numpy_state(state))
    try:
        yield
    finally:
        np.random.set_state(saved_state)




def _build_params(env: MiniGrid, args) -> BAMCPParams:
    ROLLOUT_MAX_STEPS = 100
    ROLLOUT_MAX_STEPS_ACC = 0.01

    params = BAMCPParams()
    params.verbose = 0
    params.exploration_constant = args.MCTSEC
    params.num_simulations = args.K
    params.max_depth = env.get_horizon(
        accuracy=ROLLOUT_MAX_STEPS_ACC,
        undiscounted_horizon=ROLLOUT_MAX_STEPS,
    )
    params.eps = args.MCTSEPS
    # print("Using BAMCP parameters:")
    # print(f"  exploration_constant = {params.exploration_constant}")
    # print(f"  num_simulations = {params.num_simulations}")
    # print(f"  max_depth = {params.max_depth}")
    # print(f"  eps = {params.eps}")
    return params


def _make_sampler(env: MiniGrid, args):
    if args.SAMPLER == "lfsd":
        # return LazySFDMSampler(
        #     S=env.num_states,
        #     A=env.num_actions,
        #     alpha=args.SFDMalpha,
        #     beta=args.SFDMbeta,
        #     base=env,
        # )
        raise NotImplementedError("Lazy SFDM sampler is currently disabled.")
    return LazyHNGBSampler(base=env, method=args.HNGBmethod)


def _solve_grid(grid_ix: int, grid_config, args, start, goal):
    env = MiniGrid(
        grid_config=grid_config,
        start=start,
        goal=goal,
        discount=args.gamma,
        use_rewpot=args.use_rewpot,
    )
    sampler = _make_sampler(env, args)
    params = _build_params(env, args)
    exp = Experiment(real=env, simulator=env, params=params, sampler=sampler)
    start_ts = time.time()
    trajectory = exp.run(T=args.T)
    elapsed = time.time() - start_ts
    total_reward = float(sum(reward for (_, _, _, reward, _) in trajectory))
    total_cost = float(env.curr_cost)
    return total_reward, total_cost, len(trajectory), elapsed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Solve every MiniGrid configuration for a given size/orientation",
    )
    parser.add_argument("--size", type=int, default=10)
    parser.add_argument("--orientation", choices=("horizontal", "vertical", "both"), default="horizontal")
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--MCTSEC", type=float, default=5.0)
    parser.add_argument("--K", type=int, default=1000)
    parser.add_argument("--T", type=int, default=200)
    parser.add_argument("--SAMPLER", type=str, choices=("lfsd", "lngb"), default="lngb")
    parser.add_argument("--SFDMalpha", type=float, default=0.2)
    parser.add_argument("--SFDMbeta", type=float, default=2.0)
    parser.add_argument("--HNGBmethod", type=str, choices=("dirichlet", "det_local", "det_global"), default="dirichlet", help="Transition sampling method for Lazy HNGB sampler")
    parser.add_argument("--MCTSEPS", type=float, default=0.2)
    parser.add_argument("--rewpot", dest="use_rewpot", action="store_true", help="Use potential-shaped rewards in MiniGrid runs")
    parser.add_argument("--no-rewpot", dest="use_rewpot", action="store_false", help="Use base step-cost rewards in MiniGrid runs")
    parser.add_argument(
        "--np-save",
        type=str,
        default="total_costs.npy",
        help="Path to save the numpy array of total costs (set empty string to skip)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="grid_metrics.csv",
        help="Path to write per-grid metrics (set empty string to skip)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="out",
        help="Directory to store CSV and numpy outputs",
    )
    parser.set_defaults(use_rewpot=True)
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    base_seed_state = np.random.get_state()

    start = (0, 0)
    goal = (9, 9)

    configs = load_grid_configs(size=args.size, start=start, goal=goal, orientation=args.orientation)
    if not configs:
        raise RuntimeError("No grid configurations generated. Check size/orientation settings.")

    sampler_label = (
        f"Lazy SFDM(alpha={args.SFDMalpha}, beta={args.SFDMbeta})"
        if args.SAMPLER == "lfsd"
        else f"Lazy HNGB(method={args.HNGBmethod})"
    )
    basic_config_line = (
        f"Config -> K={args.K}, grids={len(configs)}, T={args.T}, sampler={sampler_label}, "
        f"gamma={args.gamma}, reward={'potential' if args.use_rewpot else 'cost-only'}"
    )
    print(basic_config_line)

    total_costs = []
    total_rewards = []
    total_durations = []
    records = []

    print(
        f"Evaluating {len(configs)} grid configurations (size={args.size}, orientation={args.orientation})"
    )

    timeout_count = 0

    for grid_ix, grid_config in configs:
        with _scoped_numpy_state(base_seed_state):
            reward, cost, steps, duration = _solve_grid(grid_ix, grid_config, args, start, goal)
        total_costs.append(cost)
        total_rewards.append(reward)
        total_durations.append(duration)
        records.append({
            "grid_ix": grid_ix,
            "steps": steps,
            "reward": reward,
            "cost": cost,
            "time_sec": duration,
        })
        if cost > args.T:
            timeout_count += 1
            print(
                f"Grid {grid_ix:03d}: steps={steps:3d}, total_reward={reward:.4f}, total_cost={cost:.4f}, time={duration:.2f}s -> timeout"
            )
        else:
            print(
                f"Grid {grid_ix:03d}: steps={steps:3d}, total_reward={reward:.4f}, total_cost={cost:.4f}, time={duration:.2f}s"
            )

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = Path(args.log_dir) / f"grid_runs_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    info_lines = [
        "MiniGrid Runner Configuration",
        "==============================",
        "Info Summary: Final Run",
        f"Timestamp: {timestamp}",
        f"Grid size: {args.size}",
        f"Orientation: {args.orientation}",
        f"Start: {start}",
        f"Goal: {goal}",
        f"Total grids: {len(configs)}",
        f"Gamma: {args.gamma}",
        f"K (simulations): {args.K}",
        f"Horizon T: {args.T}",
        f"MCTS exploration constant: {args.MCTSEC}",
        f"MCTS epsilon: {args.MCTSEPS}",
        f"Sampler: {sampler_label} (flag={args.SAMPLER})",
        f"Reward shaping: {'potential' if args.use_rewpot else 'cost-only'}",
        f"Seed: {args.seed}",
        f"NPY output: {args.np_save or 'disabled'}",
        f"CSV output: {args.csv or 'disabled'}",
    ]
    if args.SAMPLER == "lngb":
        info_lines.insert(info_lines.index(f"Sampler: {sampler_label} (flag={args.SAMPLER})") + 1, f"HNGB method: {args.HNGBmethod}")
    if args.SAMPLER == "lfsd":
        info_lines.append(f"SFDM alpha: {args.SFDMalpha}")
        info_lines.append(f"SFDM beta: {args.SFDMbeta}")

    cost_array = np.array(total_costs, dtype=float)
    masked_costs = cost_array[cost_array <= args.T]
    if args.np_save:
        np.save(output_dir / args.np_save, cost_array)
        print(f"Stored total cost array to {output_dir / args.np_save}")

    if args.csv:
        csv_path = output_dir / args.csv
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["grid_ix", "steps", "reward", "cost", "time_sec"])
            writer.writeheader()
            writer.writerows(records)
        print(f"Wrote per-grid metrics to {csv_path}")

    avg_cost = float(np.mean(masked_costs)) if masked_costs.size else float("nan")
    avg_reward = float(np.mean(total_rewards)) if total_rewards else float("nan")
    avg_time = float(np.mean(total_durations)) if total_durations else float("nan")

    summary_lines = [
        "",
        "=== Summary ===",
        f"Average total cost over {len(total_costs)} grids: {avg_cost:.4f}",
        f"Timeout count (cost > {args.T}): {timeout_count}",
        f"Average total reward over {len(total_rewards)} grids: {avg_reward:.4f}",
        f"Average solve time per grid: {avg_time:.2f}s",
    ]
    print("\n".join(summary_lines))
    info_path = output_dir / "info.txt"
    info_path.write_text("\n".join(info_lines + summary_lines[1:]) + "\n")

    return avg_cost


if __name__ == "__main__":
    main()
