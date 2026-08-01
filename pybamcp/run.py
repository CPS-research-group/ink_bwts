import argparse
import numpy as np
from pathlib import Path
import time

from .grid import Grid
from .mgrid import MiniGrid, load_grid_config_by_index
from .sampler import LazySFDMSampler, LazyHNGBSampler
from .bamcp import BAMCPParams
from .experiment import Experiment
from .tree_viz import render_tree_pdf

TREE_VIZ_NODE_LIMIT = 20


class RunLogger:
    def __init__(
        self,
        log_path: Path,
        csv_path: Path,
        state_formatter=None,
        action_formatter=None,
    ):
        self.log_path = log_path
        self.csv_path = csv_path
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self._log_fh = self.log_path.open("w")
        self._csv_fh = self.csv_path.open("w")
        self._log_fh.write(f"Run log created {timestamp}\n\n")
        self._csv_fh.write("run,step,state,action,next_state,reward,curr_cost\n")
        self._last_step_logged = False
        self._format_state = state_formatter or (lambda s: str(s))
        self._format_action = action_formatter or (lambda a: str(a))

    def log_configuration(self, lines):
        self._log_fh.write("=== Configuration ===\n")
        for line in lines:
            self._log_fh.write(line + "\n")
        self._log_fh.write("\n")
        self._log_fh.flush()

    def start_run(self, run_index: int):
        self._log_fh.write(f"=== Run {run_index} ===\n")
        self._log_fh.flush()
        self._last_step_logged = False

    def log_transition(
        self,
        run_index: int,
        step_index: int,
        state: int,
        action: int,
        next_state: int,
        reward: float,
        curr_cost: float,
    ):
        if self._last_step_logged:
            self._log_fh.write("-------\n")
        state_repr = self._format_state(state)
        action_repr = self._format_action(action)
        next_state_repr = self._format_state(next_state)
        self._log_fh.write(
            f"[Run {run_index}][Step {step_index}] state={state_repr}, action={action_repr}, next_state={next_state_repr}, reward={reward:.4f}, curr_cost={curr_cost:.4f}\n"
        )
        self._log_fh.flush()
        self._last_step_logged = True
        self._csv_fh.write(
            f"{run_index},{step_index},{state_repr},{action_repr},{next_state_repr},{reward},{curr_cost}\n"
        )
        self._csv_fh.flush()

    def log_root_children(self, run_index: int, step_index: int, children_stats):
        self._log_fh.write(f"[Run {run_index}][Step {step_index}] root_children:\n")
        for child in children_stats:
            action_repr = self._format_action(child["action"])
            value = child.get("value", 0.0)
            count = child.get("count", 0)
            self._log_fh.write(
                f"  action={action_repr}, value={value:.6f}, visits={count}\n"
            )
        self._log_fh.flush()

    def log_mcts_transition(
        self,
        run_index: int,
        step_index: int,
        sim_index: int,
        state: int,
        action: int,
        probs,
        next_state: int,
        q_value: float,
    ):
        state_repr = self._format_state(state)
        action_repr = self._format_action(action)
        next_state_repr = self._format_state(next_state)
        if probs is not None:
            probs_entries = [
                f"{self._format_state(idx)}: {p:.3f}"
                for idx, p in enumerate(probs)
                if p > 1e-6
            ]
            probs_str = " | ".join(probs_entries) if probs_entries else "unknown"
        else:
            probs_str = "unknown"
        self._log_fh.write(
            f"[Run {run_index}][Step {step_index}] MCTS sim={sim_index} state={state_repr}, action={action_repr}, next={next_state_repr}, q={q_value:.6f}, probs=[{probs_str}]\n"
        )
        self._log_fh.flush()

    def log_rollout(
        self,
        run_index: int,
        step_index: int,
        sim_index: int,
        start_state: int,
        depth: int,
        total_return: float,
        steps: int,
        trajectory,
    ):
        state_repr = self._format_state(start_state)
        traj_len = len(trajectory) if trajectory is not None else 0
        self._log_fh.write(
            f"[Run {run_index}][Step {step_index}] MCTS sim={sim_index} rollout start={state_repr}, depth={depth}, steps={steps}, traj_len={traj_len}, return={total_return:.6f}\n"
        )
        self._log_fh.flush()

    def make_tree_logger(self, run_index: int, step_index: int):
        def _logger(simulation_index: int, root_value: float):
            self._log_fh.write(
                f"[Run {run_index}][Step {step_index}] sim={simulation_index}, root_value={root_value:.6f}\n"
            )
            self._log_fh.flush()

        return _logger

    def close(self):
        self._log_fh.write("\n")
        self._log_fh.flush()
        self._log_fh.close()
        self._csv_fh.flush()
        self._csv_fh.close()


def main():
    parser = argparse.ArgumentParser(description="pybamcp runner")
    parser.add_argument("--BAMCP", action="store_true")
    parser.add_argument("--ENV", type=str, choices=("grid", "mgrid"), default="mgrid")
    parser.add_argument("--gamma", type=float, default=0.96)  # C++ default
    parser.add_argument("--seed", type=int, default=10)  # C++ default
    parser.add_argument("--MCTSEC", type=float, default=5.0)  # C++ default
    parser.add_argument("--K", type=int, default=1000)  # C++ default
    parser.add_argument("--N", type=int, default=1)
    parser.add_argument("--T", type=int, default=200)
    parser.add_argument("--f", type=str, default='bamcp_trial')
    parser.add_argument("--SAMPLER", type=str, choices=("lfsd", "lngb"), default="lngb")
    parser.add_argument("--SFDMalpha", type=float, default=0.2)
    parser.add_argument("--SFDMbeta", type=float, default=2.0)
    parser.add_argument("--HNGBmethod", type=str, choices=("dirichlet", "det_local", "det_global"), default="det_local", help="Transition sampling method for Lazy HNGB sampler")
    parser.add_argument("--MCTSEPS", type=float, default=0.2)
    parser.add_argument("--ix", type=int, default=0)
    parser.add_argument("--treeviz", dest="treeviz", action="store_true", help="Store a PDF of the BAMCP tree after each step")
    parser.add_argument("--no-treeviz", dest="treeviz", action="store_false", help="Disable tree visualization export")
    parser.add_argument("--rolloutviz", dest="rolloutviz", action="store_true", help="Store each rollout trajectory as a per-simulation text file")
    parser.add_argument("--no-rolloutviz", dest="rolloutviz", action="store_false", help="Disable rollout trajectory export")


    parser.add_argument("--verbose", dest="verbose", action="store_true")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false")
    parser.add_argument("--rewpot", dest="use_rewpot", action="store_true", help="Use potential-shaped rewards in MiniGrid")
    parser.add_argument("--no-rewpot", dest="use_rewpot", action="store_false", help="Use base step-cost rewards in MiniGrid")
    parser.set_defaults(verbose=True, use_rewpot=True, treeviz=True, rolloutviz=True)


    args = parser.parse_args()
    np.random.seed(args.seed)

    if args.ENV == "grid":
        # env = Grid(L=5, discount=args.gamma)
        # env_name = "Grid-5x5"
        # ROLLOUT_MAX_STEPS = 1000
        # ROLLOUT_MAX_STEPS_ACC = 0.01
        raise NotImplementedError("Grid 5x5 environment is not implemented in this runner.")
    elif args.ENV == "mgrid":
        MGRID_INDEX = args.ix
        
        start = (0, 0)
        goal = (9, 9)

        _, grid_config = load_grid_config_by_index(
            MGRID_INDEX,
            size=10,
            start=start,
            goal=goal,
            orientation="horizontal",
        )
        
        env = MiniGrid(
            grid_config=grid_config,
            start=start,
            goal=goal,
            discount=args.gamma,
            use_rewpot=args.use_rewpot,
        )
        env_name = "MiniGrid"
        ROLLOUT_MAX_STEPS = 100
        ROLLOUT_MAX_STEPS_ACC = 0.01
        
    else:
        raise ValueError("Unsupported ENV. Choose 'grid' or 'mgrid'.")

    if args.SAMPLER == "lfsd":
        sampler = LazySFDMSampler(
            S=env.num_states,
            A=env.num_actions,
            alpha=args.SFDMalpha,
            beta=args.SFDMbeta,
            base=env,
        )
        sampler_name = "Lazy SFDM"
        sampler_details = f"alpha={args.SFDMalpha}, beta={args.SFDMbeta}"
    else:
        sampler = LazyHNGBSampler(base=env, method=args.HNGBmethod, prob_type=1)
        sampler_name = "Lazy HNGB"
        sampler_details = f"method={args.HNGBmethod} | move_prob=0.99/0.9, stay_prob=0.01/0.1"

    params = BAMCPParams()
    params.verbose = int(args.verbose)
    params.exploration_constant = args.MCTSEC
    params.num_simulations = args.K
    params.max_depth = env.get_horizon(accuracy=ROLLOUT_MAX_STEPS_ACC, undiscounted_horizon=ROLLOUT_MAX_STEPS)
    params.eps = args.MCTSEPS

    exp = Experiment(real=env, simulator=env, params=params, sampler=sampler)

    out_dir = Path(__file__).parent / "bamcp_runs"
    out_dir.mkdir(exist_ok=True)

    base_candidate = Path(args.f).stem if args.f else env_name.replace(" ", "_").lower()
    base_name = base_candidate or "run"
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / f"{base_name}_{timestamp}"
    run_dir.mkdir(exist_ok=True)
    log_path = run_dir / "run.log"
    csv_path = run_dir / "trajectory.csv"
    tree_viz_dir = None
    if args.treeviz:
        tree_viz_dir = run_dir / "tree_viz"
        tree_viz_dir.mkdir(exist_ok=True)
    rollout_viz_dir = None
    if args.rolloutviz:
        rollout_viz_dir = run_dir / "rollout_viz"
        rollout_viz_dir.mkdir(exist_ok=True)

    def _state_formatter(state: int):
        if hasattr(env, "_state_to_coord"):
            coord = env._state_to_coord(state)
            if isinstance(coord, tuple) and len(coord) == 2:
                return f"({coord[0]},{coord[1]})"
            return str(coord)
        return str(state)

    def _action_formatter(action: int):
        if hasattr(env, "action_name"):
            return env.action_name(action)
        return str(action)

    def _write_rollout_file(
        out_dir: Path,
        step_index: int,
        sim_index: int,
        start_state: int,
        depth: int,
        total_return: float,
        steps: int,
        trajectory,
    ):
        filename = out_dir / f"step_{step_index:03d}_sim_{sim_index:04d}.txt"
        with filename.open("w") as fh:
            fh.write(
                (
                    f"step={step_index}, sim={sim_index}, start={_state_formatter(start_state)}, "
                    f"depth={depth}, steps={steps}, return={total_return:.6f}\n\n"
                )
            )
            if not trajectory:
                fh.write("No rollout transitions recorded.\n")
                return
            fh.write("idx state action next_state reward penalty terminal\n")
            for idx, (state, action, next_state, reward, penalty, terminal) in enumerate(trajectory):
                fh.write(
                    (
                        f"{idx:03d} {_state_formatter(state)} {_action_formatter(action)} "
                        f"{_state_formatter(next_state)} {reward:.6f} {penalty:.6f} {int(terminal)}\n"
                    )
                )

    logger = None
    try:
        logger = RunLogger(
            log_path=log_path,
            csv_path=csv_path,
            state_formatter=_state_formatter,
            action_formatter=_action_formatter,
        )

        config_lines = [
            f"Environment : {env_name} (ENV={args.ENV}, S={env.num_states}, A={env.num_actions}, gamma={args.gamma})",
            f"Sampler     : {sampler_name} (SAMPLER={args.SAMPLER}, {sampler_details})",
            f"Planner     : K={args.K}, T={args.T}, N={args.N}, MCTSEC={args.MCTSEC}, eps={args.MCTSEPS}, MAX_DEPTH={params.max_depth}",
            f"Seed        : {args.seed}",
            f"Verbose     : {args.verbose}",
            f"Reward Type : {'potential' if args.use_rewpot else 'cost-only'}",
            f"Rollout Viz : {args.rolloutviz}",
        ]
        if args.SAMPLER == "lngb":
            config_lines.insert(2, f"HNGB method: {args.HNGBmethod}")

        # Run experiments
        print("Starting experiments...")
        print("Configuration:")
        for line in config_lines:
            print(f"  {line}")
        logger.log_configuration(config_lines)

        for i in range(args.N):
            run_number = i + 1
            logger.start_run(run_number)

            def on_transition(step_idx, state, action, next_state, reward, curr_cost, run_idx=run_number):
                logger.log_transition(run_idx, step_idx, state, action, next_state, reward, curr_cost)

            def root_stats_logger(step_idx, stats, run_idx=run_number):
                logger.log_root_children(run_idx, step_idx, stats)

            if args.verbose:
                def tree_logger_factory(step_idx, run_idx=run_number):
                    return logger.make_tree_logger(run_idx, step_idx)

                def transition_logger_factory(step_idx, run_idx=run_number):
                    def _logger(sim_index, state, action, probs, next_state, q_value):
                        logger.log_mcts_transition(
                            run_idx, step_idx, sim_index, state, action, probs, next_state, q_value
                        )

                    return _logger
            else:
                tree_logger_factory = None
                transition_logger_factory = None

            run_rollout_dir = None
            if args.rolloutviz and rollout_viz_dir is not None:
                run_rollout_dir = rollout_viz_dir / f"run_{run_number:02d}"
                run_rollout_dir.mkdir(parents=True, exist_ok=True)

            if args.verbose or args.rolloutviz:
                def rollout_logger_factory(step_idx, run_idx=run_number, out_dir=run_rollout_dir):
                    def _logger(sim_index, start_state, depth, total_return, steps, trajectory):
                        if args.verbose:
                            logger.log_rollout(
                                run_idx,
                                step_idx,
                                sim_index,
                                start_state,
                                depth,
                                total_return,
                                steps,
                                trajectory,
                            )
                        if out_dir is not None:
                            _write_rollout_file(
                                out_dir,
                                step_idx,
                                sim_index,
                                start_state,
                                depth,
                                total_return,
                                steps,
                                trajectory,
                            )

                    return _logger
            else:
                rollout_logger_factory = None

            if args.treeviz:
                run_tree_dir = (tree_viz_dir / f"run_{run_number:02d}") if tree_viz_dir else run_dir
                run_tree_dir.mkdir(parents=True, exist_ok=True)

                def tree_viz_factory(step_idx, run_idx=run_number, out_dir=run_tree_dir):
                    def _viz(state, root):
                        filename = out_dir / f"step_{step_idx:03d}.pdf"
                        render_tree_pdf(
                            root,
                            max_nodes=TREE_VIZ_NODE_LIMIT,
                            out_path=filename,
                            root_label=f"state {_state_formatter(state)}",
                            state_formatter=_state_formatter,
                            action_formatter=_action_formatter,
                        )

                    return _viz
            else:
                tree_viz_factory = None

            start = time.time()
            trajectory = exp.run(
                T=args.T,
                on_transition=on_transition,
                tree_logger_factory=tree_logger_factory,
                on_root_stats=root_stats_logger,
                transition_logger_factory=transition_logger_factory,
                rollout_logger_factory=rollout_logger_factory,
                tree_viz_factory=tree_viz_factory,
            )
            elapsed = time.time() - start
            total_reward = float(sum(reward for (_, _, _, reward, _) in trajectory))
            total_cost = getattr(env, "curr_cost", None)
            cost_text = f"{total_cost:.4f}" if total_cost is not None else "n/a"
            hours, rem = divmod(elapsed, 3600)
            minutes, seconds = divmod(rem, 60)
            print(
                (
                    f"Run {run_number}/{args.N} total reward: {total_reward:.4f}, total cost: {cost_text}, "
                    f"time: {int(hours)}h {int(minutes)}m {seconds:.2f}s"
                )
            )
            if not args.f:
                pretty_traj = [
                    (
                        _state_formatter(state),
                        _action_formatter(action),
                        _state_formatter(next_state),
                        reward,
                        curr_cost,
                    )
                    for (state, action, next_state, reward, curr_cost) in trajectory
                ]
                print("Transitions (coord, action, next_coord, reward, curr_cost):", pretty_traj)
    finally:
        if logger is not None:
            logger.close()

if __name__ == "__main__":
    main()
