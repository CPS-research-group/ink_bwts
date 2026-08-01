"""BWTS prior evaluation using pre-built belief-world trees."""

import os
import random
import time

import numpy as np
import pandas as pd
import torch
from envs import MapsIndex, GoalConditionedPointEnv

from configs.config import PROJECT_PATH
from envs.plot_graph_on_environment import plot_trajectory_on_environment
from phrl.controller.agents import TILO, SAC
from phrl.planner.grid2d import PathPlanner2DGrid as Planner
from phrl.planner.mcts import ACT, MOVE_MAP, MCTSPlanner, bw_fourroom, bw_hard_maze, bw_med_maze
from phrl.utils import create_dir

seed = 999
num_simulations = 10  # evaluate the first 10 goal pairs
PLAN_CPUT = 1.5
ITER = 50000
MAX_MAZE_RETRIES = 5

time_stamp = time.strftime("%Y%m%d-%H%M%S")
EVAL_TAG = "prior_bwts"
EVAL_LOG_PATH = PROJECT_PATH + f"/logs/submission/point_maze/{EVAL_TAG}/{time_stamp}/"
create_dir(EVAL_LOG_PATH)

BELIEF_MAZES = [
    {"ix": 0, "label": "hard_maze_prior", "map_tag": MapsIndex.HARD_PRIOR, "grid": np.rot90(bw_hard_maze, k=3)}, 
    {"ix": 1, "label": "medium_maze_prior", "map_tag": MapsIndex.MEDIUM_PRIOR, "grid": np.rot90(bw_med_maze, k=3)},
    {"ix": 2, "label": "four_rooms_prior", "map_tag": MapsIndex.FOUR_ROOMS_PRIOR, "grid": np.rot90(bw_fourroom, k=3)},
    ]
    

BELIEF_PROB = 1.0 / len(BELIEF_MAZES)
BELIEF_WORLD = [(cfg["ix"], cfg["grid"], BELIEF_PROB) for cfg in BELIEF_MAZES]
BELIEF_HYPO = [(cfg["ix"], cfg["grid"], BELIEF_PROB) for cfg in BELIEF_MAZES]


MAP_CONFIG = {
    MapsIndex.HARD_PRIOR: {"grid_size": 21, "max_steps": 1000, "max_stuck_steps": 10}, 
    MapsIndex.MEDIUM_PRIOR: {"grid_size": 21, "max_steps": 1000, "max_stuck_steps": 2},
    MapsIndex.FOUR_ROOMS_PRIOR: {"grid_size": 21, "max_steps": 400, "max_stuck_steps": 2},
      
}

MAX_COST = max(cfg["max_steps"] for cfg in MAP_CONFIG.values()) * 2

# sg_pair_list = [
#     (np.array([-2.0, 9.0]), np.array([9.0, 9.0])), 
#     (np.array([-3.0,-3.0]), np.array([3.0, -8.0])),
#     (np.array([-9.0, 5.0]), np.array([8.0, -6.0])), 
# ]

sg_pair_list = [
                (np.array([-9.0, 2.0]), np.array([1.0, -6.0])),
                (np.array([-2.0, 3.0]), np.array([-8.0, -8.0])),
                (np.array([-6.0, 9.0]), np.array([-1.0, -3.0])),
                (np.array([-5.0, -4.0]), np.array([4.0, 1.0])),
                (np.array([7.0, -9.0]), np.array([7.0, -2.0])),
                (np.array([9.0, -9.0]), np.array([-4.0, -6.0])),
                (np.array([-3.0, -5.0]), np.array([9.0, -5.0])),
                (np.array([-9.0, 5.0]), np.array([8.0, -6.0])), 
                (np.array([-2.0, 9.0]), np.array([9.0,9.0])), 
                (np.array([-3.0,-3.0]), np.array([3.0, -8.0])),
                ]


def _xy_from_coord(coord):
    flat = np.array(coord, dtype=float).flatten()
    if flat.size < 2:
        flat = np.pad(flat, (0, 2 - flat.size), constant_values=np.nan)
    return float(flat[0]), float(flat[1])


def _build_belief_tree(start_cell, goal_cell):
    print('start_cell:', start_cell, 'goal_cell:', goal_cell)
    # start_cell = (1, 1)
    # goal_cell = (16, 16)
    # print('start_cell:', start_cell, 'goal_cell:', goal_cell)
    # exit()
    # print(BELIEF_WORLD[0][1].shape)
    # print(BELIEF_WORLD[0][1])
    
    obstacle_grid = np.zeros_like(BELIEF_WORLD[0][1])
    planner = MCTSPlanner(
        belief_world=BELIEF_WORLD,
        belief_hypo=BELIEF_HYPO,
        reduced_belief_world=BELIEF_WORLD,
        reduced_belief_hypo=BELIEF_HYPO,
        obstacle_g=obstacle_grid,
        MAX_DEPTH=2 * MAX_COST,
        MAX_COST=MAX_COST,
        MOVE_MAP=MOVE_MAP,
        ACT=ACT,
        start=start_cell,
        goal=goal_cell,
        ITER=ITER,
        cost=0,
        c_puct=PLAN_CPUT,
        learning_rate=1,
        wall_detector=True,
        verbose=False,
    )
    t0 = time.process_time()
    planner.run()
    train_time = time.process_time() - t0
    env_costs, best_strategies = planner.get_avg_cost(
        or_root=planner.root,
        grids=BELIEF_WORLD,
        current_pos=start_cell,
        goal=goal_cell,
        MOVE_MAP=MOVE_MAP,
        cost=0,
        verbose=False,
    )
    strategy_map = {}
    if best_strategies:
        for (ix, _, _), strategy in zip(BELIEF_WORLD, best_strategies):
            strategy_map[ix] = _sanitize_strategy(strategy)
            print(strategy_map[ix])
    print(env_costs)
    

    return train_time, env_costs, strategy_map


def _sanitize_strategy(strategy):
    if strategy is None:
        return None
    cleaned = []
    for coord in strategy:
        if coord is None:
            continue
        row, col = coord
        cleaned.append((int(row), int(col)))
    return cleaned if cleaned else None

def _advance_past_current(cell):
        while planner.planned_path and planner.path_index < len(planner.planned_path):
            if planner.planned_path[planner.path_index] != cell:
                break
            planner.path_index += 1

def _nearest_forward_index(cell):
    if not planner.planned_path or planner.path_index >= len(planner.planned_path):
        return None
    best_idx = None
    best_dist = float("inf")
    for idx in range(planner.path_index, len(planner.planned_path)):
        candidate = planner.planned_path[idx]
        dist = (candidate[0] - cell[0]) ** 2 + (candidate[1] - cell[1]) ** 2
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def run_preplanned_episode(environment, agent, planner, state, goal, max_steps, max_stuck_steps, verbose=False):
    trajectory = []
    act_traj = []
    done = False
    planner.path_index = 0
    stuck_steps = 0

    
    for _ in range(max_steps):
        if done:
            break
        trajectory.append(state.copy())
        if not planner.planned_path:
            break

        current_cell = planner.discretize_state(state)
        _advance_past_current(current_cell)
        if planner.path_index >= len(planner.planned_path):
            break

        target_idx = _nearest_forward_index(current_cell)
        if target_idx is None:
            break
        planner.path_index = target_idx
        target_cell = planner.planned_path[target_idx]

        if stuck_steps >= max_stuck_steps:
            intermediate_goal = planner.get_random_action(state)
            stuck_steps = 0
        else:
            intermediate_goal = planner.compute_center(target_cell)

        if intermediate_goal is None:
            break

        agent.start_episode(state, goal=intermediate_goal, test_episode=True)
        action = agent.action(state, explore=False)
        act_traj.append(action)
        if action is None:
            break

        next_state, reward, done = environment.step(action)
        state = next_state

        next_cell = planner.discretize_state(state)
        if next_cell == target_cell:
            planner.path_index = min(target_idx + 1, len(planner.planned_path))

        if next_cell == current_cell:
            stuck_steps += 1
        else:
            stuck_steps = 0

    agent.stop_episode()
    if verbose:
        print("Episode status:", "success" if done else "failure")
    return trajectory, act_traj, done


training_records = []
execution_records = []
summary_lines = []

for sim in range(min(num_simulations, len(sg_pair_list))):
    sg_pair = sg_pair_list[sim]
    print(f"=== Goal {sim} | SG pair: {sg_pair} ===")

    random.seed(seed + sim)
    np.random.seed(seed + sim)
    torch.manual_seed(seed + sim)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + sim)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed + sim)

    ref_spec = BELIEF_MAZES[0]
    ref_cfg = MAP_CONFIG[ref_spec["map_tag"]]
    ref_env = GoalConditionedPointEnv(
        map_name=ref_spec["map_tag"].value,
        action_noise=1,
        reset_anywhere=False,
        sg_pair=sg_pair,
    )
    state_ref, goal_ref = ref_env.reset()
    ref_planner = Planner(ref_env, grid_size=ref_cfg["grid_size"], max_cost=ref_cfg["max_steps"], verbose=False)
    ref_planner.reset()
    start_cell = ref_planner.discretize_state(state_ref)
    goal_cell = ref_planner.discretize_state(goal_ref)

    train_time, _, strategy_map = _build_belief_tree(start_cell, goal_cell)
    training_records.append({"goal_idx": sim, "train_time_sec": train_time})
    summary_lines.append(f"Goal {sim}: BWTS training time = {train_time:.4f}s")

    if not strategy_map:
        summary_lines.append(f"  No valid strategies found for goal {sim}; skipping executions.")
        continue

    for maze_cfg in BELIEF_MAZES:
        path = strategy_map.get(maze_cfg["ix"])
        if not path:
            summary_lines.append(f"  {maze_cfg['label']}: no path returned.")
            continue

        map_tag = maze_cfg["map_tag"]
        cfg = MAP_CONFIG[map_tag]

        template_environment = GoalConditionedPointEnv(
            map_name=map_tag.value,
            action_noise=1,
            reset_anywhere=False,
            sg_pair=sg_pair,
        )
        agent_bwts = TILO(
            SAC,
            state_space=template_environment.state_space,
            action_space=template_environment.action_space,
        )
        ckpt_path = PROJECT_PATH + f"/outputs/pre_training/point_maze/{maze_cfg['label']}/SAC + TILO/simulation_{sim%5}/save"
        print("Loading BWTS agent from", ckpt_path)
        agent_bwts.load(ckpt_path)
        agent_bwts.under_test = True

        start_x, start_y = _xy_from_coord(sg_pair[0])
        goal_x, goal_y = _xy_from_coord(sg_pair[1])

        attempt_success = False
        attempt_used = 0
        last_steps = 0
        last_exec_time = None
        last_trajectory = []
        last_environment = None

        for attempt in range(1, MAX_MAZE_RETRIES + 1):
            if attempt == 1:
                environment = template_environment
            else:
                environment = GoalConditionedPointEnv(
                    map_name=map_tag.value,
                    action_noise=1,
                    reset_anywhere=False,
                    sg_pair=sg_pair,
                )
            state, goal = environment.reset()
            planner = Planner(environment, grid_size=cfg["grid_size"], max_cost=cfg["max_steps"], verbose=False)
            planner.reset()
            planner.planned_path = path
            planner.goal = goal
            planner.path_index = 0
            planner.update_visited(state)

            exec_start = time.process_time()
            trajectory_bwts, _, success = run_preplanned_episode(
                environment,
                agent_bwts,
                planner,
                state,
                goal,
                max_steps=cfg["max_steps"],
                max_stuck_steps=cfg["max_stuck_steps"],
                verbose=False,
            )
            exec_time = time.process_time() - exec_start
          
            

            if success:
                attempt_used = attempt
                last_steps = len(trajectory_bwts)
                last_exec_time = exec_time
                last_trajectory = trajectory_bwts
                last_environment = environment
                attempt_success = True
                break

            attempt_used = attempt
            last_steps = len(trajectory_bwts)
            last_trajectory = trajectory_bwts
            last_environment = environment

        exec_record = {
            "goal_idx": sim,
            "maze_label": maze_cfg["label"],
            "steps_bwts": last_steps,
            "time_bwts_sec": last_exec_time if last_exec_time is not None else 0.0,
            "success": attempt_success,
            "attempts": attempt_used,
            "train_time_sec": train_time,
            "start_x": start_x,
            "start_y": start_y,
            "goal_x": goal_x,
            "goal_y": goal_y,
        }
        execution_records.append(exec_record)

        status = "success" if attempt_success else "failure"
        summary_lines.append(
            f"  {maze_cfg['label']}: {status} after {attempt_used} attempt(s) | exec_time={last_exec_time:.4f}s | steps={last_steps}"
        )

        if last_environment is not None:
            plot_fname = EVAL_LOG_PATH + f"goal_{sim}_{maze_cfg['label']}_bwts"
            plot_trajectory_on_environment(
                last_trajectory,
                last_environment,
                wall_grid=np.array(maze_cfg["grid"]),
                nodes_only=False,
                grid_size=cfg["grid_size"],
                title=f"BWTS {maze_cfg['label']} | Goal {sim} | Steps: {last_steps}",
                fname=plot_fname,
            )

if execution_records:
    exec_df = pd.DataFrame(execution_records)
    exec_df.to_csv(
        os.path.join(EVAL_LOG_PATH, "bwts_prior_execution.csv"), index=False
    )

    summary_lines.append("==== Aggregate BWTS stats ====")
    for maze_label, group in exec_df.groupby("maze_label"):
        steps_mean = float(group["steps_bwts"].mean())
        steps_std = float(group["steps_bwts"].std(ddof=1) if len(group) > 1 else 0.0)
        time_mean = float(group["time_bwts_sec"].mean())
        time_std = float(group["time_bwts_sec"].std(ddof=1) if len(group) > 1 else 0.0)
        summary_lines.append(
            f"  {maze_label}: steps mean={steps_mean:.2f}, std={steps_std:.2f} | time mean={time_mean:.2f}s, std={time_std:.2f}s"
        )

if training_records:
    pd.DataFrame(training_records).to_csv(
        os.path.join(EVAL_LOG_PATH, "bwts_prior_training.csv"), index=False
    )

summary_path = os.path.join(EVAL_LOG_PATH, "evaluation_summary.txt")
with open(summary_path, "w") as summary_file:
    for line in summary_lines:
        summary_file.write(line + "\n")
    












