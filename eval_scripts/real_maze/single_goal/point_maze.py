"""Point Maze with Multiple Goals"""

import random
import os
import time
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from envs import MapsIndex, EnvironmentIndex, GoalConditionedPointEnv, AntMaze
# agents
from phrl.controller.agents import AgentsIndex, Agent, GoalConditionedAgent, RGL, REO_RGL, TC_RGL, SORB, SGM, TILO, HER, SAC, DQN
from configs.config import PROJECT_PATH


from phrl.utils import create_dir, save_image
from envs.plot_graph_on_environment import plot_trajectory_on_environment, plot_grid_with_walls_and_lines
from phrl.planner.grid2d import PathPlanner2DGrid as Planner


MAP_NAME = "hard_maze" # options: four_rooms, medium_maze, hard_maze
seed = 999
# Execution Setting
num_simulations = 5 # number of trained checkpoints to load
num_evaluations_per_simulation = 10  # how many eval episodes to run per checkpoint
time_stamp = time.strftime("%Y%m%d-%H%M%S")
EVAL_LOG_PATH = PROJECT_PATH + f'/logs/submission/point_maze/{MAP_NAME}/sg_pair/{time_stamp}/'
# check if directory exists, if not create it
create_dir(EVAL_LOG_PATH)

# aggregated logging containers
aggregate_summary_lines = []
aggregate_steps = {"rgl": [], "dstar": [], "bwts": []}
aggregate_times = {"rgl": [], "dstar": [], "bwts": []}
all_eval_records = []
sg_pair_records = []


def _xy_from_coord(coord):
    flat = np.array(coord, dtype=float).flatten()
    if flat.size < 2:
        flat = np.pad(flat, (0, 2 - flat.size), constant_values=np.nan)
    return float(flat[0]), float(flat[1])



def initialize_planner_and_env(environment, verbose=False):
    planner = Planner(environment, grid_size=GRID_SIZE, verbose=verbose)
    state, goal = environment.reset()
    planner.reset()
    planner.update_visited(state)
    return planner, state, goal

def run_rgl_episode(environment, agent, state, goal, verbose=False):
    trajectory = []
    act_traj = []
    done = False
    counter = 0

    agent.start_episode(state, goal=goal, test_episode=True)
    agent.nb_successes_on_edges = 0
    agent.nb_failures_on_edges = 0

    if verbose:
        print("RGL Initial state:", state, "Goal:", goal)


    for _ in range(MAX_STEPS):
        if done:
            break
        trajectory.append(state)  # Store x, y, vx, vy
        action = agent.action(state, explore=False) # action is a numpy array
        act_traj.append(action)

        if action is None:
            # print("No action found")
            break

        # 2. Take the action in the environment
        state, reward, done = environment.step(action)
        agent.process_interaction(action, None, state, None, learn=False)
        # print('===> STEP: state:', state, "action:", action, "next_state:", next_state)
        counter += 1
    agent.stop_episode()
        
    if done:
        if verbose:
            print("Successful!")
        return trajectory, act_traj, True
    else:
        if verbose:
            print("Unsuccessful!")
        return trajectory, act_traj, False


def run_symbolic_episode(environment, agent, planner, state, goal, method='dstar', seed=0 ,verbose=False):
    trajectory = []
    act_traj = []
    done = False
    counter = 0


    planner.planned_path = None
    if verbose:
        print("Initial state:", state, "Goal:", goal)

    for _ in range(MAX_STEPS):
        if done:
            break
        trajectory.append(state)  # Store x, y, vx, vy
        # 1. Get action from the planner if previous planning is discarded
        if planner.planned_path is None:
            planner.plan_path(state, environment.goal, method=method, seed=seed)
        
        interpediate_goal = planner.get_action_from_path(state)
        agent.start_episode(state, goal=interpediate_goal, test_episode=True)
        action = agent.action(state, explore=False) # action is a numpy array
        act_traj.append(action)
        if action is None:
            break
        
        # 2. Take the action in the environment
        next_state, reward, done = environment.step(action)
        # print('===> STEP: state:', state, "action:", action, "next_state:", state, 'next_grid:', planner.discretize_state(state))
        # 3. Attempt movement to intermediate goal
        planner.check_and_record_wall(interpediate_goal, next_state, threshold_steps=MAX_STUCK_STEPS) 
        counter += 1
        state = next_state
    agent.stop_episode()

    if done:
        if verbose:
            print("Successful!")
        return trajectory, act_traj, True
    else:
        if verbose:
            print("Unsuccessful!")
        return trajectory, act_traj, False




for sim in range(num_simulations):
    ## set seeds
    random.seed(seed+sim)  # Python random module
    np.random.seed(seed+sim)  # NumPy
    torch.manual_seed(seed+sim)  # PyTorch (CPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed+sim)  # All GPU devices

    # Ensures reproducibility (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # set environment-level hash seed
    os.environ["PYTHONHASHSEED"] = str(random.seed)

    # Point Maze
    env_tag = EnvironmentIndex.POINT_MAZE
    agent_tag = AgentsIndex.RGL
    
    if MAP_NAME == 'four_rooms':
        GRID_SIZE = 20
        MAX_STEPS = 400
        MAX_STUCK_STEPS = 20 # varies based on grid_size
        map_tag = MapsIndex.FOUR_ROOMS
        ITER_BWTS = 1500
    elif MAP_NAME == 'medium_maze':
        GRID_SIZE = 20
        MAX_STEPS = 2000
        MAX_STUCK_STEPS = 20 
        ITER_BWTS = 2000
        map_tag = MapsIndex.MEDIUM
    elif MAP_NAME == 'hard_maze':
        GRID_SIZE = 40
        MAX_STEPS = 2000
        MAX_STUCK_STEPS = 15 
        map_tag = MapsIndex.HARD
        ITER_BWTS = 2000
    else:
        raise ValueError("MAP_NAME not recognized.")

    print(f"=== Simulation {sim} ===")
    # reset_anywhere=true: fixed start and fixed goal
    # reset_anywhere=false: random start and random goal
    environment_rgl = GoalConditionedPointEnv(map_name=map_tag.value, action_noise=1, reset_anywhere=True) 
    environment_dstar = GoalConditionedPointEnv(map_name=map_tag.value, action_noise=1, reset_anywhere=True)
    environment_bwts = GoalConditionedPointEnv(map_name=map_tag.value, action_noise=1, reset_anywhere=True)

    print('--Loading RGL Agent--')
    agent_rgl = RGL(TILO, SAC, environment_rgl.state_space, environment_rgl.action_space,
                            default_state=environment_rgl.reset()[0])
    path = PROJECT_PATH + f'/outputs/full_training/point_maze/{MAP_NAME}/RGL/simulation_{sim}/save/agent' # R means random restart
    print("Resolved path:", path)
    print("Exists:", os.path.exists(path))
    print("Is directory:", os.path.isdir(path))
    agent_rgl.load(path)

    print('--Loading D* Agent--')
    agent_dstar = TILO(SAC, state_space=environment_dstar.state_space, action_space=environment_dstar.action_space)
    path = PROJECT_PATH + f'/outputs/pre_training/point_maze/{MAP_NAME}/SAC + TILO/simulation_{sim}/save' # R means random restart
    print("Resolved path:", path)
    print("Exists:", os.path.exists(path))
    print("Is directory:", os.path.isdir(path))
    agent_dstar.load(path)

    print('--Loading BWTS Agent--')
    agent_bwts = TILO(SAC, state_space=environment_bwts.state_space, action_space=environment_bwts.action_space)
    path = PROJECT_PATH + f'/outputs/pre_training/point_maze/{MAP_NAME}/SAC + TILO/simulation_{sim}/save' # R means random restart
    print("Resolved path:", path)
    print("Exists:", os.path.exists(path))
    print("Is directory:", os.path.isdir(path))
    agent_bwts.load(path)

    agent_dstar.under_test = True
    agent_rgl.under_test = True
    agent_bwts.under_test = True
    VERBOSE = False

    success_count_rgl = 0
    success_count_dstar = 0
    success_total = 0

    episode_trajectories_rgl = []
    episode_trajectories_dstar = []
    episode_trajectories_bwts = []
    total_steps_rgl = 0
    total_steps_dstar = 0
    total_steps_bwts = 0

    steps_rgl = []
    steps_dstar = []
    steps_bwts = []
    times_rgl = []
    times_dstar = []
    times_bwts = []
    sim_eval_records = []

    valid_eval_idx = 0
    attempt_idx = 0
    while valid_eval_idx < num_evaluations_per_simulation:
        attempt_idx += 1
        print(f'starting single goal episodes | Simulation {sim} Attempt {attempt_idx} (valid evals: {valid_eval_idx})')
        eval_seed = seed + sim * 1000 + attempt_idx

        # align all planners/environments to the same initial condition
        planner_dstar, init_state, goal = initialize_planner_and_env(environment_dstar, verbose=VERBOSE)
        start_coord = np.array(init_state, dtype=float).flatten()
        goal_coord = np.array(goal, dtype=float).flatten()
        environment_dstar.agent_state = init_state.copy()
        environment_dstar.goal = goal.copy()

        _ = environment_rgl.reset()
        environment_rgl.agent_state = init_state.copy()
        environment_rgl.goal = goal.copy()

        _ = environment_bwts.reset()
        environment_bwts.agent_state = init_state.copy()
        environment_bwts.goal = goal.copy()
        planner_bwts = Planner(environment_bwts, grid_size=GRID_SIZE, verbose=VERBOSE)
        planner_bwts.reset()
        planner_bwts.update_visited(environment_bwts.agent_state)
        planner_bwts.iter_p_bw = ITER_BWTS

        clean_maze_dstar = np.copy(planner_dstar.memory_grid)
        clean_maze_bwts = np.copy(planner_bwts.memory_grid)

        step_counts = {}
        times = {}

        # Run RGL episode
        run_starting = time.process_time()
        trajectory_rgl, _, success_rgl = run_rgl_episode(environment_rgl, agent_rgl, environment_rgl.agent_state.copy(), goal, verbose=VERBOSE)
        run_ending = time.process_time()
        time_rgl = run_ending - run_starting
        step_counts['rgl'] = len(trajectory_rgl)
        times['rgl'] = time_rgl
        print(f"RGL Episode (Attempt {attempt_idx}) Time: {time_rgl:.4f} seconds")
        if step_counts['rgl'] >= MAX_STEPS:
            print(f"Attempt {attempt_idx} discarded at RGL (steps={step_counts['rgl']}).")
            continue

        # Run D* episode
        run_starting = time.process_time()
        trajectory_dstar, _, success_dstar = run_symbolic_episode(environment_dstar, agent_dstar, planner_dstar, environment_dstar.agent_state.copy(), goal, method='dstar', seed=eval_seed, verbose=VERBOSE)
        run_ending = time.process_time()
        time_dstar = run_ending - run_starting
        step_counts['dstar'] = len(trajectory_dstar)
        times['dstar'] = time_dstar
        print(f"D* Episode (Attempt {attempt_idx}) Time: {time_dstar:.4f} seconds")
        if step_counts['dstar'] >= MAX_STEPS:
            print(f"Attempt {attempt_idx} discarded at D* (steps={step_counts['dstar']}).")
            continue

        # Run BWTS episode
        # run_starting = time.process_time()
        # trajectory_bwts, _, success_bwts = run_symbolic_episode(environment_bwts, agent_bwts, planner_bwts, environment_bwts.agent_state.copy(), goal, method='bwts', seed=eval_seed, verbose=VERBOSE)
        # run_ending = time.process_time()
        # time_bwts = run_ending - run_starting
        # step_counts['bwts'] = len(trajectory_bwts)
        # times['bwts'] = time_bwts
        # print(f"BWTS Episode (Attempt {attempt_idx}) Time: {time_bwts:.4f} seconds")
        # if step_counts['bwts'] >= MAX_STEPS:
        #     print(f"Attempt {attempt_idx} discarded at BWTS (steps={step_counts['bwts']}).")
        #     continue
        ######
        
        times['bwts'] = 0
        step_counts['bwts'] = MAX_STEPS
        trajectory_bwts = [(0,0)]
        success_bwts = False
        
        eval_idx = valid_eval_idx
        valid_eval_idx += 1

        start_x, start_y = _xy_from_coord(start_coord)
        goal_x, goal_y = _xy_from_coord(goal_coord)

        plot_trajectory_on_environment(trajectory_rgl, environment_rgl, wall_grid=np.fliplr(clean_maze_dstar), nodes_only=False, grid_size=GRID_SIZE, title=f"RGL Episode | Steps: {len(trajectory_rgl)}", fname=EVAL_LOG_PATH + f'single_goal_simulation_{sim}_eval_{eval_idx}_rgl')
        print('done rgl')
        plot_trajectory_on_environment(trajectory_dstar, environment_dstar, wall_grid=np.fliplr(planner_dstar.memory_grid), nodes_only=False, grid_size=GRID_SIZE, title=f"D* Episode | Steps: {len(trajectory_dstar)}", fname=EVAL_LOG_PATH + f'single_goal_simulation_{sim}_eval_{eval_idx}_dstar')
        print('done dstar')
        # plot_trajectory_on_environment(trajectory_bwts, environment_bwts, wall_grid=np.fliplr(planner_bwts.memory_grid), nodes_only=False, grid_size=GRID_SIZE, title=f"BWTS Episode | Steps: {len(trajectory_bwts)}", fname=EVAL_LOG_PATH + f'single_goal_simulation_{sim}_eval_{eval_idx}_bwts')
        print('done bwts')

        steps_rgl.append(step_counts['rgl'])
        steps_dstar.append(step_counts['dstar'])
        steps_bwts.append(step_counts['bwts'])
        times_rgl.append(times['rgl'])
        times_dstar.append(times['dstar'])
        times_bwts.append(times['bwts'])

        aggregate_steps["rgl"].append(step_counts['rgl'])
        aggregate_steps["dstar"].append(step_counts['dstar'])
        aggregate_steps["bwts"].append(step_counts['bwts'])
        aggregate_times["rgl"].append(times['rgl'])
        aggregate_times["dstar"].append(times['dstar'])
        aggregate_times["bwts"].append(times['bwts'])

        episode_trajectories_rgl.append(trajectory_rgl)
        episode_trajectories_dstar.append(trajectory_dstar)
        episode_trajectories_bwts.append(trajectory_bwts)

        total_steps_rgl += step_counts['rgl']
        total_steps_dstar += step_counts['dstar']
        total_steps_bwts += step_counts['bwts']

        sim_eval_records.append({
            'simulation': sim,
            'evaluation': eval_idx,
            'steps_rgl': step_counts['rgl'],
            'steps_dstar': step_counts['dstar'],
            'steps_bwts': step_counts['bwts'],
            'time_rgl_sec': times['rgl'],
            'time_dstar_sec': times['dstar'],
            'time_bwts_sec': times['bwts'],
            'start_x': start_x,
            'start_y': start_y,
            'goal_x': goal_x,
            'goal_y': goal_y
        })

        sg_pair_records.append({
            'simulation': sim,
            'evaluation': eval_idx,
            'start_x': start_x,
            'start_y': start_y,
            'goal_x': goal_x,
            'goal_y': goal_y
        })

    print(f"\n=== Summary for Simulation {sim} ===")
    print(f"Total steps taken RGL: {total_steps_rgl}")
    print('----------------------------')
    print(f"Total steps taken D*: {total_steps_dstar}")
    print('----------------------------')
    print(f"Total steps taken BWTS: {total_steps_bwts}")

    if steps_rgl:
        sim_avg_rgl = float(np.mean(steps_rgl))
        sim_avg_dstar = float(np.mean(steps_dstar))
        sim_avg_bwts = float(np.mean(steps_bwts))
        sim_avg_time_rgl = float(np.mean(times_rgl))
        sim_avg_time_dstar = float(np.mean(times_dstar))
        sim_avg_time_bwts = float(np.mean(times_bwts))
    else:
        sim_avg_rgl = sim_avg_dstar = sim_avg_bwts = float('nan')
        sim_avg_time_rgl = sim_avg_time_dstar = sim_avg_time_bwts = float('nan')

    aggregate_summary_lines.append(
        (
            f"Simulation {sim}: RGL avg steps = {sim_avg_rgl:.2f} (time {sim_avg_time_rgl:.2f}s), "
            f"D* avg steps = {sim_avg_dstar:.2f} (time {sim_avg_time_dstar:.2f}s), "
            f"BWTS avg steps = {sim_avg_bwts:.2f} (time {sim_avg_time_bwts:.2f}s)"
        )
    )

    all_eval_records.extend(sim_eval_records)

if all_eval_records:
    df = pd.DataFrame(all_eval_records)
    df.to_csv(os.path.join(EVAL_LOG_PATH, 'first_goal_comparison.csv'), index=False)

if sg_pair_records:
    sg_df = pd.DataFrame(sg_pair_records)
    sg_df.to_csv(os.path.join(EVAL_LOG_PATH, 'sg_pair.csv'), index=False)

summary_path = os.path.join(EVAL_LOG_PATH, 'evaluation_summary.txt')
with open(summary_path, 'w') as summary_file:
    for line in aggregate_summary_lines:
        summary_file.write(line + "\n")
    summary_file.write("====\n")
    for agent_key in aggregate_steps.keys():
        step_values = aggregate_steps[agent_key]
        time_values = aggregate_times[agent_key]

        if step_values:
            steps_avg = float(np.mean(step_values))
            steps_se = float(np.std(step_values, ddof=1) / np.sqrt(len(step_values))) if len(step_values) > 1 else 0.0
        else:
            steps_avg = steps_se = float('nan')

        if time_values:
            time_avg = float(np.mean(time_values))
            time_se = float(np.std(time_values, ddof=1) / np.sqrt(len(time_values))) if len(time_values) > 1 else 0.0
        else:
            time_avg = time_se = float('nan')

        if step_values:
            summary_file.write(
                f"{agent_key.upper()} overall avg steps = {steps_avg:.2f}, std. error = {steps_se:.2f}; "
                f"avg time = {time_avg:.2f}s, std. error = {time_se:.2f}s\n"
            )
        else:
            summary_file.write(
                f"{agent_key.upper()} overall avg steps = n/a, std. error = n/a; avg time = n/a, std. error = n/a\n"
            )
    
    





