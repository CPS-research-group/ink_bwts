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


# Execution Setting
map_name = 'hard_maze'  # four_rooms, medium_maze, hard_maze
num_simulations = 5 # 
STATS_PATH = PROJECT_PATH + f'/logs/submission/point_maze/{map_name}/seq_goals/'
create_dir(STATS_PATH)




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


def run_dstar_episode(environment, agent, planner, state, goal, verbose=False):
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
            planner.plan_path(state, environment.goal)
        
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

goals = np.load(PROJECT_PATH + f'/eval_scripts/real_maze/seq_goals/goals/{map_name}_goals.npy')
print("Loaded goals shape:", goals.shape)

print(f'====== Starting Sequential Goals Evaluation for {map_name} ======')
seed= 0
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

    if map_name == 'four_rooms':
        map_tag = MapsIndex.FOUR_ROOMS
        GRID_SIZE = 20
        MAX_STEPS = 400
        MAX_STUCK_STEPS = 20 # varies based on grid_size
    elif map_name == 'medium_maze':
        map_tag = MapsIndex.MEDIUM
        GRID_SIZE = 20
        MAX_STEPS = 400
        MAX_STUCK_STEPS = 20 # varies based on grid_size
    elif map_name == 'hard_maze':
        map_tag = MapsIndex.HARD
        GRID_SIZE = 40
        MAX_STEPS = 1000
        MAX_STUCK_STEPS = 20
    else:
        raise ValueError("Invalid map name")

    


    print(f"=== Simulation {sim} ===")
    environment_rgl = GoalConditionedPointEnv(map_name=map_tag.value, action_noise=1, reset_anywhere=False)
    environment_dstar = GoalConditionedPointEnv(map_name=map_tag.value, action_noise=1, reset_anywhere=False)

    print('--Loading RGL Agent--')
    agent_rgl = RGL(TILO, SAC, environment_rgl.state_space, environment_rgl.action_space,
                            default_state=environment_rgl.reset()[0])
    path = PROJECT_PATH + f'/outputs/full_training/point_maze/{map_name}/RGL/simulation_{sim}/save/agent' # R means random restart
    print("Resolved path:", path)
    print("Exists:", os.path.exists(path))
    print("Is directory:", os.path.isdir(path))
    agent_rgl.load(path)

    print('--Loading D* Agent--')
    agent_dstar = TILO(SAC, state_space=environment_dstar.state_space, action_space=environment_dstar.action_space)
    path = PROJECT_PATH + f'/outputs/pre_training/point_maze/{map_name}/SAC + TILO/simulation_{sim}/save' # R means random restart
    print("Resolved path:", path)
    print("Exists:", os.path.exists(path))
    print("Is directory:", os.path.isdir(path))
    agent_dstar.load(path)


    agent_dstar.under_test = True
    agent_rgl.under_test = True
    VERBOSE = False
    planner, init_state, goal = initialize_planner_and_env(environment_dstar, verbose=VERBOSE)
    _, _ = environment_rgl.reset()  # Reset our environment copy, fixed goal
    environment_rgl.agent_state = init_state.copy()  # make initial state same for both envs
    
    
    clean_maze = np.copy(planner.memory_grid)

    num_goal_samples = 200

    success_count_rgl = 0
    success_count_dstar = 0
    success_total = 0

    episode_trajectories_rgl = []
    episode_trajectories_dstar = []
    total_steps_rgl = 0
    total_steps_dstar = 0

    steps_rgl = []
    steps_dstar = []
    runtimes_rgl = []
    runtimes_dstar = []
    prev_state = init_state.copy()
    attempt_count = 0

    # for episode in range(num_goal_samples):
    while success_total < num_goal_samples:
        attempt_count += 1

        # Sample a new goal
        # goal = goals[episode] 
        # randomly sample a goal from goals
        goal = goals[np.random.randint(0, len(goals))]
        # print(f" --- Episode {episode}", "Goal:", goal)

        # Reinitialize agent state (optional: reset env or reuse state)
        planner.planned_path = None  # Reset the planner's path
        planner.update_visited(environment_dstar.agent_state)
        
        
        environment_dstar.goal = goal  # Set the goal in the environment
        environment_rgl.goal = goal  # Set the goal in the environment
        # print(state)

        start_rgl = time.process_time()
        trajectory_rgl, _, success_rgl = run_rgl_episode(
            environment_rgl,
            agent_rgl,
            environment_rgl.agent_state.copy(),
            goal,
            verbose=VERBOSE,
        )
        runtime_rgl = time.process_time() - start_rgl

        start_dstar = time.process_time()
        trajectory_dstar, _, success_dstar = run_dstar_episode(
            environment_dstar,
            agent_dstar,
            planner,
            environment_dstar.agent_state.copy(),
            goal,
            verbose=VERBOSE,
        )
        runtime_dstar = time.process_time() - start_dstar

        
        # plot_trajectory_on_environment(trajectory_dstar, environment_dstar, wall_grid=np.fliplr(planner.memory_grid), nodes_only=False, grid_size=GRID_SIZE, title=f"D* Episode {episode+1} | Steps: {len(trajectory_dstar)}")
        # plot_trajectory_on_environment(trajectory_rgl, environment_rgl, wall_grid=np.fliplr(clean_maze), nodes_only=False, grid_size=GRID_SIZE, title=f"RGL Episode {episode+1} | Steps: {len(trajectory_rgl)}")

        if success_rgl:
            success_count_rgl += 1
        
        if success_dstar:
            success_count_dstar += 1
        # else:
        #     plot_trajectory_on_environment(trajectory_dstar, environment_dstar, wall_grid=np.fliplr(planner.memory_grid), nodes_only=False, grid_size=GRID_SIZE, title=f"D* Episode {episode+1} | Steps: {len(trajectory_dstar)}")
        
        # record only if both are successful
        valid_attempt = success_rgl and success_dstar

        if valid_attempt:
            steps_rgl.append(len(trajectory_rgl))
            steps_dstar.append(len(trajectory_dstar))
            runtimes_rgl.append(runtime_rgl)
            runtimes_dstar.append(runtime_dstar)
            episode_trajectories_rgl.append(trajectory_rgl)
            episode_trajectories_dstar.append(trajectory_dstar)
            success_total += 1
            prev_state = environment_dstar.agent_state.copy()
            
        else:
            # environment_dstar.agent_state = prev_state.copy()
            # environment_rgl.agent_state = prev_state.copy()
            environment_dstar.agent_state =  goal.copy()
            environment_rgl.agent_state = goal.copy()

        status_line = (
            f"[sim {sim}] [attempt {attempt_count}] "
            f"[RGL {success_count_rgl}/{attempt_count}] "
            f"[D* {success_count_dstar}/{attempt_count}] "
            f"| {'Valid Success' if valid_attempt else 'Invalid Attempt'} "
            f"({success_total}/{num_goal_samples} valid)"
        )
        print(status_line)
            
            
    
        total_steps_rgl += len(trajectory_rgl)
        total_steps_dstar += len(trajectory_dstar)
        

    print(f"\n=== Summary ===")
    print(f"Success RGL: {success_count_rgl}/{num_goal_samples} episodes")
    print(f"Total steps taken RGL: {total_steps_rgl}")
    print('----------------------------')
    print(f"Success D*: {success_count_dstar}/{num_goal_samples} episodes")
    print(f"Total steps taken D*: {total_steps_dstar}")
    print('----------------------------')
    print(f"Success Both: {success_total}/{num_goal_samples} episodes")
    # store steps_rgl and steps_dstar for each simulation in pandas in GOALS_PATH as csv
    
    df = pd.DataFrame(
        {
            'steps_rgl': steps_rgl,
            'steps_dstar': steps_dstar,
            'runtime_rgl': runtimes_rgl,
            'runtime_dstar': runtimes_dstar,
        }
    )
    df.to_csv(STATS_PATH + f'steps_comparison_simulation_{sim}.csv', index=False)
    
    





