import random
import time
import os, sys, io
from datetime import datetime
import pandas as pd
import numpy as np
from phrl.generator.ugrid_gen import grid_config_vary_wall_hole_dist, scalar_distance_to_prob, normalize_probs_grids
from phrl.planner.mcts import MCTSPlanner, weighted_avg, uniform_avg, planner
from configs.config import PROJECT_PATH

## pybamcp imports
from pybamcp.mgrid import MiniGrid
from pybamcp.sampler import LazyHNGBSampler
from pybamcp.bamcp import BAMCPParams
from pybamcp.experiment import Experiment

# fix seed for reproducibility
seed = 10
random.seed(seed)
np.random.seed(seed)


log_msg = "bamcp_planner local_det with "

num_seeds = 5
##!------ PARAMETERS
#===================
SAMPLER_METHOD = "det_local"  # ("dirichlet", "det_local", "det_global")
prob_type = 1 # 0: highly random, 1: less random and 2: deterministic
grid_axis = "vertical"  # 'horizontal' or 'vertical' or 'both'
ITER = 1000  # for moving wall
ce = 5.0  # exploration constant, 0.01, 0.1, 1.0, 1.5
need_obstacle = False # whether to add some obstacles in the grid
bin_range = 2.0  # bin range for linear scoring (increase this make the distribution more uniform, decrease this make it more peaky)

## ==== Fixed parameters ====
lr = 0.96
MAX_STEPS= 200 # xNxN # only used in rollout


## --algo setup

START = (0, 0)
GOAL = (9, 9)
GRID = 10




# --- log setup (drop-in) ---
run_id = datetime.now().strftime("%y%m%d-%H%M%S")
if grid_axis == "both":
    ga = "b"
elif grid_axis == "horizontal":
    ga = "h"
else:
    ga = "v"

log_dir = PROJECT_PATH + f"/logs/submission/bamcp/obst_{'T' if need_obstacle else 'F'}/{ga}/"
os.makedirs(log_dir, exist_ok=True)

# build a descriptive filename; customize fields as you like
fpath = os.path.join(
    log_dir,
    f"bamcp_{SAMPLER_METHOD}_{prob_type}_{run_id}.log"
)


# open the log file (line-buffered)
_log_fh = open(fpath, "a", buffering=1, encoding="utf-8")
sys.stdout = _log_fh
sys.stderr = _log_fh

print(f"[LOG] writing all prints & errors to: {fpath}")
print(f"Grid Axis: {grid_axis}, ITER: {ITER}, c_puct: {ce}, need_obstacle: {need_obstacle}, bin_range: {bin_range}, num_seeds: {num_seeds}, seed: {seed}")
print(f'Samopler Method: {SAMPLER_METHOD}, Prob Type: {prob_type}, LR: {lr}, MAX_STEPS: {MAX_STEPS}')
print('====================Log Message=====================')
print(log_msg)
print('==================================================== \n')



#! -----grid hypotheses
grids_hypo = grid_config_vary_wall_hole_dist(GRID, START=START, GOAL=GOAL, orientation=grid_axis)
grids_hypo = scalar_distance_to_prob(grids_hypo, mode="linear", bin_range=bin_range)  # {"softmax","linear","power","inverse","logistic","threshold","rank"}

# obstacles(single grid)
obstacle_grid = np.zeros((GRID,GRID), dtype=int)

if need_obstacle:
    #put some obstacles in the grid
    obstacle_grid[3, 3] = 1
    obstacle_grid[3, 4] = 1
    obstacle_grid[3, 5] = 1
    obstacle_grid[3, 6] = 1

# Overlay the obstacles onto the grid configurations
belief_world = []
belief_hypo = []
for ix, g, p in grids_hypo:
    og= np.maximum(obstacle_grid, g)  # overlay obstacles
    _, _, path_list = planner.run([(0, og)], START, GOAL, setting='known', init_cost=0)
    # print(path_list)
    if path_list[0] is not None:  # only keep grids with valid path
        belief_world.append((ix, og, p))
        belief_hypo.append((ix, g, p))

# some envs hypothesis may be filtered out due to no valid path, so normalize again
belief_world = normalize_probs_grids(belief_world)  # normalize probs after filtering
belief_hypo = normalize_probs_grids(belief_hypo)  # normalize probs after filtering

dstar_grids = [(x, y) for (x, y, _) in belief_world]

# grids = generate_configurations(GRID, START, GOAL)
print("Generated {} configurations".format(len(belief_hypo)), "| with obstacles {}".format(len(belief_world)))
print(obstacle_grid)

# check probabilities sum to 1
total_prob = sum([p for _, _, p in belief_world])
print("Total Probability:", total_prob)

# Allowed moves — consistent with origin='upper'
MOVE_MAP = {
    'U': (-1, 0),  # move up (row - 1)
    'D': (1, 0),   # move down (row + 1)
    'L': (0, -1),  # move left (col - 1)
    'R': (0, 1),   # move right (col + 1)

    'DL': (1, -1),  # move left-down (row + 1, col - 1)
    'DR': (1, 1),   # move right-down (row + 1, col + 1)
    'UL': (-1, -1), # move left-up (row - 1, col - 1)
    'UR': (-1, 1),  # move right-up (row - 1, col + 1)
}


ACT = ['U', 'D', 'L', 'R', 'DL', 'DR', 'UL', 'UR']  # directions toward goal
print('Number of actions:', len(ACT))

### ========= === D* planner for baseline comparison
print('===================== \n')
print("D* Planner on all valid hypothesis grids (with obstacles)")
d_star_time = time.process_time()  #time.perf_counter()
avg_cost, cost_list, path_list = planner.run(dstar_grids, START, GOAL, memory_grid=obstacle_grid, setting='online', init_cost=0)
d_star_time_end = time.process_time()  #time.perf_counter()
print(f"D* Planning Time over {len(dstar_grids)} grids: {d_star_time_end - d_star_time:.2f} seconds")
print("D* Average (Uniform) Cost:", avg_cost)
print("Cost List:", cost_list)
# take weighted average of cost_list with weights as probabilities
print('---------------------- \n')

print('=====================> Weighted Average')
#~ weighted average cost
weighted_avg_cost = weighted_avg(belief_hypo, cost_list)
print("D* Average (Weighted) Cost:", weighted_avg_cost)
print('===================== \n')
#~ optimal cost if environment is known
avg_cost, cost_list, path_list = planner.run(dstar_grids, START, GOAL, memory_grid=obstacle_grid, setting='known', init_cost=0)
print("Optimal (if env is known) Average Cost:", avg_cost)

print('--------------------- \n')
weighted_avg_cost = weighted_avg(belief_hypo, cost_list)
print("Optimal (if env is known) Average (Weighted) Cost:", weighted_avg_cost)

print('===================== \n')

print('obstacle grid:\n', obstacle_grid)

print("-------MCTS Planner")

# grids_hypo: list of (index, g, prob)
# obstacle_grid: single grid of obstacles (current knowledge)
# grid: list of (index, grids_hypo+obstacle, prob)



u_avg_cost_list = []
w_avg_cost_list = []
run_times = []
for i in range(num_seeds):
    print(f"----- Seed {i+1}/{num_seeds} -----")
    random.seed(seed + i)
    np.random.seed(seed + i)
    env_costs = []
    t_start = time.process_time() #time.perf_counter()
    for ix, grid_config, p in belief_world:
        
        # print(f"Grid Index: {ix}, Probability: {p:.4f}\n", g)
        
        env = MiniGrid(
                grid_config=grid_config,
                start=START,
                goal=GOAL,
                discount=lr,
                use_rewpot=True,
            )
        
        sampler = LazyHNGBSampler(base=env, method=SAMPLER_METHOD, prob_type=prob_type,)
        params = BAMCPParams()
        params.verbose = False
        params.exploration_constant = ce
        params.num_simulations = ITER
        params.max_depth = env.get_horizon(accuracy=0.01, undiscounted_horizon=100)
        params.eps = 0.2

        exp = Experiment(real=env, simulator=env, params=params, sampler=sampler)
        trajectory = exp.run(T=MAX_STEPS)
        
        
        # run BAMCP
        gc_cost = getattr(env, "curr_cost", None)
        print(f"Grid Index: {ix}, Probability: {p:.4f} | Cost: {gc_cost:.2f}")
        
        env_costs.append((ix, gc_cost))
    
    
    
    t_end = time.process_time() #time.perf_counter()
    run_times.append(t_end - t_start)
    print(f"BAMPC Planning Time: {t_end - t_start:.2f} seconds")
    # Pick best action at root
    
    u_avg = uniform_avg(belief_world, env_costs)
    w_avg = weighted_avg(belief_world, env_costs)

    u_avg_cost_list.append(u_avg)
    w_avg_cost_list.append(w_avg)
    print(f"BAMCP: Average Cost: {u_avg:.2f}", f"| Weighted Average Cost: {w_avg:.2f}")


print('Average BAMCP Planning Time over {} runs: {:.2f} seconds +- {:.2f}'.format(num_seeds, np.mean(run_times), np.std(run_times)))

print('---Done----')

print(f"Average (uniform) Strategy Cost:", f"{np.mean(u_avg_cost_list):.2f}", "±", f"{np.std(u_avg_cost_list):.2f}")
print('Average (uniform) Strategy', [round(x, 2) for x in u_avg_cost_list])
print('---')
print(f"Average (weighted) Strategy Cost:", f"{np.mean(w_avg_cost_list):.2f}", "±", f"{np.std(w_avg_cost_list):.2f}")
print('Average (weighted) Strategy', [round(x, 2) for x in w_avg_cost_list])
    # visualize_tree(mcts_planner.root, max_depth=MAX_DEPTH, filename=f"mcts_{start_where}_4x4.pdf")

