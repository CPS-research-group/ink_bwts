import copy
import warnings
from datetime import datetime
import socket

import numpy as np
import pandas as pd

from phrl.rgl import Settings
from envs import MapsIndex, EnvironmentIndex
from phrl.controller.agents import AgentsIndex
from phrl.rgl import simulation_first_goal
from phrl.utils import send_discord_message, EmptyWebhookLinkError, Stopwatch

from configs.config import PROJECT_PATH

############### Configuration ###############
maze_name = "hard_maze" # four_rooms, medium_maze, hard_maze
#############################################
# Set up a list of specific settings that we want to test (with different hyper parameters for example)
settings_set = []

## Maps
# U_ROOM = "u_room"
# FOUR_ROOMS = "four_rooms"
# MEDIUM = "medium_maze"
# HARD = "hard_maze"

if maze_name == 'four_rooms':
    sim_time = "20260116-091427"
elif maze_name == 'medium_maze':
    sim_time = "20260116-103445"
elif maze_name == 'hard_maze':   
    sim_time = "20260116-145223"
else:
    raise ValueError("time stamp not found.")

if maze_name == 'four_rooms':
    map_tag = MapsIndex.FOUR_ROOMS
elif maze_name == 'medium_maze':
    map_tag = MapsIndex.MEDIUM
elif maze_name == 'hard_maze':   
    map_tag = MapsIndex.HARD
else:
    raise ValueError("Maze name not recognized.")

settings = Settings(environment_tag=EnvironmentIndex.POINT_MAZE, agent_tag=AgentsIndex.RGL,
                    map_tag=map_tag)
# settings = Settings(environment_tag=EnvironmentIndex.ANT_MAZE, agent_tag=AgentsIndex.RGL,
#                     map_tag=MapsIndex.MEDIUM)

### RGL
settings.simulation_name = "RGL"
settings_set.append(settings)


stopwatch = Stopwatch()
stopwatch.start()
# For each specific settings in our settings list, launch simulations across every start/goal pair
nb_simulations = 0

# load star and goal csv files
start_goal_df = pd.read_csv(PROJECT_PATH + f"/logs/submission/point_maze/{maze_name}/sg_pair/{sim_time}/sg_pair.csv")
# logs/submission/point_maze/four_rooms/sg_pair/20260116-083813
# Flatten dataframe rows into (start, goal) tuples of numpy arrays for downstream use
sg_pairs = [
    (
        np.array([row.start_x, row.start_y], dtype=float),
        np.array([row.goal_x, row.goal_y], dtype=float),
    )
    for _, row in start_goal_df.iterrows()
]


for specific_settings in settings_set:
    for pair_id, (start, goal) in enumerate(sg_pairs):
        specific_settings.simulation_id = pair_id
        print("LAUNCHING NEW SIMULATION")
        print("  - sg_pair_id:", pair_id)
        print("  - settings: \n", specific_settings)
        simulation_first_goal(specific_settings, sg_pair=(start, goal))
        print("\n" * 3)
        nb_simulations += 1

stopwatch.stop()

