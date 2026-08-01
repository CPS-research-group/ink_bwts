import copy
import sys
import warnings
from datetime import datetime
import socket

from phrl.rgl import Settings
from envs import MapsIndex, EnvironmentIndex
from phrl.controller.agents import AgentsIndex
from phrl.rgl import simulation
from phrl.utils import Stopwatch


# Script settings
nb_seeds = 5

# Set up a general settings that will be the same for every simulation launched by this script
launch_name = __file__.split("/")[-1].split(".")[0]  # launch_name = File name.

# Set up a list of specific settings that we want to test (with different hyper parameters for example)
settings_set = []

## Maps
    # U_ROOM = "u_room"
    # FOUR_ROOMS = "four_rooms"
    # MEDIUM = "medium_maze"
    # HARD = "hard_maze"

settings = Settings(environment_tag=EnvironmentIndex.POINT_MAZE, agent_tag=AgentsIndex.RGL,
                    map_tag=MapsIndex.HARD)
# settings = Settings(environment_tag=EnvironmentIndex.ANT_MAZE, agent_tag=AgentsIndex.RGL,
#                     map_tag=MapsIndex.MEDIUM)
settings.simulation_name = "RGL"
settings_set.append(settings)


stopwatch = Stopwatch()
stopwatch.start()
# For each specific settings in our settings list, launch <nb_seeds> simulations with these settings
nb_simulations = 0
for specific_settings in settings_set:
    for seed_id in range(nb_seeds):

        # Find forced seed
        try:
            option_index = sys.argv.index("--seed_id")
            forced_based_seed_id = int(sys.argv[option_index + 1])
            # NB: forced_based_seed_id is the id of the first seed
            specific_settings.simulation_id = forced_based_seed_id + seed_id
        except ValueError as e:
            pass  # Option has not been specified

        print("LAUNCHING NEW SIMULATION")
        print("  - seed_id: ", seed_id)
        print("  - settings: \n", specific_settings)
        simulation(specific_settings)
        print("\n" * 3)
        nb_simulations += 1

stopwatch.stop()
