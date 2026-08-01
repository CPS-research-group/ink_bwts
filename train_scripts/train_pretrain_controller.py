"""Script to launch training with no walls (pretraining of the controller)"""
from datetime import datetime


from phrl.controller.trainer import Trainer
from envs import MapsIndex, EnvironmentIndex
from phrl.controller.trainer import pretrain_controller
from phrl.utils import Stopwatch

######### Configs
env_name = "point_maze" # ant_maze or point_maze
map_name = "hard_prior"  # u_room
########


# Execution Setting
num_simulations = 5 # 

## Maps
    # U_ROOM = "u_room"
    # FOUR_ROOMS = "four_rooms"
    # MEDIUM = "medium_maze"
    # HARD = "hard_maze"
    ## EXTREME = "extreme_maze"

# Point Maze
if env_name == "point_maze":
    env_tag = EnvironmentIndex.POINT_MAZE
elif env_name == "ant_maze":
    env_tag = EnvironmentIndex.ANT_MAZE
else:
    raise ValueError("Environment name not recognized.")

# Map selection
if map_name == "four_rooms":
    map_tag = MapsIndex.FOUR_ROOMS
elif map_name == "medium":
    map_tag = MapsIndex.MEDIUM
elif map_name == "hard":
    map_tag = MapsIndex.HARD
elif map_name == "u_room":
    map_tag = MapsIndex.U_ROOM
elif map_name == 'four_rooms_prior':
    map_tag = MapsIndex.FOUR_ROOMS_PRIOR
elif map_name == 'medium_prior':
    map_tag = MapsIndex.MEDIUM_PRIOR
elif map_name == 'hard_prior':
    map_tag = MapsIndex.HARD_PRIOR
else:
    raise ValueError("Map name not recognized.")

## Agent
agent_tag = 'PRL'

#### Set up the simulation settings from above information
# Set up a general settings that will be the same for every simulation launched by this script
launch_name = __file__.split("/")[-1].split(".")[0]  # launch_name = File name.




stopwatch = Stopwatch()
stopwatch.start()
# For each specific settings in our settings list, launch <nb_seeds> simulations with these settings


for sim_id in range(num_simulations):
    trainer = Trainer(environment_tag=env_tag, agent_tag=agent_tag, map_tag=map_tag)
    trainer.simulation_name = "PRL"
    seed = sim_id
    trainer.initialize(seed=seed)  # Initialize the settings with the seed
    print("LAUNCHING NEW SIMULATION")
    print("  - sim_id: ", sim_id)
    print("  - settings: \n", trainer)
    
    pretrain_controller(trainer)
    
    print("\n" * 3)
    

stopwatch.stop()