"""
A script to test goal based RL agent, that are used to reach sub-goals.
"""
import math
import os
import pickle
import random
import sys
from copy import deepcopy, copy
from os.path import isdir
from statistics import mean
from datetime import timedelta

import networkx as nx
import numpy
import numpy as np
import torch
from gym.spaces import Box
from gym.spaces import Discrete

# agents
from phrl.controller.agents import AgentsIndex, Agent, GoalConditionedAgent, RGL, REO_RGL, TC_RGL, SORB, SGM, TILO, HER, SAC, DQN

# envs
from envs import MapsIndex, EnvironmentIndex, GoalConditionedPointEnv, AntMaze
from envs.ant_maze.HAC_ant_environment import HACAntEnvironment

# utils
from phrl.utils import create_dir, save_image, Stopwatch, get_dict_as_str
from configs.config import PROJECT_PATH




class SimulationInformation:
    """
    Holds stowpwatch, output_directory and num of pre_train_interations and simulation information"""
    def __init__(self):
        self.id = 0
        self.project_path = PROJECT_PATH
        self.output_directory = None
        self.seeds = {}
        self.outputs_directory = ""
        self.nb_interactions = 0

        # Stopwatches

        self.pre_train_nb_interactions = 0
        self.pre_training_stopwatch = Stopwatch()
        # The durations measured by the two stopwatches bellow is included in the one measured by the stopwatch above.
        self.pre_training_learning_stopwatch = Stopwatch()
        self.pre_training_env_step_stopwatch = Stopwatch()
        # '--> Cost of the environment to process. Independent of the agent. Same for the one bellow.

        self.training_stopwatch = Stopwatch()
        # The durations measured by every stopwatch bellow is included in the one measured by the stopwatch above.
        self.learning_stopwatch = Stopwatch()  # Also include the time to take an action. (aka cost specific to algorithm)
        self.env_steps_stopwatch = Stopwatch()
        self.evaluation_stopwatch = Stopwatch()
        self.output_generation_stopwatch = Stopwatch()

    def dict(self):
        return {
            "simulation id": str(self.id),
            "output_directory": str(self.output_directory),
            "seeds": self.seeds,
            "outputs directory": str(self.outputs_directory),
            "nb interactions": str(self.nb_interactions),
            "pre training nb interactions": str(self.pre_train_nb_interactions),
            "pre training duration": str(self.pre_training_stopwatch),
            "pre training learning duration": str(self.pre_training_learning_stopwatch),
            "pre training env step duration": str(self.pre_training_env_step_stopwatch),
            "training duration": str(self.training_stopwatch),
            "learning duration": str(self.learning_stopwatch),
            "env_steps duration": str(self.env_steps_stopwatch),
            "evaluation duration": str(self.evaluation_stopwatch),
            "output generation duration": str(self.output_generation_stopwatch),
        }


class Trainer:

    """
    We put settings in a class, so we can easily modify them in the launch script and give the modified instance
    to the main.py script.
    More useful than just a python file when we want to compare the same algorithm with some different values for a
    specific hyperparameter. We can do a for loop on the list of desired values to test, modify the instance, and give
    it to the main() (we do it in launch_simulations.py).
    """
    def __init__(self, environment_tag=EnvironmentIndex.GRID_WORLD, map_tag=MapsIndex.FOUR_ROOMS,
                 agent_tag='PRL', simulation_id=None, pre_train_in_playground=None):
        self.device = torch.device("cpu")
        self.environment_tag = environment_tag
        self.map_tag = map_tag
        self.agent_tag = agent_tag
        self.simulation_id = simulation_id
        self.simulation_name = str(self.agent_tag).split(".")[-1]
        # '--> A simulation name specific to this simulation. Simulation name is important since it will be used to set
        #      the default outputs directory name. Run many simulation with the same agent but with different
        #      hyperparameter will lead to have one directory that contains every simulation, without knowing which
        #      simulation have which parameters. (NB: as a security, simulations settings is always saved in a
        #      "simulation_settings.pkl" file inside the output directory, but set a relevant name make outputs
        #      management more handy).
        self.redirect_std_output = False


        if self.environment_tag == EnvironmentIndex.POINT_MAZE:
            self.pre_train_nb_time_steps_per_episode = 100
            self.pre_train_nb_episodes = 150   
        elif self.environment_tag == EnvironmentIndex.ANT_MAZE:
            self.pre_train_nb_time_steps_per_episode = 150
            self.pre_train_nb_episodes = 3000
        else:
            raise NotImplementedError("Unknown environment tag.")

        self.control_only_agent_max_steps = 100  # By brute agent we mean agent that do not plan sub-goals (like DQN, SAC, ...)
        self.nb_interactions_before_evaluation = 1000
        if environment_tag == EnvironmentIndex.ANT_MAZE:
            self.nb_interactions_before_evaluation = 6000
        self.nb_episodes_before_evaluation = 10  # For agents with fixed episode duration
        self.nb_tests_per_evaluation = 30
        self.agents_params = {}

    def get_simulation_description(self):
        return str(self.environment_tag.value) + " " + str(self.map_tag.value) + ", with name " + self.simulation_name

    def __str__(self):
        return get_dict_as_str(vars(self))

    def set_seed(self, seed):
        """
        Set the seed for the random number generator of numpy, torch and python
        :param seed: int
        :return:
        """
        random.seed(seed)  # Python random module
        numpy.random.seed(seed)  # NumPy
        torch.manual_seed(seed)  # PyTorch (CPU)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)  # All GPU devices

        # Ensures reproducibility (at the cost of performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Optional: set environment-level hash seed
        os.environ["PYTHONHASHSEED"] = str(seed)

    def init_environment(self):
        """
        Initialize the environment
        :return: environment
        """
        if self.environment_tag == EnvironmentIndex.POINT_MAZE:
            environment = GoalConditionedPointEnv(map_name=self.map_tag.value, reset_anywhere=True) # true makes better exploration
        elif self.environment_tag == EnvironmentIndex.ANT_MAZE:
            environment = AntMaze(maze_name=self.map_tag.value)
        else:
            raise NotImplementedError("Unknown environment type")
        self.environment = environment
    
    def init_agent(self):
        # Initialise agent
        
        if self.environment_tag == EnvironmentIndex.POINT_MAZE:
            # agent = HER(SAC, state_space=self.environment.state_space, action_space=self.environment.action_space, **self.agents_params)
            agent = TILO(SAC, state_space=self.environment.state_space, action_space=self.environment.action_space, **self.agents_params)
        
        elif self.environment_tag == EnvironmentIndex.ANT_MAZE:
            # self.pre_train_nb_episodes = 3000
            # self.pre_train_nb_time_steps_per_episode = 150
            state_to_goal_filter = [True] * 2 + [False] * 27
            goal_space = Box(low=self.environment.state_space.low[state_to_goal_filter],
                             high=self.environment.state_space.high[state_to_goal_filter])
            
            ### NEW
            agent = TILO(SAC, state_space=self.environment.state_space, action_space=self.environment.action_space,
                         goal_space=goal_space, batch_size=500, buffer_max_size=1e6, actor_alpha=0.1, **self.agents_params)
            # agent = HER(SAC, state_space=self.environment.state_space, action_space=self.environment.action_space,
            #              goal_space=goal_space, batch_size=500, buffer_max_size=1e6, actor_alpha=0.1, **self.agents_params)

        
        else:
            raise Exception("Unknown agent environment name")
        
        self.agent = agent


    def initialize(self, seed = 0):
        self.simulation_information = SimulationInformation()
        self.simulation_information.seeds = seed
        
        # Set the seed for the random number generator of numpy, torch and python for reproducibility
        self.set_seed(seed)
        
        # Initialise environment
        self.init_environment()
        
        # Initialise agent
        self.init_agent()
                
        
        
        # Create a directory for this simulation and set the stdout into a file inside this directory
        # self.simulation_information.outputs_directory = os.path.dirname(os.path.abspath(__file__))
        self.simulation_information.outputs_directory += self.simulation_information.project_path + "/outputs/pre_training/" + self.environment_tag.value + "/" + self.map_tag.value + "/" + self.agent.name + "/"
        create_dir(self.simulation_information.outputs_directory)

        if self.simulation_id is None:
            # Get filename: Iterates through saved simulations to find an available id
            simulation_id = 0  # Will be incremented for each saved simulation we find.
            for filename in os.listdir(self.simulation_information.outputs_directory):
                if filename.startswith('simulation_'):
                    try:
                        current_id = int(filename.replace("simulation_", ""))
                    except ValueError:
                        continue
                    simulation_id = max(simulation_id, current_id + 1)
            self.simulation_information.simulation_id = simulation_id
        else:
            self.simulation_information.simulation_id = self.simulation_id


        self.simulation_information.outputs_directory += "simulation_" + str(self.simulation_information.simulation_id) + "/"

            
        # Redirect stdout to a file within this directory
        if self.redirect_std_output:
            sys.stdout = open(self.simulation_information.outputs_directory + 'standard_output.txt', 'w')

        





def pretrain_controller(init_config):
    """
    Build a simulation, run it, and save its results in a new output directory.
    @param settings: simulation settings.
    """
    # assert isinstance(settings, Settings)

    agent = init_config.agent
    environment = init_config.environment
    simulation_information = init_config.simulation_information
    
    
    agent.reset()
    print("#################")
    print("Running a simulation on " + init_config.environment_tag.name + " ...")
    print("Agent ", agent.name, sep='')
    print("Map ", init_config.map_tag.value, sep='')
    print("Simulation id: ", init_config.map_tag.value, "/", agent.name, "/simulation_", simulation_information.id, sep='')
    print("#################")
    if not os.path.isdir(simulation_information.outputs_directory + "save/"):
        # There is no save for the current simulation, so the pre-training should be done.

        
        
        pre_train_env_map_name = str(MapsIndex.EMPTY.value)
        
        
        if init_config.environment_tag == EnvironmentIndex.POINT_MAZE:
            pre_train_environment = GoalConditionedPointEnv(map_name=pre_train_env_map_name)
        elif init_config.environment_tag == EnvironmentIndex.ANT_MAZE:
            pre_train_environment = AntMaze(maze_name=pre_train_env_map_name, random_orientation=True)
        else:
            raise NotImplementedError("Unknown environment type")

            
        # Load pre_training information
        print('##### Pre-Training the agent #####')
        start_state, reached_goals = pre_train_gc_agent_modified(init_config, simulation_information, pre_train_environment, agent)
        print('##### Done pre-training #####')
        
        # save agent model
        print('##### Storing Agent #####')
        agent.save(simulation_information.outputs_directory + "save/")
        
        

    if hasattr(agent, "reachability_graph"):
        print("nb_nodes = ", len(list(agent.reachability_graph.nodes)))



def pre_train_gc_agent_modified(settings, simulation_information, environment, agent):
    simulation_information.pre_training_stopwatch.start()
    print("Pretraining low level agent ... please wait a bit ...")
    pre_training_agent = agent
    nb_interactions = 0
    reached_goals = []
    results = []
    start_state = None
    if isinstance(agent, TC_RGL):
        last_trajectory = []
    simulation_information.pre_training_learning_stopwatch.start()

    if isinstance(environment, AntMaze):
        nb_episodes_before_reset = 5
        nb_episodes_since_last_reset = 0
        max_goal_distance = 0
    eps_data = []
    d = 0
    for episode_id in range(settings.pre_train_nb_episodes):
        simulation_information.pre_training_learning_stopwatch.stop()
        simulation_information.pre_training_env_step_stopwatch.start()
        if isinstance(environment, AntMaze):
            reset_state, goal = environment.reset()
        else:
            state, goal = environment.reset()
            
        simulation_information.pre_training_env_step_stopwatch.stop()
        simulation_information.pre_training_learning_stopwatch.start()
        
        if isinstance(environment, AntMaze):

            # Ant-Maze pretraining reset procedure define in the paper
            if nb_episodes_since_last_reset == nb_episodes_before_reset:
                nb_episodes_since_last_reset = 0
            if nb_episodes_since_last_reset == 0:
                state = reset_state
            else:  # Don't reset
                state[:2] = reset_state[:2]
            nb_episodes_since_last_reset += 1
            
            ##--- SAMPLE GOAL --##
            #
            # Sample angle from 0 to 360
            r = random.random() * 2 * math.pi
            # Sample distance
            d = math.sqrt(random.random()) * max_goal_distance
            # Compute goal coordinates
            goal[:2] = np.array([math.cos(r) * d, math.sin(r) * d]) + state[:2].copy()
            environment.goal = goal
        
        
        # Ate the end of the pre-training, the agent will have an accuracy of 1 (100 %). Then, we add every goals to
        # the reached goals list, so we can have more goals, even if they hasn't been reached yet.
        reached_goals.append(goal)
        if start_state is None:
            start_state = state.copy()
        state_to_agent = state.copy()
        # make x and y input 0
        state_to_agent[0] = 0
        state_to_agent[1] = 0
        pre_training_agent.start_episode(state, goal)
        
        

        reached = False
        done = False

        directory = simulation_information.outputs_directory + "exploration_image/"
        
        create_dir(directory)
        
        

        traj = []
        steps_in_ep = 0
        for interaction_id in range(settings.pre_train_nb_time_steps_per_episode):
            traj.append(state)
            state_to_agent = state.copy()
            # make x and y input 0
            state_to_agent[0] = 0
            state_to_agent[1] = 0
            # print(state_to_agent)
            # print(goal_to_agent)
            action = pre_training_agent.action(state)

            simulation_information.pre_training_learning_stopwatch.stop()
            simulation_information.pre_training_env_step_stopwatch.start()
            # print(state[:2], goal[:2])
            state, reward, reached = environment.step(action)
            # print('state-goal',state[:2], environment.goal[:2])
            simulation_information.pre_training_env_step_stopwatch.stop()
            simulation_information.pre_training_learning_stopwatch.start()

            
            state_to_agent = state.copy()
            # make x and y input 0
            state_to_agent[0] = 0
            state_to_agent[1] = 0
            pre_training_agent.process_interaction(action, reward, state, done, learn=True) # epsiode trajectory is stored in temporary list

            nb_interactions += 1
            steps_in_ep += 1
            if reached:
                break
        # print('state-goal',state[:2], environment.goal[:2])
        plot_trajectory_on_environment(traj, environment, directory, str(episode_id) + ".png")
        
        results.append(1 if reached else 0)
        
        if isinstance(environment, (AntMaze, HACAntEnvironment)):
            if reached:
                if isinstance(environment, AntMaze):
                    max_goal_distance = min(max_goal_distance + 0.1, 7)
                else:
                    max_goal_distance = min(max_goal_distance + 0.1, 5)
            else:
                max_goal_distance = max(max_goal_distance - 0.1, 0)

        if len(results) > 20:
            last_20_average = mean(results[-20:])
        else:
            last_20_average = mean(results)
        
        # print("Episode ", episode_id, "; average accuracy over last 20 episodes = ", last_20_average * 100, "% ")
        if isinstance(environment, AntMaze):
            print("Episode ", episode_id, " steps",steps_in_ep ,"; average accuracy over last 20 episodes = ", last_20_average * 100,
                  "%; max_goal_distance = ", d, "        ", sep="")
        else:
            print("Episode ", episode_id, ";Interaction", steps_in_ep ," |average accuracy over last 20 episodes = ", last_20_average * 100, "%        ")
        
        eps_data.append(np.array([episode_id, last_20_average * 100, steps_in_ep]))
        if episode_id == settings.pre_train_nb_episodes - 2:
            print(end="\x1b[2K")
        pre_training_agent.stop_episode() # goal relabelling is done here and entry to replay buffer

        
    simulation_information.pre_training_learning_stopwatch.stop()
    simulation_information.pre_training_stopwatch.stop()
    simulation_information.pre_train_nb_interactions = nb_interactions
    simulation_information.nb_interactions += nb_interactions
    np.save(simulation_information.outputs_directory + "eps_data.npy", np.array(eps_data))

    return start_state, reached_goals





"""
Miscellaneous
"""

def plot_trajectory_on_environment(traj, environment, directory, file_name, nodes_only=False):
    """
    Plot the given graph over the environment background.
    The result image is plotted in matplotlib if matplotlib == True, or is returned otherwise.
    """
    # Build image
    image = environment.render()

    # Fill image
    #  - Build nodes
    for state in traj:
        environment.place_point(image, state, [125, 255, 0], width=2)

    #  - Build edges
    if not nodes_only:
        for i in range(0, len(traj)-1):
            color = [0, 255, 0]
            environment.place_edge(image, traj[i], traj[i+1], color, width=2)
    
    # Save image
    create_dir(directory)  # Make sure the directory exists
    save_image(image, directory, file_name)


