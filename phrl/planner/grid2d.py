import heapq
import numpy as np
import random
from scipy.spatial.distance import cosine
from phrl.planner.dstar import DStarPlanner
from phrl.planner.mcts import bwts_planner, bwts_prior_planner



class PathPlanner2DGrid:
    def __init__(self, env, grid_size=20, cput=1.5, max_cost=100, iter_p_bw=1500, verbose=False):
        """
        Initializes the path planner with the environment, grid size, and algorithm.

        Args:
            env: The ObstacleMaze environment.
            grid_size: The size of the 2D memory grid.
            algorithm: "a_star" for A* search, "dijkstra" for Dijkstra's algorithm.
            state: concrete state of the agent
            cell_pos: abstracted cell position in the 2D grid
        """
        self.env = env
        self.grid_size = grid_size
        
        self.memory_grid = np.zeros((grid_size, grid_size))  # Memory grid storing detected walls
        self.visited_grid = np.zeros((grid_size, grid_size))  # Tracks which cells have been explored
       
        self.cell_size_x = self.env.width / self.grid_size # can be fraction
        self.cell_size_y = self.env.height / self.grid_size
        
        self.planned_path = None
        self.path_index = 0

        self.x_shift = self.env.width / 2
        self.y_shift = self.env.height / 2

        # have D* module
        self.dstar_plan = DStarPlanner()
        self.goal = None
        self.current_cell_steps = 0

        ##~ bwts parameters
        self.cput = cput  # exploration bonus for bwts
        self.max_cost = max_cost  # max cost for bwts
        self.iter_p_bw = iter_p_bw  # iterations per belief world in BWTS; only relevant for bwts_planner
        

        # use of d* planner
        # avg_cost, cost_list, path_list = dstar_plan.run([(0, true_grid)], start, goal, setting='online', init_cost=0, memory_grid=memory_grid)
        # avg_cost, cost_list, path_list = dstar_plan.run([(0, true_grid)], start, goal, setting='known', init_cost=0)

    
        self.verbose = verbose  # Verbose mode for debugging
        

    def is_valid_position(self, cell_pos):
        """Checks if a cell position is within bounds and not a wall."""
        cell_pos_x, cell_pos_y = cell_pos

        # Check strictly within bounds
        if not (0 <= cell_pos_x < self.memory_grid.shape[0] and
                0 <= cell_pos_y < self.memory_grid.shape[1]):
            return False

        # Check if the cell is free (not a wall)
        return self.memory_grid[cell_pos_x, cell_pos_y] == 0

    def reset(self):
        """Resets the path planner's memory and path."""
        self.memory_grid = np.zeros((self.grid_size, self.grid_size))
        self.visited_grid = np.zeros((self.grid_size, self.grid_size))
        self.planned_path = None
        self.path_index = 0
        self.current_cell_steps = 0

    def discretize_state(self, state):
        """
        Discretizes the continuous state space into grid coordinates with correct boundary handling.
        """
        x, y = state
        # need shifting to make it [0, width] and [0, height] [0, 40]^2
        x += self.x_shift
        y += self.y_shift
        cell_pos_x = min(self.grid_size - 1, max(0, int(x // self.cell_size_x)))
        cell_pos_y = min(self.grid_size - 1, max(0, int(y // self.cell_size_y)))
        return (cell_pos_x, cell_pos_y)

    def _update_memory_grid(self, state):
        """Updates the memory grid with the obstacle location and marks the cell as explored."""
        state_x, state_y = state
        if state_x is not None and state_y is not None:
            cell_pos_x, cell_pos_y = self.discretize_state((state_x, state_y))
            if self.memory_grid[cell_pos_x, cell_pos_y] == 1:
                return False # Already marked as obstacle
            else:
                self.memory_grid[cell_pos_x, cell_pos_y] = 1  # Mark as obstacle
                self.visited_grid[cell_pos_x, cell_pos_y] = 1  # Mark as explored
                if self.verbose:
                    print("--> Obstacle recorded at grid:", cell_pos_x, cell_pos_y)
        return True

    def update_visited(self, state):
        """
        Updates the visited grid with the obstacle location and marks the cell as explored.
        """
        cell_pos_x, cell_pos_y = self.discretize_state(state)
        # only if it is not a wall
        if self.memory_grid[cell_pos_x, cell_pos_y] != 1:
            self.visited_grid[cell_pos_x, cell_pos_y] = 1
        if self.verbose:
            print("--> Visited cell:", cell_pos_x, cell_pos_y)


    def compute_center(self, cell_pos):
        """Computes the center of the grid cell in real-world coordinates with shifts."""
        cell_pos_x, cell_pos_y = cell_pos
        center_x = cell_pos_x * self.cell_size_x + (self.cell_size_x / 2)
        center_y = cell_pos_y * self.cell_size_y + (self.cell_size_y / 2)
        return np.array([center_x - self.x_shift, center_y - self.y_shift], dtype=np.float32)

    
    def plan_path(self, start, goal, method="dstar", seed=None):
        """Plans a path from the current state to the goal using the selected algorithm."""
        # Discretize start and goal states
        self.goal = goal
        cell_pos_start = self.discretize_state(start)
        cell_pos_goal = self.discretize_state(goal)
        if method == "dstar":
            avg_cost, cost_list, path_list = self.dstar_plan.run([(0, self.memory_grid)], cell_pos_start, cell_pos_goal, setting='known', init_cost=0, allow_corner_cut=False)
            self.planned_path = path_list[-1] if path_list else None
        elif method == "bwts":
            path_bwts, _ = bwts_planner(
                self.memory_grid,
                cell_pos_start,
                cell_pos_goal,
                cput=self.cput,
                max_cost=self.max_cost,
                init_cost=0,
                seed=seed,
                iter_p_bw=self.iter_p_bw,
            )
            self.planned_path = path_bwts if path_bwts else None
        elif method == "bwts_prior":
            path_bwts, _ = bwts_prior_planner(
                self.memory_grid,
                cell_pos_start,
                cell_pos_goal,
                cput=self.cput,
                max_cost=self.max_cost,
                init_cost=0,
                seed=seed,
                iter_p_bw=self.iter_p_bw,
            )
            self.planned_path = path_bwts if path_bwts else None
        else:
            raise ValueError("Unknown planning method")

        
        self.path_index = 0
    
        if self.planned_path is None:
            if self.verbose:
                print("No path found!")
            return False
        else:
            if self.verbose:
                print(f"New path planned using A*: {self.planned_path}")
            return True


     
    def get_action_from_path(self, current_state):
        """Determines the next action to take based on the planned path."""
        if self.planned_path is None:
            return self.get_random_action(current_state)
        if self.path_index >= len(self.planned_path):
            return self.goal

        current_cell = self.discretize_state(current_state)
        

        # self.path_index = 0
        if current_cell == self.planned_path[self.path_index]:
            self.path_index += 1
            if self.path_index >= len(self.planned_path):
                if self.verbose:
                    print("Path completed")
                return self.goal

        next_cell = self.planned_path[self.path_index]
        # print('Next cell:', next_cell)
        
        if self.verbose:
            print("====> Current Grid", current_cell, "Next Target Grid", next_cell)
        return self.compute_center(next_cell) 

    def get_random_action(self, current_state):
        """Generates a random action (up, down, left, right). 
        If no valid neighbor exists, still tries a random one."""
        
        current_cell = self.discretize_state(current_state)

        # 4-neighborhood moves
        moves = [(-1, 0),  # left
                (1, 0),   # right
                (0, -1),  # down
                (0, 1)]   # up

        random.shuffle(moves)  # Shuffle for randomness

        # First, try valid moves
        for dx, dy in moves:
            neighbor = (current_cell[0] + dx, current_cell[1] + dy)
            if self.is_valid_position(neighbor):
                if self.verbose:
                    print("Random valid action to cell:", neighbor)
                return self.compute_center(neighbor)

        # If none are valid, force a random move anyway
        dx, dy = random.choice(moves)
        neighbor = (current_cell[0] + dx, current_cell[1] + dy)
        if self.verbose:
            print("No valid moves, forcing random action to cell:", neighbor)
        return self.compute_center(neighbor)
    
    def check_and_record_wall(self, intermediate_goal, next_state, threshold_steps=10):
        """Checks if the agent has reached the target cell within a threshold number of steps.
        If not, marks the target cell as a wall in the memory grid."""
        target_cell = self.discretize_state(intermediate_goal)
        next_cell = self.discretize_state(next_state)

        if next_cell == target_cell:
            # Reached the target cell, reset step counter
            self.current_cell_steps = 0
            
        else:
            # Still in the same cell or not reached target
            self.current_cell_steps += 1
            self.update_visited(next_state)  # Update visited grid
            # If exceeded threshold, mark as wall
            if self.current_cell_steps >= threshold_steps:
                self._update_memory_grid(intermediate_goal) # Mark as wall
                
                self.planned_path = None  # Invalidate current path
                self.current_cell_steps = 0  # Reset step counter after marking

 




