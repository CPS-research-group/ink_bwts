import heapq
import math
import numpy as np


# Add once, near the class (or inside as a class constant if you prefer).
# left is preferred over right, down over up, and DR over UL and DL over UR.
action_priority = {'R': 1, 'L': 2, 'D': 1, 'U': 2, 'DR': 1, 'UL': 2, 'DL': 1, 'UR': 2}

def _dir_code(dx, dy):
    if dx == 0 and dy == 1:   return 'R'
    if dx == 0 and dy == -1:  return 'L'
    if dx == 1 and dy == 0:   return 'D'
    if dx == -1 and dy == 0:  return 'U'
    if dx == 1 and dy == 1:   return 'DR'
    if dx == 1 and dy == -1:  return 'DL'
    if dx == -1 and dy == 1:  return 'UR'
    return None

def is_moved(pos, true_grid, next_pos):
        nx, ny = next_pos
        dx, dy = nx - pos[0], ny - pos[1]

        # If out of bounds → stay put
        if not (0 <= nx < true_grid.shape[0] and 0 <= ny < true_grid.shape[1]):
            return False

        # If next cell is a wall → stay put
        if true_grid[nx, ny] == 1:
            return  False

        # If diagonal move, prevent corner-cutting → stay put
        if dx != 0 and dy != 0: # diagonal move
            if true_grid[nx, pos[1]] == 1 and true_grid[pos[0], ny] == 1: # both flank cells are walls
                return False

        # Otherwise, move succeeds
        return True

#! old dstar code below ---------
class DStarPlanner:
    # @staticmethod
    # def _neighbors_8(grid, current, allow_corner_cut=False):
    #     """
    #     Yield (nx, ny, move_cost) for 8-connected grid.
    #     If allow_corner_cut == False, disallow diagonals that 'cut corners'.
    #     """
    #     x, y = current
    #     rows, cols = grid.shape
    #     # (dx, dy, cost)
    #     moves = [
    #         ( 1,  0, 1.0), (-1,  0, 1.0), (0,  1, 1.0), (0, -1, 1.0),  # N4
    #         ( 1,  1, math.sqrt(2.0)), ( 1, -1, math.sqrt(2.0)),
    #         (-1,  1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),      # diagonals
    #     ]
    #     for dx, dy, c in moves:
    #         nx, ny = x + dx, y + dy
    #         if not (0 <= nx < rows and 0 <= ny < cols):
    #             continue
    #         if grid[nx, ny] == 1:  # blocked
    #             continue
    #         # corner-cut prevention: if moving diagonally, require both flank cells to be free
    #         if dx != 0 and dy != 0 and not allow_corner_cut:
    #             if grid[x + dx, y] == 1 and grid[x, y + dy] == 1:
    #                 continue
    #         yield (nx, ny, c)

    @staticmethod
    def _neighbors_8(grid, current, allow_corner_cut=False):
        x, y = current
        rows, cols = grid.shape
        moves = [
            ( 1,  0, 1.0), (-1,  0, 1.0),
            (0,  1, 1.0), (0, -1, 1.0),
            ( 1,  1, math.sqrt(2.0)), ( 1, -1, math.sqrt(2.0)),
            (-1,  1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
        ]
        for dx, dy, c in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < rows and 0 <= ny < cols):
                continue
            if grid[nx, ny] == 1:
                continue
            if dx != 0 and dy != 0 and not allow_corner_cut:
                if grid[x + dx, y] == 1 and grid[x, y + dy] == 1:
                    continue
            yield (nx, ny, c, _dir_code(dx, dy))  # << add direction tag
        
    @staticmethod
    def _h_octile(a, b):
        """Octile distance heuristic for 8-connected grid with costs (1, sqrt(2))."""
        dx = abs(a[0] - b[0])
        dy = abs(a[1] - b[1])
        dmin, dmax = (dx, dy) if dx <= dy else (dy, dx)
        return dmax + (math.sqrt(2.0) - 1.0) * dmin
    
    
    # @staticmethod
    # def a_star(grid, start, goal, allow_corner_cut=False):
    #     rows, cols = grid.shape
    #     if grid[start] != 0 or grid[goal] != 0:
    #         return None, math.inf

    #     open_set = []
    #     g0 = 0.0
    #     f0 = g0 + DStarPlanner._h_octile(start, goal)
    #     heapq.heappush(open_set, (f0, g0, start, []))
    #     visited = set()

    #     while open_set:
    #         f, g, current, path = heapq.heappop(open_set)
    #         if current in visited:
    #             continue
    #         visited.add(current)

    #         path = path + [current]
    #         if current == goal:
    #             return path, g  # true path cost

    #         for nx, ny, step_cost in DStarPlanner._neighbors_8(
    #             grid, current, allow_corner_cut=allow_corner_cut
    #         ):
    #             neighbor = (nx, ny)
    #             if neighbor in visited:
    #                 continue
    #             g_new = g + step_cost
    #             f_new = g_new + DStarPlanner._h_octile(neighbor, goal)
    #             heapq.heappush(open_set, (f_new, g_new, neighbor, path))

    #     return None, math.inf  # No path found

    @staticmethod
    def a_star(grid, start, goal, allow_corner_cut=False):
        if grid[start] != 0 or grid[goal] != 0:
            return None, math.inf

        open_set = []  # heap of (f, g, pri, node, path)
        g0 = 0.0
        f0 = g0 + DStarPlanner._h_octile(start, goal)
        heapq.heappush(open_set, (f0, g0, 0, start, []))  # (f, g, pri, node, path)
        closed = set()

        while open_set:
            f, g, pri, current, path = heapq.heappop(open_set)
            if current in closed:
                continue
            closed.add(current)

            path = path + [current]
            if current == goal:
                return path, g  # correct total path cost

            for nx, ny, step_cost, dcode in DStarPlanner._neighbors_8(
                grid, current, allow_corner_cut=allow_corner_cut
            ):
                neighbor = (nx, ny)
                if neighbor in closed:
                    continue
                g_new = g + step_cost
                f_new = g_new + DStarPlanner._h_octile(neighbor, goal)
                pri_new = action_priority.get(dcode, 100)
                heapq.heappush(open_set, (f_new, g_new, pri_new, neighbor, path))

        return None, math.inf


    @staticmethod
    def online_a_star(true_grid, start, goal, memory_grid=None, allow_corner_cut=False, ret_mg=False):
        """
        Replan on a learned memory grid; when a planned step hits a wall in true_grid,
        mark it in memory and replan. Move cost is 1 (cardinal) or sqrt(2) (diagonal).
        Final cost = traversed path cost + wall-hit penalties (1 or sqrt(2) matching the attempted move).
        """
        if memory_grid is None:
            memory_grid = np.zeros_like(true_grid)
        else:
            memory_grid = memory_grid.copy()  # avoid modifying input
        current = start
        full_path = [start]
        wall_hits = 0
        wall_hit_cost = 0.0           # <-- accumulates 1 or sqrt(2) per wall hit
        traversed_cost = 0.0

        def step_cost(a, b):
            dx = abs(a[0] - b[0])
            dy = abs(a[1] - b[1])
            return math.sqrt(2.0) if (dx == 1 and dy == 1) else 1.0

        while current != goal:
            path, _ = DStarPlanner.a_star(memory_grid, current, goal, allow_corner_cut=allow_corner_cut)
            if not path:
                return None, math.inf

            # Follow planned path until we hit a real wall or reach goal
            for step in path[1:]:
                traversed_cost += step_cost(current, step)
                if not is_moved(current, true_grid, step):
                    # discovered wall; update memory and replan
                    memory_grid[step] = 1
                    wall_hits += 1
                    wall_hit_cost += step_cost(current, step)  # <-- charge attempted move's cost
                    break
                # move succeeds
                # traversed_cost += step_cost(current, step)
                current = step
                full_path.append(current)
                if current == goal:
                    break

        total_cost = traversed_cost #+ wall_hit_cost
        if ret_mg:
            return full_path, total_cost, memory_grid
        else:
            return full_path, total_cost

    @staticmethod
    def run(configs, start, goal, setting='known', init_cost=0.0, memory_grid=None, allow_corner_cut=False):
        """
        configs: iterable of (ix, grid)
        Returns:
          avg_cost, cost_list ([(ix, cost_i)]), path_list
        """
        total_cost = 0.0
        successful_runs = 0
        cost_list = []
        path_list = []

        for ix, grid in configs: 
            if setting == 'known':
                path, cost = DStarPlanner.a_star(grid, start, goal, allow_corner_cut=allow_corner_cut)
            elif setting == 'online':
                path, cost = DStarPlanner.online_a_star(grid, start, goal, memory_grid=memory_grid, allow_corner_cut=allow_corner_cut)
            else:
                raise ValueError("setting must be 'known' or 'online'")

            path_list.append(path)
            if path is not None:
                total_cost += (cost + init_cost)
                cost_list.append((ix, cost + init_cost))
                successful_runs += 1

        avg_cost = total_cost / successful_runs if successful_runs > 0 else float('inf')
        return avg_cost, cost_list, path_list





# ~v2 is not used 
# class DStarPlanner_v2:
#     @staticmethod
#     def _neighbors_8(grid, current, allow_corner_cut=False):
#         """
#         Yield (nx, ny, move_cost) for 8-connected grid.
#         If allow_corner_cut == False, disallow diagonals that 'cut corners'.
#         """
#         x, y = current
#         rows, cols = grid.shape
#         # (dx, dy, cost)
#         moves = [
#             ( 1,  0, 1.0), (-1,  0, 1.0), (0,  1, 1.0), (0, -1, 1.0),  # N4
#             ( 1,  1, math.sqrt(2.0)), ( 1, -1, math.sqrt(2.0)),
#             (-1,  1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),      # diagonals
#         ]
#         for dx, dy, c in moves:
#             nx, ny = x + dx, y + dy
#             if not (0 <= nx < rows and 0 <= ny < cols):
#                 continue
#             if grid[nx, ny] == 1:  # blocked
#                 continue
#             # corner-cut prevention: if moving diagonally, require both flank cells to be free
#             if dx != 0 and dy != 0 and not allow_corner_cut:
#                 if grid[x + dx, y] != 0 and grid[x, y + dy] != 0:
#                     continue
#             yield (nx, ny, c)

#     @staticmethod
#     def _h_octile(a, b):
#         """Octile distance heuristic for 8-connected grid with costs (1, sqrt(2))."""
#         dx = abs(a[0] - b[0])
#         dy = abs(a[1] - b[1])
#         dmin, dmax = (dx, dy) if dx <= dy else (dy, dx)
#         return dmax + (math.sqrt(2.0) - 1.0) * dmin
    
#     @staticmethod
#     def dijkstra(grid, start, goal, allow_corner_cut=False):
#         rows, cols = grid.shape
#         if grid[start] != 0 or grid[goal] != 0:
#             return None, math.inf

#         # Priority queue with (cost, node, path)
#         open_set = []
#         g0 = 0.0
#         heapq.heappush(open_set, (g0, start, []))
#         visited = set()

#         while open_set:
#             g, current, path = heapq.heappop(open_set)
#             if current in visited:
#                 continue
#             visited.add(current)

#             path = path + [current]
#             if current == goal:
#                 return path, g  # return first time we reach goal (Dijkstra guarantee)

#             for nx, ny, step_cost in DStarPlanner_v2._neighbors_8(
#                 grid, current, allow_corner_cut=allow_corner_cut
#             ):
#                 neighbor = (nx, ny)
#                 if neighbor in visited:
#                     continue
#                 g_new = g + step_cost
#                 heapq.heappush(open_set, (g_new, neighbor, path))

#         return None, math.inf  # No path found



#     @staticmethod
#     def a_star(grid, start, goal, allow_corner_cut=False):
#         rows, cols = grid.shape
#         if grid[start] != 0 or grid[goal] != 0:
#             return None, math.inf

#         open_set = []
#         g0 = 0.0
#         f0 = g0 + DStarPlanner_v2._h_octile(start, goal)
#         heapq.heappush(open_set, (f0, g0, start, []))
#         visited = set()

#         # Tiny epsilon to favor the exact greedy step (no effect on returned g)
#         EPS = 1e-9

#         def sgn(x):  # same as your helper
#             return (x > 0) - (x < 0)

#         while open_set:
#             f, g, current, path = heapq.heappop(open_set)
#             if current in visited:
#                 continue
#             visited.add(current)

#             path = path + [current]
#             if current == goal:
#                 return path, g  # true path cost

#             # Greedy “desired step” from current toward goal
#             dr = goal[0] - current[0]
#             dc = goal[1] - current[1]
#             sr, sc = sgn(dr), sgn(dc)  # desired unit step

#             for nx, ny, step_cost in DStarPlanner_v2._neighbors_8(
#                 grid, current, allow_corner_cut=allow_corner_cut
#             ):
#                 neighbor = (nx, ny)
#                 if neighbor in visited:
#                     continue

#                 # Compute the actual step we’re considering
#                 dx = nx - current[0]
#                 dy = ny - current[1]

#                 g_new = g + step_cost
#                 h_new = DStarPlanner_v2._h_octile(neighbor, goal)

#                 # Priority tie-breaker: exact greedy step gets a small advantage
#                 penalty = 0.0 if (dx, dy) == (sr, sc) else EPS

#                 # Use biased priority ONLY in the heap key (does not change true cost g_new)
#                 f_biased = g_new + h_new + penalty

#                 heapq.heappush(open_set, (f_biased, g_new, neighbor, path))

#         return None, math.inf  # No path found

#     @staticmethod
#     def online_a_star(true_grid, start, goal, memory_grid=None, allow_corner_cut=False):
#         """
#         Replan on a learned memory grid; when a planned step hits a wall in true_grid,
#         mark it in memory and replan. Move cost is 1 (cardinal) or sqrt(2) (diagonal).
#         Final cost = traversed path cost + wall-hit penalties (1 or sqrt(2) matching the attempted move).
#         """
#         if memory_grid is None:
#             memory_grid = np.zeros_like(true_grid)
#         else:
#             memory_grid = memory_grid.copy()  # avoid modifying input
#         current = start
#         full_path = [start]
#         wall_hits = 0
#         wall_hit_cost = 0.0           # <-- accumulates 1 or sqrt(2) per wall hit
#         traversed_cost = 0.0

#         def step_cost(a, b):
#             dx = abs(a[0] - b[0])
#             dy = abs(a[1] - b[1])
#             return math.sqrt(2.0) if (dx == 1 and dy == 1) else 1.0

#         while current != goal:
#             path, _ = DStarPlanner_v2.a_star(memory_grid, current, goal, allow_corner_cut=allow_corner_cut)
#             if not path:
#                 return None, math.inf

#             # Follow planned path until we hit a real wall or reach goal
#             for step in path[1:]:

#                 traversed_cost += step_cost(current, step)
#                 if not is_moved(current, true_grid, step):
#                     # discovered wall; update memory and replan
#                     memory_grid[step] = 1
#                     wall_hits += 1
#                     wall_hit_cost += step_cost(current, step)  # <-- charge attempted move's cost
#                     break
#                 # move succeeds
#                 # traversed_cost += step_cost(current, step)
#                 current = step
#                 full_path.append(current)
#                 if current == goal:
#                     break

#         total_cost = traversed_cost #+ wall_hit_cost
#         return full_path, total_cost

#     @staticmethod
#     def run(configs, start, goal, setting='known', init_cost=0.0, memory_grid=None, allow_corner_cut=False):
#         """
#         configs: iterable of (ix, grid)
#         Returns:
#           avg_cost, cost_list ([(ix, cost_i)]), path_list
#         """
#         total_cost = 0.0
#         successful_runs = 0
#         cost_list = []
#         path_list = []

#         for ix, grid in configs: 
#             if setting == 'known':
#                 path, cost = DStarPlanner_v2.a_star(grid, start, goal, allow_corner_cut=False)
#             elif setting == 'online':
#                 path, cost = DStarPlanner_v2.online_a_star(grid, start, goal, memory_grid=memory_grid, allow_corner_cut=False)
#             else:
#                 raise ValueError("setting must be 'known' or 'online'")

#             path_list.append(path)
#             if path is not None:
#                 total_cost += (cost + init_cost)
#                 cost_list.append((ix, cost + init_cost))
#                 successful_runs += 1

#         avg_cost = total_cost / successful_runs if successful_runs > 0 else float('inf')
#         return avg_cost, cost_list, path_list




    