import heapq
from collections import deque, defaultdict
import copy
import math
from platform import node
import random
import networkx as nx

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
from typing import Tuple, Optional, List, Set

from phrl.generator.ugrid_gen import normalize_probs_grids

from phrl.planner.dstar import DStarPlanner, action_priority
planner = DStarPlanner()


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


# def manhattan_distance(pos, goal):
#     """Admissible on 4-connected grids."""
#     return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])


####! Note:--------------Probability to Env Hypothesis----------------
# 1. backprop: prob based on child prob (computed based on environment hypothesis p)
# 2. tree policy: prob based on number of environments in child node
# 3. rollout: prob based on environment hypothesis p
# 4. cost evaluation: cost based on environment hypothesis p
# -------------------------------------------------------------

def octile_distance(pos, goal):
    """Admissible/consistent on 8-connected grids with cost 1 (straight) and sqrt(2) (diagonal)."""
    dx = abs(pos[0] - goal[0])
    dy = abs(pos[1] - goal[1])
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)


class Node:
    id_counter = 0

    def __init__(
        self,
        node_type,
        depth,
        pos,
        belief_world,
        belief_hypo,
        cost,
        prob,
        MAX_COST,
        goal,
        learning_rate,
        *,
        heuristic_fn=octile_distance,
    ):
        """
        goal: tuple[int, int] or None. If provided, initializes value with heuristic(pos, goal).
        heuristic_fn: callable(pos, goal) -> float. Defaults to Manhattan distance.
        learning_rate: in (0, 1]. Controls softness of the Bellman-style backup.
        """
        self.node_type = node_type  # 'OR', 'AND', or None (Leaf)
        self.pos = pos
        self.belief_world = belief_world if belief_world is not None else []
        self.belief_hypo = belief_hypo if belief_hypo is not None else []
        self.cost = float(cost)
        self.prob = prob
        self.depth = depth

        self.id = Node.id_counter
        Node.id_counter += 1

        self.children = []
        self.incoming_action = None
        self.parent = None

        self.visit_count = 0
        self.infeasible_node = False

        # Config
        self.goal = goal
        self.heuristic_fn = heuristic_fn
        self.learning_rate = float(learning_rate)
        self.MAX_COST = MAX_COST

        # rerun mcts
        self.rerun_node_cost = None
        

        # Initialize value:
        #   If goal is provided, use heuristic-to-goal as an initial optimistic estimate.
        #   Otherwise fall back to +inf (will be set on first backup).
        if self.goal is None:
            raise ValueError("Goal must be provided for Node initialization.")
        
        # Initialization of Value: never used if learning rate is 1
        # maybe for future use
        self.value = min(self.cost + float(self.heuristic_fn(self.pos, self.goal)), self.MAX_COST) # min(heuristic, MAX_COST)
        
        

    def _soft_update(self, target):
        """
        Soft backup: V <- V + alpha * (target - V).
        Handles the corner case where V == +inf by directly assigning the target.
        """
        if np.isinf(self.value):
            raise ValueError("Cannot soft-update a node with value +inf.")
            
        else:
            self.value = self.value + self.learning_rate * (target - self.value)

    def backprop(self):
        """
        For OR nodes: min over feasible children values.
        For AND nodes: expected value over feasible children values using child.prob.
        Applies a learning-rate update rather than a hard assignment.
        """

        if self.infeasible_node:
            raise ValueError("Cannot backpropagate through an infeasible node.")

        feasible_children = [c for c in self.children if not c.infeasible_node]

        if len(feasible_children) == 0:
            assert self.node_type == 'OR', "Only OR nodes can have no feasible children"
            # when some children are infeasible (others not discovered yet)
            # then do nothing. Penalty is handled by tree policy when all childrens are infeasible
            return
        
        if self.node_type == 'OR':
            target = min(child.value for child in self.children) # and node value could be np.inf
        elif self.node_type == 'AND':
            # prob based on nodes: based on hypothesis prop defined at begining
            probs = [child.prob for child in self.children] 
            target = sum(prob*child.value for child, prob in zip(self.children, probs))
        else:
            raise ValueError(f"Unknown node type: {self.node_type}")
        
        self._soft_update(target)
        


class MCTSPlanner:
    """Monte Carlo Tree Search (MCTS) Planner for grid-based pathfinding with belief worlds.

    Attributes:
        root (Node): The root node of the MCTS tree.
        max_depth (int): Maximum depth for the MCTS search.
        max_cost (int): Maximum cost for the search.
        MOVE_MAP (dict): Mapping of actions to grid movements.
        ACT (list): List of possible actions.

    Methods:
        get_possible_actions: Get valid actions (actions in grid boundary) for a given position and node.
        get_unexpanded_children_actions: Get unexpanded child actions for a given node (based on get_possible_actions).
        all_children_expanded: True/False if all valid actions are explored or not
    """
    def __init__(self, belief_world, belief_hypo, reduced_belief_world, reduced_belief_hypo, obstacle_g, MAX_DEPTH, MAX_COST, MOVE_MAP, ACT,
                 start, goal, ITER, cost=0, c_puct=1.4, epsilon=0.1, learning_rate=0.1, wall_detector=False, verbose=False):

        # create root node
        # self.root = Node('OR', depth=0, pos=start, belief_world=belief_world, cost=cost)
        Node.id_counter = 0  # Reset node ID counter for each new planner instance
        self.root = Node('OR', depth=0, pos=start, belief_world=reduced_belief_world, belief_hypo=reduced_belief_hypo, cost=cost, prob=1.0, MAX_COST=MAX_COST, goal=goal, learning_rate=learning_rate)
        self.belief_world = belief_world # full belief world
        self.belief_hypo = belief_hypo # full belief hypo

        self.MAX_DEPTH = MAX_DEPTH
        self.MAX_COST = MAX_COST
        self.MOVE_MAP = MOVE_MAP
        self.ACT = ACT
        self.START = start
        self.GOAL = goal
        self.ITER = ITER
        self.c_puct = c_puct # for uct (used)
        self.epsilon = epsilon # for greedy (not used)
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.node_config_set = set() # hashes all nodes in the tree, for global loop control
        self.obstacle_g = obstacle_g
        
        self.loop_penalty = 1 # penalty for visiting a loopy state where taking all actions leads to loop (undesirable state)


        self.diagonal_cost = math.sqrt(2)
        self.straight_cost = 1

        self.root_children_history = [] 
        self.wall_detector = wall_detector  # whether to use wall axis detector in expansion

       
    def _snapshot_root_children(self):
        """Capture current values (and visits) of root’s children as dicts keyed by action."""
        snap_vals = {}
        for c in self.root.children:
            action = getattr(c, "incoming_action", None)
            snap_vals[action] = float(c.value)  
        return snap_vals
    
    def run(self):
        self.root_children_history.clear()
        for t in range(self.ITER):
            if self.verbose:
                print(f"=====> Iteration {t + 1}<===== ")
            # if t%100000==0 and t>0:
            #     print(f"   -{t//100000}00K iterations: Root Value: {self.root.value:.2f}")
            # print(f"\r=====> Iteration {t + 1}<===== ", end="", flush=True)
            self.mcts(self.root)
            if t>10:
                # record values of root children after 10 iterations (to see evolution of it)
                self.root_children_history.append(self._snapshot_root_children())

    

    def mcts(self, node):
        """Perform MCTS on the given node.
        MCTS recure on the OR node and AND nodes are handled inside the recursion instance of OR node.
        
        1. node_type is None: Leaf node, return cost
        2. node_type is 'OR' (AND is always fully expanded): Select child using recursively UCB
        3. node_type is 'AND': Expand node, perform rollouts for children, backpropagate values
            3.1. AND is infeasible (loop node): do nothing, also no updates in backprop
            3.2. AND has only one Goal node (return cost)
            3.3. AND has one OR node (rollout for OR node)
            3.4. AND has one OR (rollout) and one Goal node (return cost)
            3.5. AND has two OR nodes (both rollout)
        4. backprop: for each new node (except loopy or infeasible AND node). If tree policy ends up in loopy node, then penalty for that node
        5. expansion: always OR node,  extends to AND node--> OR|Leaf nodes
        6. Rollout: use strategy before wall 5 strategy, new wall 2 stragegy
        
        """

        node.visit_count += 1 # increment visit count for all nodes (OR and AND)

        if node.node_type == None:  # Leaf node
            if self.verbose:
                print(f"Reached leaf node with cost: {node.cost}")
            return

        
        if self.all_children_expanded(node):  # when all actions are expanded
            if self.verbose:
                print('---Tree Policy---')

            next_node = MCTSPlanner.tree_policy(node, c_puct=self.c_puct)  # Use UCB to select child

            if next_node is None: # tree policy reached a node where there is no feasible nodes: LOOP nodes are like this
                assert node.node_type == 'OR', "Only OR nodes can have no feasible children"
                node.value = min(node.value + self.loop_penalty, self.MAX_COST)
                # this OR node leads to all action with loops so increase its value each time when encountered (penalty)
                if self.verbose:
                    print('TPR: No feasible children (loop node), skipping expansion')
                return # no backprop at this node: no children to backprop from
            else:
                if self.verbose:
                    if next_node.node_type == 'AND':
                        print('AND selected action:', next_node.incoming_action, 'pos:', next_node.pos)
                    elif next_node.node_type == 'OR':
                        print('OR pos:', next_node.pos)
                    else:  # leaf
                        print('Leaf node pos:', next_node.pos, 'cost:', next_node.cost)
                self.mcts(next_node)
                  
        # expand OR node with one action
        else: 
            if self.verbose:
                print('---Expansion Policy---')
            assert node.node_type == 'OR'

            #* action is selected based on obstacle_grid feasibility
            unexpanded = self.get_unexpanded_children_actions(node)
            
            action = random.choice(unexpanded) 
            and_node = self.expand(node, action) # OR node needs expansion, AND nodes are always expanded inside OR
            and_node.visit_count += 1

            # if and_node is infeasible (value = inf) then no backprop for AND node, OR node will be not affected since it uses min
            if and_node.infeasible_node:
                if self.verbose:
                    print('Infeasible AND node (loopy child)')
                
            else: 
                assert all(child.infeasible_node is False for child in and_node.children), "All children of AND node should be feasible"
                # AND node is either infeasible or (if feasible all childrens are feasible)
                for child in and_node.children:
                    if child.node_type is None:
                        if self.verbose:
                            print(f" Leaf Node: {child.cost}")
                        child.value = child.cost # for goal node change value
                    else:
                        if self.verbose:
                            print('---Rollout Policy---')
                        # for multiple attempts put loop here
                        ret_cost, _= self.rollout(child)
                        if self.verbose:
                            print(f' ->Rollout (End): ret_cost:', ret_cost, 'child pos:', child.pos)

                        assert ret_cost is not None, "Rollout returned None cost"
                        child.value = ret_cost # for rollout change value
                # backpropagate the value to the AND node
                # print value of child nodes
                if self.verbose:
                    for child in and_node.children:
                        print(f"Child Node Value ({child.pos}):", child.node_type, child.value)
                and_node.backprop() # note, node is still the OR node, so we need to backpropagate to AND node here
        
        if self.verbose:
            print(f"Node Type ({node.pos}):", node.node_type)
            print('Parent Node:', node.value, node.pos)
            for child in node.children:
                print(f"Child Node (Pos: {child.pos}) | Cost {child.cost} | Value :", child.node_type, child.value)
        
        node.backprop()
        # assert the node value is not inf
        # assert node.value != float('inf'), "Node value should not be inf"
        return

    #######################
    ## Simulate Action
    #######################  v2
    # Simulates whether agent moves in the given grid
    def simulate_action(self, pos, grid, action):
        ix, g, _ = grid
        dx, dy = self.MOVE_MAP[action]
        nx, ny = pos[0] + dx, pos[1] + dy

        # If out of bounds → stay put
        if not (0 <= nx < g.shape[0] and 0 <= ny < g.shape[1]):
            return pos, grid, False

        # If next cell is a wall → stay put
        if g[nx, ny] == 1:
            return pos, grid, False

        # If diagonal move, prevent corner-cutting → stay put
        if dx != 0 and dy != 0: # diagonal move
            if g[nx, pos[1]] == 1 and g[pos[0], ny] == 1: # both flank cells are walls
                return pos, grid, False

        # Otherwise, move succeeds
        return (nx, ny), grid, True



    def all_children_expanded(self, node):
        if node.node_type == 'AND':
            return True  # AND nodes are always fully expanded
        if node.node_type == 'OR':
            return len(self.get_unexpanded_children_actions(node)) == 0
        return True  # leaf or None

    def get_unexpanded_children_actions(self, node):
        if node.node_type != 'OR':
            return []
        possible = self.get_possible_actions(node.pos, node)
        expanded = {child.incoming_action for child in node.children}
        return [a for a in possible if a not in expanded]

    def get_possible_actions(self, current_pos, node):
        """Return actions feasible w.r.t. obstacle_g (1=wall), matching simulate_action rules."""
        x, y = current_pos
        rows, cols = self.obstacle_g.shape
        valid = []

        for action in self.ACT:
            dx, dy = self.MOVE_MAP[action]
            nx, ny = x + dx, y + dy

            # in-bounds
            if not (0 <= nx < rows and 0 <= ny < cols):
                continue
            # target not a wall
            if self.obstacle_g[nx, ny] == 1:
                continue
            # prevent diagonal corner-cutting
            if dx != 0 and dy != 0:
                if self.obstacle_g[nx, y] == 1 and self.obstacle_g[x, ny] == 1:
                    continue

            valid.append(action)

        return valid

    #####################################################################
    ## Perform Expansion OR (with ancestor loop control)
    #####################################################################   
    # def has_duplicate_ancestor_or(self, pos, bw, node):
    #     if not bw:
    #         return False
    #     ix_set = tuple(ix for ix, _, _ in bw)
    #     while node:
    #         if node.node_type == 'OR':
    #             ancestor_ix_set = tuple(ix for ix, _, _ in node.belief_world)
    #             if node.pos == pos and ancestor_ix_set == ix_set:
    #                 return True
    #         node = node.parent
    #     return False

    def has_duplicate_ancestor_or(self, pos, bw, node):
        if not bw:
            return False
        ix_set = frozenset(ix for ix, _, _ in bw)
        while node:
            if node.node_type == 'OR':
                ancestor_ix_set = frozenset(ix for ix, _, _ in node.belief_world)
                if node.pos == pos and ancestor_ix_set == ix_set:
                    return True
            node = node.parent
        return False

    def expand(self, node, action):
        pos, cost, depth = node.pos, node.cost, node.depth
        move_group, no_move_group = [], []
        move_group_hypo, no_move_group_hypo = [], []
        
        # assert that the node index of belief world and belief hypo are same
        # assert {ix for ix, _, _ in node.belief_hypo} == {ix for ix, _, _ in node.belief_world}, "Belief world and belief hypo indices do not match"

        if self.verbose:
            print(' Expansion at OR: current pos:', pos, 'action:', action)
        if not node.belief_world:
            print(" Warning: Belief world is empty, cannot expand. Check belief world.")
            return None  # Handle empty belief world

        move_pos = None # Initialize move position
        
        
        for grid, hypo in zip(node.belief_world, node.belief_hypo):
            new_pos, updated_grid, moved = self.simulate_action(pos, grid, action)
            if moved:
                move_pos = new_pos
                move_group.append(updated_grid)
                move_group_hypo.append(hypo)
            else:
                no_move_group.append(updated_grid)
                no_move_group_hypo.append(hypo)
        
        
        step_cost = self.step_cost_from_action(action)
        and_node = Node('AND', depth + 1, pos=pos, belief_world=node.belief_world, belief_hypo=node.belief_hypo, cost=cost + step_cost, goal=self.GOAL, MAX_COST=self.MAX_COST, prob=None, learning_rate=self.learning_rate)
        and_node.incoming_action = action
        and_node.parent = node
        node.children.append(and_node)

        # prob_move = len(move_group) / len(node.belief_world) if node.belief_world else 0
        # find prob_move from belief world
        prob_move = 0
        prob_no_move = 0
        if len(move_group) > 0:
            probs = np.array([p for _, _, p in move_group])
            prob_move = float(np.sum(probs))
        if len(no_move_group) > 0:
            probs = np.array([p for _, _, p in no_move_group])
            prob_no_move = float(np.sum(probs))

        assert math.isclose(prob_move + prob_no_move, 1.0, rel_tol=1e-9, abs_tol=1e-12), f"Probabilities do not sum to 1: got {prob_move + prob_no_move}"


        def add_or_child(group, group_hypo, move_pos, prob):
            if not group:
                return
            if move_pos == self.GOAL:
                ## adding goal node
                or_node = Node(None, depth + 2, pos=move_pos, belief_world=group, belief_hypo=group_hypo, cost=cost + step_cost, prob=prob, goal=self.GOAL, MAX_COST=self.MAX_COST, learning_rate=self.learning_rate)
                or_node.rerun_node_cost = cost + step_cost # goal node value is cost to reach goal
            elif len(group) == 1:
                ix, g, _ = group[0]
                _, path_len = planner.a_star(g, move_pos, self.GOAL, allow_corner_cut=False)
                ## adding goal node
                or_node = Node(None, depth + 2, pos=move_pos, belief_world=group, belief_hypo=group_hypo, cost=cost + step_cost + path_len, prob=prob, goal=self.GOAL, MAX_COST=self.MAX_COST, learning_rate=self.learning_rate)
                or_node.rerun_node_cost = cost + step_cost
            else:
                or_node = Node('OR', depth + 2, pos=move_pos, belief_world=group, belief_hypo=group_hypo, cost=cost + step_cost, prob=prob, goal=self.GOAL, MAX_COST=self.MAX_COST, learning_rate=self.learning_rate)
                or_node.rerun_node_cost = cost + step_cost

            or_node.parent = and_node
            if not self.has_duplicate_ancestor_or(move_pos, group, and_node):
                # no duplicate ancestor found
                or_node.infeasible_node = False
                and_node.children.append(or_node)
            else:
                or_node.infeasible_node = True
                or_node.value = np.inf  # Set value to infinity if duplicate ancestor found
                and_node.children.append(or_node)
            # -------------------------------------------
        
        if move_group:
            if self.verbose:
                print(' Expansion: OR Node (success), new position:', move_pos, 'prob:', prob_move)
            move_group = normalize_probs_grids(move_group)  #~ normalize probs
            move_group_hypo = normalize_probs_grids(move_group_hypo)  #~ normalize probs
            add_or_child(move_group, move_group_hypo, move_pos, prob_move)
        if no_move_group:
            if self.verbose:
                print(' Expansion: OR Node (failure), new position:', pos, 'prob:', prob_no_move)
            no_move_group = normalize_probs_grids(no_move_group)  #~ normalize probs
            no_move_group_hypo = normalize_probs_grids(no_move_group_hypo)  #~ normalize probs
            add_or_child(no_move_group, no_move_group_hypo, pos, prob_no_move)

        # if both the children are infeasible, mark the AND node as infeasible
        # Info: not possible to have one child infeasible and another feasible. case1: has only one child that is infeasible case2: both are feasible
        if all(child.infeasible_node for child in and_node.children):
            and_node.infeasible_node = True
            and_node.value = np.inf  # Set value to infinity if all children are infeasible
    

        return and_node


    #####################################################################
    ## Tree Policy
    #####################################################################    
    @staticmethod
    def tree_policy(node, method='ucb', **kwargs):
        """Select a child node based on the specified method and arguments."""
        if method == 'ucb':
            c_puct = kwargs.get('c_puct', 1.4)
            
            return MCTSPlanner.select_child_ucb(node, c_puct=c_puct)
        
        else:
            raise ValueError(f"Unknown selection method: {method}")

    @staticmethod
    def select_child_ucb(node, c_puct, c_cost=0.1):
        """
        c_cost controls the strength of the penalty components

        Assumptions (override as needed):
        - node.num_belief_worlds: int, the number of belief-world hypotheses (or abstract states)
        - child.action_id: hashable id of the action taken to reach 'child' from 'node'
        - node.action_visit_counts: dict mapping action_id -> int (how often that action has been selected from this node)
            If you track it on the child instead, rename to `child.action_visit_count`.
        """
        assert node.infeasible_node is False, "LCB: Infeasible node should not be selected"
        # c_cost = 0.01

        if node.node_type == 'OR':
            # Minimize Q with exploration + penalty
            best_score = float('inf')
            best_child = None

            feasible_children = [child for child in node.children if not child.infeasible_node]
            if not feasible_children:
                return None  # or keep previous behavior

            # ~ shuffle is important
            random.shuffle(feasible_children)  # shuffle to add some randomness in selection, otherwise first expanded child is always selected
            # feasible_children.sort(key=lambda c: (c.cost, action_priority.get(c.incoming_action, 100)))  # sort based on cost, so that cheaper are prioritized
            # feasible_children.sort(key=lambda c: action_priority.get(c.incoming_action, 100)) 
            # feasible_children.sort(key=lambda c: c.cost)
            # feasible_children.sort(key=lambda c: (c.value, action_priority.get(c.incoming_action, 100)))

            # feasible_children.sort(key=lambda c: c.cost)
            for child in feasible_children:
                # Prioritize unvisited children
                if child.visit_count == 0:
                    return child

                # Standard LCB-style exploration bonus
                bonus = np.sqrt(np.log(node.visit_count) / (child.visit_count))
                
                score = child.value - c_puct*bonus
                
               
                if score < best_score:
                    best_score = score
                    best_child = child

            return best_child

        elif node.node_type == 'AND':
            feasible_children = [child for child in node.children if not child.infeasible_node]
            if not feasible_children:
                return None

            if len(feasible_children) == 2:
                counts = [len(child.belief_world) for child in feasible_children]
                total = sum(counts)
                if total == 0:
                    weights = [0.5, 0.5]
                else:
                    weights = [cnt / total for cnt in counts]
            elif len(feasible_children) == 1:
                weights = [1.0]
            else:
                raise ValueError("AND node must have 1 or 2 feasible children")

            return random.choices(feasible_children, weights=weights, k=1)[0]

    def heuristic(self, pos, goal):
        """Heuristic function for the MCTS planner."""
        # Using Manhattan distance as heuristic
        # return manhattan_distance(pos, goal)
        return octile_distance(np.array(pos), np.array(goal))
    
    #####################################################################
    ## Perform Rollout ## implementation of rollout with strategy for 2 wall
    #####################################################################
    
    def step_cost_from_action(self, action):
        dx, dy = self.MOVE_MAP[action]
        return self.diagonal_cost if (dx != 0 and dy != 0) else self.straight_cost
    
    # ---------- greedy 8-connected step selection ----------
    def choose_step_toward(self, p, tgt):
        pr, pc = p; tr, tc = tgt
        dr, dc = tr - pr, tc - pc
        if dr == 0 and dc == 0:
            return None

        def sgn(x): return (x > 0) - (x < 0)
        sr, sc = sgn(dr), sgn(dc)

        if sr and sc:
            return {(-1,-1):"UL", (-1,1):"UR", (1,-1):"DL", (1,1):"DR"}[(sr, sc)]
        if sr:
            return "D" if sr == 1 else "U"
        return "R" if sc == 1 else "L"
    
    def choose_step_toward_8ngb(self, p, tgt):
        pr, pc = p
        tr, tc = tgt
        dr, dc = tr - pr, tc - pc  # relative offset

        if dr == 0 and dc == 0:
            return None  # already there

        # Only accept 8-neighborhood moves
        if abs(dr) > 1 or abs(dc) > 1:
            return None  # or: raise ValueError("tgt not in 8-neighborhood")

        dir_map = {
            (-1,  0): "U",
            ( 1,  0): "D",
            ( 0, -1): "L",
            ( 0,  1): "R",
            (-1, -1): "UL",
            (-1,  1): "UR",
            ( 1, -1): "DL",
            ( 1,  1): "DR",
        }
        return dir_map.get((dr, dc), None)


    # ---------- Take step with cost ----------
    def _step_with_cost(self, grid, pos: Tuple[int, int], action: str, acc: float):
        """Attempt `action`; charge step cost if in-bounds, even if blocked; return (pos_after_or_same, acc, moved)."""
        ix, g, _ = grid
        nxt, _, moved = self.simulate_action(pos, grid, action)
        if 0 <= nxt[0] < g.shape[0] and 0 <= nxt[1] < g.shape[1]:
            if self.obstacle_g[nxt[0], nxt[1]] == 0:
                acc += self.step_cost_from_action(action)
        return (nxt if moved else pos), acc, moved

    def _is_move_possible(self, grid, pos: Tuple[int, int], action: str) -> bool:
        """Feasibility probe (no state change, no cost)."""
        nxt, _, moved = self.simulate_action(pos, grid, action)
        return bool(moved)

    def _probe_once(self, grid, pos: Tuple[int, int], probe_action: str, acc: float, probed: Set[Tuple[int, int]]):
        """Forward probe along the blocked axis from `pos`. Charges cost; if moved → opening found."""
        if pos in probed:
            return acc, pos, False
        probed.add(pos)
        ix, g, _ = grid
        nxt, _, moved = self.simulate_action(pos, grid, probe_action)
        if 0 <= nxt[0] < g.shape[0] and 0 <= nxt[1] < g.shape[1]:
            if self.obstacle_g[nxt[0], nxt[1]] == 0:
                acc += self.step_cost_from_action(probe_action)
        if moved:
            return acc, nxt, True
        return acc, pos, False

    def _probe_direction(self, sweep_axis: str, last_act: str, p: Tuple[int, int], tgt: Tuple[int, int]) -> str:
        """
        Choose the forward probe direction along the originally blocked axis.
        - Horizontal sweep (L/R) → probe U or D.
        - Vertical   sweep (U/D) → probe L or R.
        Prefer the cardinal component present in `last_act`; otherwise use the sign of delta to `tgt`.
        """
        pr, pc = p
        tr, tc = tgt
        if sweep_axis == "horizontal":
            if "U" in last_act: return "U"
            if "D" in last_act: return "D"
            return "D" if tr - pr > 0 else "U"
        else:
            if "L" in last_act: return "L"
            if "R" in last_act: return "R"
            return "R" if tc - pc > 0 else "L"

    # ---------- priority sweeps (do exactly one priority per strategy) ----------
    def _sweep(
        self,
        grid,
        start_p: Tuple[int, int],
        acc: float,
        last_act: str,
        first: str,
        axis: str,  # "horizontal" or "vertical"
    ) -> Tuple[float, Tuple[int, int], bool]:
        """
        Priority sweep along one axis with forward probing on the blocked axis.
        - axis="horizontal": sweep L/R, probe U/D
        - axis="vertical"  : sweep U/D, probe L/R
        Returns: (acc, pos_at_opening, finished=True) on first opening; else raises _NoOpeningFound.
        """
        assert axis in ("horizontal", "vertical")

        # Validate 'first' and pick 'second'
        if axis == "horizontal":
            assert first in ("L", "R")
            second = "R" if first == "L" else "L"
            
        else:
            assert first in ("U", "D")
            second = "D" if first == "U" else "U"
            

        # Forward probe direction (along the originally blocked axis)
        probe_action = self._probe_direction(axis, last_act, start_p, self.GOAL)
        # print('probe action:', probe_action)
        
        probed: Set[Tuple[int, int]] = set()
        ix, g, _ = grid  # may be used if you switch heuristic→A*

        def sweep_line(start_pos: Tuple[int, int], sweep_dir: str, do_initial_probe: bool):
            nonlocal acc
            cur = start_pos

            # Optionally probe at the starting cell (avoid immediate duplicate if same as last_act)
            if do_initial_probe:
                acc, cur_probe, opened = self._probe_once(grid, cur, probe_action, acc, probed)
                if opened:
                    acc += self.heuristic(cur_probe, self.GOAL)  # or exact A*
                    return acc, cur_probe, True, True

            # March along the sweep direction, probing once at each new cell
            while True:
                
                # 0) Unit step is possible: now actually step and update cur/acc
                nxt, acc, moved = self._step_with_cost(grid, cur, sweep_dir, acc)
                if not moved:
                    return acc, cur, False, False  # defensive: end in this direction
                
                # 1) First, check if the next unit move along the sweep dir is possible on obstacle_grid.
                #    (Use your existing simulate_action; keep the same signature)
                _, _, o_moved = self.simulate_action(cur, (ix, self.obstacle_g, None), sweep_dir)

                if not o_moved:
                    # reduce the cost of going to next
                    acc -= 1  # reduce cost, since we didn't move in this direction yet #~(invalidate the step cost added above)
                    # 2) Can't move one step: try to "jump" to the next free cell along this sweep line using A*
                    temp_x, temp_y = cur

                    if sweep_dir in ['L', 'R']:
                        # horizontal sweep on row temp_x
                        hor_vec = self.obstacle_g[temp_x, :]
                        free_cells = np.where(hor_vec == 0)[0]
                        if sweep_dir == 'L':
                            free_cells = free_cells[free_cells < temp_y]
                            if len(free_cells) == 0:
                                return acc, cur, False, False  # nothing further this way
                            next_free_y = free_cells[-1]
                        else:
                            free_cells = free_cells[free_cells > temp_y]
                            if len(free_cells) == 0:
                                return acc, cur, False, False
                            next_free_y = free_cells[0]

                        # build the dummy blocking row (guard bounds)
                        dummy_hor_grid = np.zeros_like(self.obstacle_g)
                        if probe_action == 'U' and (temp_x - 1) >= 0:
                            dummy_hor_grid[temp_x - 1, :] = 1
                        elif probe_action == 'D' and (temp_x + 1) < self.obstacle_g.shape[0]:
                            dummy_hor_grid[temp_x + 1, :] = 1

                        pth, path_cst = planner.a_star(
                            np.maximum(self.obstacle_g, dummy_hor_grid),
                            cur, (temp_x, next_free_y),
                            allow_corner_cut=False
                        )

                    else:
                        # vertical sweep on column temp_y
                        ver_vec = self.obstacle_g[:, temp_y]
                        free_cells = np.where(ver_vec == 0)[0]
                        if sweep_dir == 'U':
                            free_cells = free_cells[free_cells < temp_x]
                            if len(free_cells) == 0:
                                return acc, cur, False, False
                            next_free_x = free_cells[-1]
                        else:  # 'D'
                            free_cells = free_cells[free_cells > temp_x]
                            if len(free_cells) == 0:
                                return acc, cur, False, False
                            next_free_x = free_cells[0]

                        # build the dummy blocking col (guard bounds)
                        dummy_ver_grid = np.zeros_like(self.obstacle_g)
                        if probe_action == 'L' and (temp_y - 1) >= 0:
                            dummy_ver_grid[:, temp_y - 1] = 1
                        elif probe_action == 'R' and (temp_y + 1) < self.obstacle_g.shape[1]:
                            dummy_ver_grid[:, temp_y + 1] = 1

                        pth, path_cst = planner.a_star(
                            np.maximum(self.obstacle_g, dummy_ver_grid),
                            cur, (next_free_x, temp_y),
                            allow_corner_cut=False
                        )

                    if pth is None:
                        return acc, cur, False, False  # cannot reach any free cell in this direction

                    acc += path_cst
                    cur = pth[-1]

                else:
                    cur = nxt
                
                # 4) Probe once at the new position
                acc, cur_probe, opened = self._probe_once(grid, cur, probe_action, acc, probed)
                if opened:
                    # Keep your behavior (heuristic or swap for exact A* if you want exact cost)
                    acc += self.heuristic(cur_probe, self.GOAL)
                    return acc, cur_probe, True, True

        # First pass: allow an initial probe unless we literally just tried that probe direction
        do_initial_probe = (last_act != probe_action)
        acc, cur, opened, finished = sweep_line(start_p, first, do_initial_probe=do_initial_probe)
        if opened:
            return acc, cur, finished

        # Reverse pass: never do an initial probe (we just probed this cell)
        acc, cur, opened, finished = sweep_line(cur, second, do_initial_probe=False)
        if opened:
            return acc, cur, finished

        # print('error', start_p, 'probe act', probe_action, 'axis', axis , 'psweep', first ,'\n' ,grid)
        return self.MAX_COST, cur, True
        raise ValueError("No opening found in sweep, handle exceptions in _sweep")


    def _is_opening(self, grid, pos: Tuple[int, int], axis: str) -> bool:
        """
        Pure check (no cost, no state change).
        Opening iff exactly one axis has any freedom (border-safe):
        - no L/R but (U or D), OR
        - no U/D but (L or R).
        """
        left_ok  = self._is_move_possible(grid, pos, "L")
        right_ok = self._is_move_possible(grid, pos, "R")
        up_ok    = self._is_move_possible(grid, pos, "U")
        down_ok  = self._is_move_possible(grid, pos, "D")

        
        if axis == "horizontal":
            return not (left_ok or right_ok)
        elif axis == "vertical":
            return not (up_ok or down_ok)
        else:
            raise ValueError(f"Unknown axis: {axis}")
    
    def _detect_wall_axis(self, grid, pos: Tuple[int, int], action: str) -> str:
        """Infer whether the blocking structure is horizontal or vertical near `pos`."""
        _, g, _ = grid
        rows, cols = g.shape
        dx, dy = self.MOVE_MAP[action]

        front_r = pos[0] + dx
        front_c = pos[1] + dy

        def is_wall(r: int, c: int) -> bool:
            if not (0 <= r < rows and 0 <= c < cols):
                return True
            return g[r, c] == 1

        # Score how "wall like" the neighborhood looks along each axis around the blocked face.
        horizontal_score = 0
        vertical_score = 0

        for offset in (-1, 0, 1):
            if is_wall(front_r, front_c + offset):
                horizontal_score += 1
            if is_wall(front_r + offset, front_c):
                vertical_score += 1

        # Corner cuts on diagonal moves are blocked by flank tiles; count them toward the corresponding axis.
        if dx != 0 and dy != 0:
            if is_wall(pos[0] + dx, pos[1]):  # blocked vertically (wall runs horizontally)
                horizontal_score += 1
            if is_wall(pos[0], pos[1] + dy):  # blocked horizontally (wall runs vertically)
                vertical_score += 1

        if horizontal_score > vertical_score:
            return "horizontal"
        if vertical_score > horizontal_score:
            return "vertical"

        # Tie-breaker: follow the dominant motion component; last resort default to horizontal.
        if abs(dx) > abs(dy):
            return "horizontal"
        if abs(dy) > abs(dx):
            return "vertical"
        return "horizontal"
    
    # ---------- march to a target with strategy-controlled sweeps ----------
    # RETURN TYPE CHANGES: now returns (acc, cur, finished)
    def go_to_target_with_sweeps(self, grid, start: Tuple[int, int], tgt: Tuple[int, int],
                             acc: float, sweep_pref: str) -> Tuple[float, Tuple[int,int], bool]:
        # this is grid hypothesis (without obstacles marked)
        ix, g, _ = grid 
        rows, cols = g.shape
        cur = start
        
        # #? find path towards the target
        path, _ = planner.a_star(self.obstacle_g, start, tgt, allow_corner_cut=False)
        if path is None:
            return self.MAX_COST, cur, True
            # raise ValueError(f"No path found to target with A* {self.obstacle_g}, start {start}, tgt {tgt}")
        
        path_ix = 0 # start from next step in path
        while cur != tgt:
 
            ## ~ used with obstacle
            if path_ix >= len(path):
                raise ValueError("Path exhausted, cannot reach target, check go_to_target_with_sweeps")
            path_ix += 1 # move to next in path
            act = self.choose_step_toward_8ngb(cur, path[path_ix])
            
            ## ~ used with no obstacle
            # act = self.choose_step_toward(cur, tgt)

            # compute step cost
            nxt, acc, moved = self._step_with_cost(grid, cur, act, acc)
           
            # wall encountered
            if not moved:
                #* determine wall axis for ix
                if self.wall_detector:
                    axis = self._detect_wall_axis(grid, cur, act)
                else:
                    axis = "horizontal" if ix < 500 else "vertical"

                if axis == 'horizontal':
                    first = "L" if sweep_pref == "L/U" else "R"
                elif axis == 'vertical':
                    first = "U" if sweep_pref == "L/U" else "D"
                else:
                    raise ValueError(f"Unexpected wall axis: {axis}")

                # 1) Already-at-opening check at current cell (your existing logic)
                if self._is_opening(grid, cur, axis):
                    acc += self.heuristic(cur, self.GOAL)  # or A*
                    return acc, cur, True
                # 2) Otherwise: near a wall but not (adjacent-to-)opening → sweep
                else:
                    return self._sweep(grid=grid, start_p=cur, acc=acc, last_act=act, first=first, axis=axis)  # (acc, pos, finished)
                
            cur = nxt
            
            if cur == self.GOAL:
                return acc, cur, True  # directly reached goal, nice!

        # reached tgt by direct marching, need to bounce to GOAL (handle outside)
        return acc, cur, False

    def midpoint(self, tag: str):
            """
            self.obstacle_grid: 2D array-like (NumPy ok)
            - 0 means FREE, 1 means WALL   (change is_free accordingly if yours is flipped)
            """
            rows, cols = self.obstacle_g.shape
            rmid, cmid = rows // 2, cols // 2

            def is_free(r, c) -> bool:
                # If your grid uses True for wall, False for free, change to: return not self.obstacle_grid[r, c]
                return self.obstacle_g[r, c] == 0

            if tag == "mid_N":
                r = 0
                if is_free(r, cmid): return (r, cmid)
                # scan left/right from center: cmid-1, cmid+1, ...
                for d in range(1, max(cmid + 1, cols - cmid)):
                    if cmid - d >= 0 and is_free(r, cmid - d): return (r, cmid - d)
                    if cmid + d <  cols and is_free(r, cmid + d): return (r, cmid + d)
                

            if tag == "mid_S":
                r = rows - 1
                if is_free(r, cmid): return (r, cmid)
                for d in range(1, max(cmid + 1, cols - cmid)):
                    if cmid - d >= 0 and is_free(r, cmid - d): return (r, cmid - d)
                    if cmid + d <  cols and is_free(r, cmid + d): return (r, cmid + d)
                

            if tag == "mid_W":
                c = 0
                if is_free(rmid, c): return (rmid, c)
                # scan up/down from center: rmid-1, rmid+1, ...
                for d in range(1, max(rmid + 1, rows - rmid)):
                    if rmid - d >= 0 and is_free(rmid - d, c): return (rmid - d, c)
                    if rmid + d <  rows and is_free(rmid + d, c): return (rmid + d, c)
                
            if tag == "mid_E":
                c = cols - 1
                if is_free(rmid, c): return (rmid, c)
                for d in range(1, max(rmid + 1, rows - rmid)):
                    if rmid - d >= 0 and is_free(rmid - d, c): return (rmid - d, c)
                    if rmid + d <  rows and is_free(rmid + d, c): return (rmid + d, c)
                

            return None


    # def midpoint(self, tag: str) -> Tuple[int, int]:
    #     rows, cols = self.obstacle_g.shape
    #     rmid, cmid = rows // 2, cols // 2
    #     if tag == "mid_N": return (0,        cmid)
    #     if tag == "mid_S": return (rows - 1, cmid)
    #     if tag == "mid_W": return (rmid,     0)
    #     if tag == "mid_E": return (rmid,     cols - 1)
    #     raise ValueError(f"Unknown midpoint: {tag}")

        
    # ---------- public: apply a (target_mode, sweep_pref) strategy ----------
    def apply_strategy(self, grid, pos: Tuple[int, int], strategy: Tuple[str, str]) -> float:
        """
        strategy = (target_mode, sweep_pref)
        target_mode ∈ {"goal", "mid_N", "mid_S", "mid_W", "mid_E"}
        sweep_pref  ∈ {"L/U", "R/D"}  (horizontal → L/R, vertical → U/D)
        Returns: accumulated step cost (no heuristic padding).
        """
        target_mode, sweep_pref = strategy
        _, g, _ = grid
        rows, cols = g.shape
        cur = pos
        total = 0.0

        

        if target_mode == "goal":
            total, cur, _finished = self.go_to_target_with_sweeps(grid, cur, self.GOAL, total, sweep_pref)
            return total

        if target_mode in {"mid_N", "mid_S", "mid_W", "mid_E"}:
            # 1) to midpoint — this may *finish* early if a sweep adds cost-to-goal
            mid = self.midpoint(target_mode)
            
            if mid is None:
                return self.MAX_COST  # no valid midpoint found, give up
            # check self.obstacle_g at mid to avoid unreachable midpoint
            if self.obstacle_g[mid[0], mid[1]] == 1:
                raise ValueError(f"Midpoint {mid} is a wall in obstacle grid, cannot use this strategy")
            total, cur, finished = self.go_to_target_with_sweeps(grid, cur, mid, total, sweep_pref)
            if finished:
                return total  # already accounted to GOAL at opening

            # 2) otherwise continue from midpoint to GOAL (sweeping if needed) (bouncing mechanism)
            total, cur, _finished = self.go_to_target_with_sweeps(grid, cur, self.GOAL, total, sweep_pref)
            return total

        raise ValueError(f"Unknown target_mode: {target_mode}")


    def rollout(self, node):
        """
        Template rollout trying your revised strategies:
        - direct-to-goal
        - via each single midpoint, then goal
        """
        assert node.node_type == 'OR'
        
        assert node.belief_world and len(node.belief_world) > 0, "Belief world should not be empty"
        if node.pos == self.GOAL:
            return node.cost, 1.0

        if len(node.belief_world) == 1:
            ix, g, _ = node.belief_world[0]
            _, path_len = planner.a_star(g, node.pos, self.GOAL, allow_corner_cut=False)
            if path_len is None or path_len < 0:
                raise ValueError("Unreachable goal in rollout")
            return node.cost + path_len, 1.0

        # 10 strategies to try
        STRATEGIES = [
        ("goal",  "L/U"), ("goal",  "R/D"),
        ("mid_N", "L/U"), ("mid_N", "R/D"),
        ("mid_S", "L/U"), ("mid_S", "R/D"),
        ("mid_W", "L/U"), ("mid_W", "R/D"),
        ("mid_E", "L/U"), ("mid_E", "R/D"),
        ]


        strategy_avg_costs = []
        for strategy in STRATEGIES:
            weighted_sum, prob_sum = 0.0, 0.0
            for (ix, g_h, prob_h) in node.belief_hypo: # take belief hypo in rollout NOT belief world
                strat_cost = self.apply_strategy((ix, g_h, prob_h), node.pos, strategy)
                weighted_sum += prob_h * strat_cost
                prob_sum += prob_h #weight for each hypothesis
                # assert prob sum is around 1
            assert np.isclose(prob_sum, 1.0, atol=1e-3), f"Prob sum should be around 1.0, got {prob_sum}"
            avg = weighted_sum / prob_sum if prob_sum > 0 else self.MAX_COST
            strategy_avg_costs.append(avg)

        best_avg = min(strategy_avg_costs)
        rollout_cost = round(min(node.cost + best_avg, self.MAX_COST), 3)

        if self.verbose:
            print('---------')
            print(f'Rollout cost: {rollout_cost} after applying strategies')

        return rollout_cost, 1.0
    
    #######################
    ## Get Optimal Strategy
    #######################
    @staticmethod  
    def mcts_get_best_action(root, current_pos, goal):
        """Return best action and AND_NODE"""
        # print(root.pos, current_pos)
        assert root is not None, "Root node must not be None"
        assert root.node_type == 'OR', "Root node must be an OR node"     
        assert root.pos == current_pos, "Root node position must match current position"

        feasible_children = [child for child in root.children if not child.infeasible_node]

        if len(feasible_children) == 0:
            # print(f" X Faulty OR Node. Need expansion. {len(root.belief_world)} belief worlds {[ix for ix, _, _ in root.belief_world]}")
            # print(f" X Value of OR Node: {root.value}, Cost: {root.cost}, Position: {root.pos}")
            # return None, None
            raise ValueError("Faulty OR Node: Need expansion.")
            
        # print('At OR Node: ', root.pos, 'Values of children:', [(child.incoming_action, np.round(child.value, 2)) for child in feasible_children])

        # best_and_child = min(
        #     feasible_children,
        #     key=lambda c: (c.value, c.cost, -c.visit_count)  # smaller value first; on ties, higher visits first
        # )

        best_and_child = min(
            feasible_children,
            key=lambda c: (c.value, c.cost, action_priority.get(c.incoming_action, 100))  # smaller value first; on ties, follow action priority
        )
        
        
        
        return best_and_child.incoming_action, best_and_child

    
    def mcts_get_or_node(self, root, next_pos):
        # check child or or node which has the current position
        if len(root.children) == 0:
            raise ValueError("Reached WRONG AND Node (Loop): in get_or_node")
            
        feasible_children = [child for child in root.children if not child.infeasible_node]

        # find child with next_pos
        for child in feasible_children:
            if child.pos == next_pos:
                if child.node_type == None: # Goal Node
                    return child, 'GOAL'
                else:
                    assert child.node_type == 'OR', "Child node must be an OR node: in get_or_node"
                    return child, 'OR'

        
        # print(f" YY get_or_node Child pos {child.pos} does not match next_pos {next_pos}")
        raise ValueError(f"Reached WRONG AND Node (pos mismatch): in get_or_node")
        


    def get_best_strategy(self, or_root, grid, current_pos, goal, MOVE_MAP, cost=0, ret_memory_grid=False):
        """Get the best strategy from the MCTS tree."""
        ix, grid_env, _ = grid
        memory_grid = np.zeros_like(grid_env) # to store wall information
        path = [current_pos]
        cost = cost
        node_type = 'OR'
        
        while node_type != 'GOAL':
            assert or_root.node_type == 'OR', "Root node must be an OR node"
            
            action, and_node = MCTSPlanner.mcts_get_best_action(or_root, current_pos, goal)
            if action is None:
                break  # no feasible action, cannot proceed further
            
            assert and_node is not None, "AND is None: Incomplete OR Node (node growth)"
            assert and_node.infeasible_node is False, "AND node is loop: Incomplete OR Node (action exploration)"
            assert and_node.node_type is not None, "AND node_type is None: Goal should be always attached to OR Node"
            
            
            current_pos, cost, moved = self._step_with_cost(grid, current_pos, action, cost)
            or_root, node_type = self.mcts_get_or_node(and_node, current_pos)
            if moved:
                path.append(current_pos)
            else:
                # mark wall in memory grid
                dx, dy = MOVE_MAP[action]
                wall_pos = (current_pos[0] + dx, current_pos[1] + dy)
                if 0 <= wall_pos[0] < memory_grid.shape[0] and 0 <= wall_pos[1] < memory_grid.shape[1]:
                    memory_grid[wall_pos[0], wall_pos[1]] = 1  # mark as wall

        # assert node_type == 'GOAL', "GOAL Node problem"
        
        if current_pos != goal: # reached single env
            # reached_ix = or_root.belief_world[0][0]
            # if reached_ix != ix:
            #     raise GridNotReachedError(ix, reached_ix, or_node=or_root)
            # # ~compute exact cost to goal
            assert len(or_root.belief_world) == 1, "At GOAL, belief world should be single env"
            as_path, astar_cost = planner.a_star(grid_env, current_pos, goal, allow_corner_cut=False)
            cost += astar_cost
            path += as_path[1:]  # append path excluding current_pos (already in path)

        if ret_memory_grid:
            return path, cost, memory_grid
        else:
            return path, cost


    def get_avg_cost(self, or_root, grids, current_pos, goal, MOVE_MAP, cost=0, verbose=False, ret_memory_grid=False):
        # avg strategy for S
        env_costs = []
        best_strategies = []
        self.mismatch_rerun = defaultdict(list)  # ix -> [reached_ix, reached_ix, ...]
        self.rerun_or_root = {}
        for grid in grids:
            ix, _, _ = grid
            try:
                if ret_memory_grid:
                    best_strategy, best_cost, memory_grid = self.get_best_strategy(or_root=or_root, grid=grid, current_pos=current_pos, goal=goal, MOVE_MAP=MOVE_MAP, cost=cost, ret_memory_grid=ret_memory_grid)
                else:
                    best_strategy, best_cost = self.get_best_strategy(or_root=or_root, grid=grid, current_pos=current_pos, goal=goal, MOVE_MAP=MOVE_MAP, cost=cost, ret_memory_grid=ret_memory_grid)
                env_costs.append((ix, best_cost))
            except GridNotReachedError as e:
                # Special handling for the "assert-like" condition
                print(f"--> Grid mismatch for ix={ix}: {e}")  # e.ix, e.reached_ix also available
                
                # ~rerun at the leaf node is not used
                self.mismatch_rerun[e.reached_ix].append(e.ix)
                self.rerun_or_root[e.reached_ix] = e.or_node
                env_costs.append((ix, None))
                continue

            except Exception as e:
                # Generic fallback
                print(f"[xxx]> Error for Grid {ix}: {e}")
                env_costs.append((ix, None))
                continue
            
            best_strategies.append(best_strategy)
            if verbose:
                print(f"Cost of Best Strategy for Grid {ix}:", best_cost)
        # print('Number of mismatched grids for rerun:', len(self.rerun_or_root))
        if ret_memory_grid:
            return env_costs if env_costs else None, best_strategies, memory_grid
        else:
            return env_costs if env_costs else None, best_strategies
    
    def remove_offset(self, org_pos, offset):
        return (org_pos[0] - offset[0], org_pos[1] - offset[1])
    
    def add_offset(self, bbox_pos, offset):
        return (bbox_pos[0] + offset[0], bbox_pos[1] + offset[1])

    def get_offset_path(self, path, offset):
        if path is None:
            return None
        return [self.add_offset(p, offset) for p in path]
        

    
    def re_run_mcts(self):
        
        print(f"Rerunning MCTS for {len(self.rerun_or_root)}")
        def _is_free(g, pos):
                x, y = pos
                # in-bounds and free at pos
                if not (0 <= x < g.shape[0] and 0 <= y < g.shape[1] and g[x, y] == 0):
                    return False
                return True
        # loop over all mismatch or nodes and rerun mcts
        total_iter = 0
        for ix, or_root in self.rerun_or_root.items():
            print('Rerunning for ix:', ix, 'node pos:', or_root.pos, 'with belief worlds:', [i for i, _, _ in or_root.belief_world], 'cost:', or_root.rerun_node_cost)
            
            #~ 1. prepare OR root
            # resest or_root stats
            or_root.cost = 0 # change the cost which was actually for single bw env to the goal
            or_root.visit_count = 0
            or_root.prob = 1
            or_root.node_type = 'OR'
            
            
            #~ 2. prepare belief worlds
            belief_ixs = self.mismatch_rerun[ix] + [ix]
            print('  Belief ixs for rerun:', belief_ixs)
            # prepare belief world and hypo
            aug_bw = [(i, g, p) for i, g, p in self.belief_world if i in belief_ixs and _is_free(g, or_root.pos)]
            aug_hypo = [(i, g, p) for i, g, p in self.belief_hypo if i in belief_ixs and _is_free(g, or_root.pos)]
            # print('  Augmented for rerun:', [i for i, _, _ in aug_bw], 'could not include:', set(belief_ixs) - set(i for i, _, _ in aug_bw))
            
            # normalize
            or_root.belief_world = normalize_probs_grids(aug_bw)
            or_root.belief_hypo = normalize_probs_grids(aug_hypo)
            

            iter = len(or_root.belief_world) * 500
            total_iter += iter
            for _ in range(iter):
                self.mcts(or_root)
            
            
            

        print(f'--Rerun complete. Total iterations: {total_iter}--')



# Define once (e.g., near your planner class)
class GridNotReachedError(RuntimeError):
    """Raised when the reached index at OR-root doesn't match the target ix."""
    def __init__(self, ix: int, reached_ix: int, or_node=None):
        super().__init__(f"Grid {ix} not reached, got {reached_ix}")
        self.ix = ix
        self.reached_ix = reached_ix
        self.or_node = or_node


###########################
## Weighted and Uniform Average
###########################

def weighted_avg(env_hypo, cost_list):
    # Convert cost list to dictionary for fast lookup
    cost_dict = dict(cost_list)

    num, denom = 0.0, 0.0
    for ix, _, p in env_hypo:
        if ix in cost_dict:  # only consider if cost exists
            c = cost_dict[ix]
            if c is None:
                continue
            num += p * c
            denom += p

    return num / denom if denom > 0 else None

def uniform_avg(env_hypo, cost_list):
    # Convert cost list to dictionary for fast lookup
    cost_dict = dict(cost_list)

    num, denom = 0.0, 0.0
    for ix, _, _ in env_hypo:
        if ix in cost_dict:  # only consider if cost exists
            c = cost_dict[ix]
            if c is None:
                continue
            num += c
            denom += 1

    return num / denom if denom > 0 else None      


##### online run on abstract grid (if abstract known grid is given for evaluation)
######
#################

from phrl.generator.fourroom_gen import get_bbox, generate_beliefs, normalize_probs_grids, original_4rooms_env_21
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


def online_bwts(true_grid, start, goal, memory_grid, d_star_planner, cput, MAX_COST, seed, iter_p_bw):
    """
    Replan on a learned memory grid; when a planned step hits a wall in true_grid,
    mark it in memory and replan. Move cost is 1 (cardinal) or sqrt(2) (diagonal).
    Final cost = traversed path cost + wall-hit penalties (1 or sqrt(2) matching the attempted move).
    """
    if seed is None:
        seed = 0
    np.random.seed(seed)
    random.seed(seed)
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
    
        obstacle_grid, offset, start_rel, goal_rel = get_bbox(memory_grid, d_star_planner, current, goal)
        
        belief_hypo, belief_world = generate_beliefs(obstacle_grid, start_rel, goal_rel, planner=d_star_planner)
        belief_world = normalize_probs_grids(belief_world)  # normalize probs after filtering
        belief_hypo = normalize_probs_grids(belief_hypo)  # normalize probs after filtering


        mcts_planner = MCTSPlanner(belief_world=belief_world, belief_hypo=belief_hypo, 
                               reduced_belief_world=belief_world,reduced_belief_hypo=belief_hypo,
                               obstacle_g=obstacle_grid, 
                               MAX_DEPTH=2*MAX_COST, MAX_COST=MAX_COST, MOVE_MAP=MOVE_MAP, ACT=ACT,
                               start=start_rel, goal=goal_rel, ITER=len(belief_world) * iter_p_bw, cost=0, c_puct=cput, learning_rate=1, verbose=False)
        mcts_planner.run()
        _, best_strategy = mcts_planner.get_avg_cost(or_root=mcts_planner.root, grids=[belief_world[0]], current_pos=start_rel, goal=goal_rel, MOVE_MAP=MOVE_MAP, cost=0, verbose=False)   
        if not best_strategy:
            print("No best strategy found, stuck?")
            return None, math.inf
        path = mcts_planner.get_offset_path(best_strategy[0], offset)
        if not path:
            return None, math.inf
        
        for step in path[1:]:
            traversed_cost += step_cost(current, step)
            if not is_moved(current, true_grid, step):
                # discovered wall; update memory and replan
                memory_grid[step] = 1
                wall_hits += 1
                wall_hit_cost += step_cost(current, step)  # <-- charge attempted move's cost
                break
            current = step
            full_path.append(current)
            if current == goal:
                break
        

    total_cost = traversed_cost 
    return full_path, total_cost, memory_grid


## bwts_planner
# use bw and hypo for planning


def bwts_planner(memory_grid, start, goal, cput, init_cost, max_cost, seed, iter_p_bw):
    """
    Replan on a learned memory grid; when a planned step hits a wall in true_grid,
    mark it in memory and replan. Move cost is 1 (cardinal) or sqrt(2) (diagonal).
    Final cost = traversed path cost + wall-hit penalties (1 or sqrt(2) matching the attempted move).
    """
    if seed is None:
        seed = 0
    np.random.seed(seed)
    random.seed(seed)
    if memory_grid is None:
        raise ValueError("Memory grid must be provided for BWTS planner")
    # print('mem grid:\n', memory_grid)
    # print('start:', start, 'goal:', goal)
    obstacle_grid, offset, start_rel, goal_rel = get_bbox(memory_grid, planner, start, goal)
    # print('obstacle', obstacle_grid)
        # get beliefs from the bounding box
        #print(' obstacle cropped:\n', obstacle_grid)
    if obstacle_grid is None: # could not find feasible bbox
        return None, math.inf # this is to handle noisy environments
    belief_hypo, belief_world = generate_beliefs(obstacle_grid, start_rel, goal_rel, planner=planner)
    
    belief_world = normalize_probs_grids(belief_world)  # normalize probs after filtering
    belief_hypo = normalize_probs_grids(belief_hypo)  # normalize probs after filtering
    
    # print('belief world')
    # print(belief_world)
    
    mcts_planner = MCTSPlanner(belief_world=belief_world, belief_hypo=belief_hypo, 
                            reduced_belief_world=belief_world,reduced_belief_hypo=belief_hypo,
                            obstacle_g=obstacle_grid, 
                            MAX_DEPTH=2*max_cost, MAX_COST=max_cost, MOVE_MAP=MOVE_MAP, ACT=ACT,
                            start=start_rel, goal=goal_rel, ITER=len(belief_world) * iter_p_bw, cost=init_cost, c_puct=cput, learning_rate=1, verbose=False)
    mcts_planner.run()
    avg_cost, best_strategy = mcts_planner.get_avg_cost(or_root=mcts_planner.root, grids=[belief_world[0]], current_pos=start_rel, goal=goal_rel, MOVE_MAP=MOVE_MAP, cost=0, verbose=False)   
    # print(best_strategy)
    path = mcts_planner.get_offset_path(best_strategy[0], offset)
    if not path:
        return None, math.inf
    
        
    return path, avg_cost

bw_fourroom = original_4rooms_env_21()
bw_med_maze = np.array([
	[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
	[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
	[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
	[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
])
bw_hard_maze = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
])

# it takes known prior instead of horizontal/vertical prior
def bwts_prior_planner(memory_grid, start, goal, cput, init_cost, max_cost, seed, iter_p_bw):
    """
    Replan on a learned memory grid; when a planned step hits a wall in true_grid,
    mark it in memory and replan. Move cost is 1 (cardinal) or sqrt(2) (diagonal).
    Final cost = traversed path cost + wall-hit penalties (1 or sqrt(2) matching the attempted move).
    """
    if seed is None:
        seed = 0
    np.random.seed(seed)
    random.seed(seed)
    if memory_grid is None:
        raise ValueError("Memory grid must be provided for BWTS planner")
    
    belief_world = [(0, memory_grid.copy(), 1/4),(1, bw_med_maze, 1/4), (2, bw_hard_maze, 1/4), (3, bw_fourroom, 1/4)]
    belief_hypo = [(0, memory_grid.copy(), 1/4),(1, bw_med_maze, 1/4), (2, bw_hard_maze, 1/4), (3, bw_fourroom, 1/4)]
    
    belief_world = normalize_probs_grids(belief_world)  # normalize probs after filtering
    belief_hypo = normalize_probs_grids(belief_hypo)  # normalize probs after filtering
    
    mcts_planner = MCTSPlanner(belief_world=belief_world, belief_hypo=belief_hypo, 
                            reduced_belief_world=belief_world,reduced_belief_hypo=belief_hypo,
                            obstacle_g=memory_grid, 
                            MAX_DEPTH=2*max_cost, MAX_COST=max_cost, MOVE_MAP=MOVE_MAP, ACT=ACT,
                            start=start, goal=goal, ITER=len(belief_world) * iter_p_bw, cost=init_cost, c_puct=cput, learning_rate=1, verbose=False)
    mcts_planner.run()
    avg_cost, best_strategy = mcts_planner.get_avg_cost(or_root=mcts_planner.root, grids=[belief_world[0]], current_pos=start, goal=goal, MOVE_MAP=MOVE_MAP, cost=0, verbose=False)   
    
    path = best_strategy[0]
    if not path:
        return None, math.inf
    
        
    return path, avg_cost



###########################
## Tree visualization
###########################
def find_node_by_id(node, target_id):
    if node.id == target_id:
        return node
    for child in node.children:
        found = find_node_by_id(child, target_id)
        if found:
            return found
    return None

def add_to_graph(G, node, parent=None, edge_label=None, max_depth=None):
    if max_depth is not None and node.depth > max_depth:
        return

    # Format belief world index list
    bw = ','.join(str(idx) for idx, _, _ in node.belief_world) if node.belief_world else "{}"
    val = f"{node.value:.2f}" if node.value is not None else "?"
    label = f"V={val}\nC={node.cost}\n({node.pos})"

    # Node styling
    if node.node_type == 'AND':
        shape = 'o'
        color = 'lightgreen'
    elif node.node_type == 'OR':
        shape = 'v'
        color = 'lightcoral'
    else:
        shape = 's'
        color = 'lightgray'

    # Store shape for matplotlib rendering
    node._draw_shape = shape

    G.add_node(node.id, label=label, shape=shape, color=color)

    # Edge from parent
    if parent is not None:
        if parent.node_type == 'AND':
            prob = node.prob if node.prob is not None else 1.0
            edge_label = f"p={prob:.2f}"
        elif parent.node_type == 'OR':
            edge_label = node.incoming_action if hasattr(node, 'incoming_action') else "?"
            if edge_label is None:
                edge_label = "Goal"
        G.add_edge(parent.id, node.id, label=edge_label)

    # Recurse on children
    for idx, child in enumerate(node.children):
        add_to_graph(G, child, node, edge_label="?", max_depth=max_depth)


def visualize_tree(root, max_depth=None, filename=None):
    G = nx.DiGraph()
    add_to_graph(G, root, max_depth=max_depth)

    pos = nx.nx_agraph.graphviz_layout(G, prog='dot')

    # Optional: shift leaf nodes for spacing
    shapes = nx.get_node_attributes(G, 'shape')
    leaf_nodes = [n for n, shp in shapes.items() if shp == 's']
    shift_amt = 0.5
    for idx, leaf in enumerate(leaf_nodes):
        x, y = pos[leaf]
        pos[leaf] = (x + idx * shift_amt, y)

    colors = nx.get_node_attributes(G, 'color')
    edge_labels = nx.get_edge_attributes(G, 'label')

    # Prepare node labels
    labels = {}
    for node_id in G.nodes:
        node_obj = find_node_by_id(root, node_id)
        if node_obj is None:
            continue
        pos_text = f"{getattr(node_obj, 'pos', '?')}" if node_obj.node_type != 'AND' else "-"
        cost_text = f"C={getattr(node_obj, 'cost', '?'):.2f}"
        val_text = f"V={getattr(node_obj, 'value', '?'):.2f}" if node_obj.value is not None else "V=?"
        labels[node_id] = f"{pos_text}\n{cost_text}\n{val_text}"

    plt.figure(figsize=(80, 60))

    for shape_type in set(shapes.values()):
        nodelist = [n for n in G.nodes if shapes[n] == shape_type]
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodelist,
            node_shape=shape_type,
            node_color=[colors[n] for n in nodelist],
            node_size=4000,
            linewidths=1.5,
            edgecolors='black'
        )

    nx.draw_networkx_labels(G, pos, labels=labels, font_size=14, font_weight='bold')
    nx.draw_networkx_edges(G, pos)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=14, font_weight='bold')

    # Belief world annotations on top (not for AND nodes)
    for node in G.nodes:
        node_obj = find_node_by_id(root, node)
        if node_obj is None or node_obj.node_type == 'AND':
            continue

        x, y = pos[node]
        bw = getattr(node_obj, "belief_world", None)
        if bw:
            bw_text = "{" + ", ".join(str(ix) for ix, _ in bw) + "}"
            plt.text(x, y + 20, bw_text, fontsize=14, ha='center', va='bottom', fontweight='bold')

    plt.title("AND-OR Tree Visualization", fontsize=18, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    # Save the figure
    if filename:
        plt.savefig(filename, format='pdf', dpi=300, bbox_inches='tight')
    else:
        plt.savefig("and_or_tree.pdf", format='pdf', dpi=300, bbox_inches='tight')
    plt.show()


def visualize_tree_minimal(
    root,
    max_depth=None,
    filename="and_or_tree_minimal.pdf",
    node_size=100,
    font_size=8,
    edge_font_size=7,
    show_edge_labels=False,
    ranksep=0.25,
    nodesep=0.15,
    leaf_shift=0.25,
    dpi=300,
):
    """
    Minimal AND-OR tree visualization.

    - Nodes are small.
    - No per-node info (pos/cost/value). Only belief indices are shown,
      compactly, above each non-AND node.
    - Edge labels are hidden by default.

    Parameters
    ----------
    root : Node
        Your tree root. Assumes helpers: add_to_graph(G, root, max_depth),
        find_node_by_id(root, node_id), and that nodes have:
        - node_type in {"AND", ...}
        - belief_world optionally as iterable of (idx, p) or similar.
    max_depth : int or None
        Depth cutoff passed to add_to_graph.
    filename : str
        Output PDF path.
    node_size : int
        Matplotlib node size.
    font_size : int
        Font size for node labels (we draw none; used for safety/compat).
    edge_font_size : int
        Font size for edge labels if enabled.
    show_edge_labels : bool
        Whether to draw edge labels.
    ranksep, nodesep : float
        Graphviz spacing knobs (smaller -> denser graph).
    leaf_shift : float
        Small left-to-right stagger for leaf nodes to reduce collisions.
    dpi : int
        Output resolution.
    """
    # Build graph
    G = nx.DiGraph()
    add_to_graph(G, root, max_depth=max_depth)

    # Layout via Graphviz 'dot' with tighter spacing; fall back to spring if missing
    try:
        pos = nx.nx_agraph.graphviz_layout(
            G, prog="dot",
            args=f"-Granksep={ranksep} -Gnodesep={nodesep} -Gconcentrate=true"
        )
    except Exception:
        pos = nx.spring_layout(G, k=0.5, seed=42)

    # Optional: slightly shift leaf nodes for better separation
    shapes = nx.get_node_attributes(G, "shape")
    leaf_nodes = [n for n, shp in shapes.items() if shp == 's']  # assuming 's' marks leaves
    for i, leaf in enumerate(leaf_nodes):
        x, y = pos[leaf]
        pos[leaf] = (x + i * leaf_shift, y)

    # Visual style data
    colors = nx.get_node_attributes(G, "color")
    edge_labels = nx.get_edge_attributes(G, "label")

    # Draw
    plt.figure(figsize=(12, 9), dpi=dpi)

    # Draw nodes by shape in one pass each (prevents mixed marker warnings)
    for shape_type in sorted(set(shapes.values())):
        nodelist = [n for n in G.nodes if shapes.get(n) == shape_type]
        if not nodelist:
            continue
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodelist,
            node_shape=shape_type,
            node_color=[colors.get(n, "#cccccc") for n in nodelist],
            node_size=node_size,
            linewidths=0.8,
            edgecolors="black"
        )

    # No intrinsic node labels (we’ll add belief indices separately)
    nx.draw_networkx_edges(G, pos, arrows=False, width=0.8)

    if show_edge_labels and edge_labels:
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                     font_size=edge_font_size, font_weight="bold")

    # Belief index annotations (only indices, above each non-AND node)
    for node in G.nodes:
        node_obj = find_node_by_id(root, node)
        if node_obj is None or getattr(node_obj, "node_type", None) == "AND":
            continue

        bw = getattr(node_obj, "belief_world", None)
        if not bw:
            continue

        # Extract just indices; tolerate either (idx, p) pairs or raw indices
        indices = []
        for item in bw:
            try:
                # pair-like (idx, prob/weight/anything)
                idx = item[0]
            except Exception:
                # assume it's already an index
                idx = item
            indices.append(str(idx))

        text = "{" + ",".join(indices) + "}"
        x, y = pos[node]
        # Slight vertical offset above the node; scale with node size
        y_offset = 0.04  # in axis fraction (robust to layout scale)
        # plt.text(x, y + y_offset, text,
        #          fontsize=font_size, ha="center", va="bottom",
        #          fontweight="bold")

    plt.title("AND-OR Tree (belief indices only)", fontsize=12)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, format="pdf", dpi=dpi, bbox_inches="tight")
    plt.show()

def print_tree(node, depth=0, parent_type=None):
    indent = "  " * depth

    # Node label replacement
    if node.node_type == 'OR':
        node_label = "MIN"
    elif node.node_type == 'AND':
        node_label = "EXP"
    else:
        node_label = "G"  # Goal / Leaf

    # Format value, cost, belief world
    value = f"{node.value:.2f}" if node.value is not None else "?"
    bw = ','.join(str(ix) for ix, _, _ in node.belief_world) if node.belief_world else "{}"

    # Show incoming action at EXP node
    action_info = f" ← {node.incoming_action}" if node.node_type == 'AND' and hasattr(node, 'incoming_action') else ""
    print(f"{indent}{node_label} Node{action_info} (v={value}, c={node.cost}, B={{{bw}}})")

    for idx, child in enumerate(node.children):
        if node.node_type == 'OR':  # MIN node → EXP node
            edge_label = getattr(child, 'incoming_action', f"a{idx}")
        elif node.node_type == 'AND':  # EXP node → MIN or LEAF
            prob = len(child.belief_world) / len(node.belief_world) if node.belief_world else 0
            edge_label = f"p={prob:.2f}"
        else:
            edge_label = ""

        print(f"{indent}  └─ {edge_label} →", end=" ")
        print_tree(child, depth + 2, node.node_type)

