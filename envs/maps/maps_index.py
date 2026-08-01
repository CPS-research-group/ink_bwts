from enum import Enum


class MapsIndex(Enum):
    EMPTY_SMALL = "empty_room_small"
    FOUR_ROOMS_SMALL = "four_rooms_small"
    EMPTY = "empty_room"
    FOUR_ROOMS = "four_rooms"
    FOUR_ROOMS_PRIOR = "four_rooms_prior"
    U_ROOM = "u_room"
    HARD = "hard_maze"
    HARD_PRIOR = "hard_maze_prior"
    MEDIUM = "medium_maze"
    MEDIUM_PRIOR = "medium_maze_prior"
    EXTREME = "extreme_maze"
    IMPOSSIBLE = "impossible_maze"
    SORB_4_ROOMS = "four_rooms_sorb"
    JOIN_ROOMS = "join_rooms_medium"
    WALL_DETECT = "wall_detect"
    WALL_DETECT_EMPTY = "wall_detect_empty"
