from enum import Enum

class Phase(Enum):
    INSURANCE = 1
    PLAYER_TURNS = 2
    DEALER_TURN = 3
    FINISHED = 4