from enum import Enum

#can be extended with e.g. burn phase or cut phase
class Phase(Enum):
    INSURANCE = 1
    PLAYER_TURNS = 2
    DEALER_TURN = 3
    FINISHED = 4