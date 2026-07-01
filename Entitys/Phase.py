from enum import Enum

#can be extended with e.g. burn phase or cut phase
class Phase(Enum):
    BETTING = 1
    INSURANCE = 2
    PLAYER_TURNS = 3
    DEALER_TURN = 4
    FINISHED = 5