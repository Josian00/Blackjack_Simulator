from enum import Enum

#define actions here and implement logic in gamestate
class Action(Enum):
    Skip = 0
    Stand = 1,
    Hit = 2,
    Split = 3,
    Insurance = 4,
    Double = 5
    