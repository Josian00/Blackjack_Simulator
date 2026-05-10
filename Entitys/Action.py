from enum import Enum


class Action(Enum):
    Skip = 0
    Stand = 1,
    Hit = 2,
    Split = 3,
    Insurance = 4,
    Double = 5
    