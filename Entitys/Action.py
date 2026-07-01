from enum import Enum

#define actions here and implement logic in gamestate
class Action(Enum):
    Hit = 1
    Stand = 2
    Double = 3
    Split = 4
    Insurance = 5
    Skip = 6
    
    # New betting actions
    Bet1 = 7
    Bet2 = 8
    Bet3 = 9
    Bet4 = 10
    Bet5 = 11