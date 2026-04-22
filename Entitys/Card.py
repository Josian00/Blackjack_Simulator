from enum import Enum

class Value(Enum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    J = 11
    Q = 12
    K = 13
    A = 14
class Suit(Enum):
    HEART = 0
    DIAMOND = 1
    CLUB = 2
    SPADE = 3

class Card():

    def __init__(self, value: Value, suit: Suit):
        self.value = value
        self.suit = suit

    @property
    def number_value(self):
        if self.value in (Value.J, Value.Q, Value.K):
            return 10
        elif self.value == Value.A:
            return 11
        else:
            return self.value.value

    def __str__(self):
        return f"{self.value.name} of {self.suit.name}"