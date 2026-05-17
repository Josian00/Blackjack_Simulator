from Entitys.Card import Suit, Value, Card
from random import shuffle

#extend functionality of the deck as needed (shoe etc)
class Deck():
    def __init__(self):
        self.cards = [Card(value, suit) for suit in Suit for value in Value]
        self.shuffle()

    def shuffle(self):
        shuffle(self.cards)
    
    def draw(self):
        if not self.cards:
            raise IndexError("Cannot draw from empty Deck")
        
        return self.cards.pop()
    
    def burn(self):
        if not self.cards:
            raise IndexError("Cannot burn from empty Deck")
        
        self.cards.pop()
        return True