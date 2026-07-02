from Entitys.Card import Card, Value

#defines hand logic extra checks for special rules could be implemented here and checked in gamestate
class Hand:
    def __init__(self,player_id = 0,bet = 0,cards=None,is_split=False):
        self.cards: list[Card] = cards if cards is not None else []
        self.bet = bet
        self.insurance = False
        self.player_id = player_id
        # True for the two hands produced by a split. A two-card 21 on such a
        # hand is an ordinary 21, not a natural blackjack.
        self.is_split = is_split

    def add_card(self, card: Card):
        self.cards.append(card)

    def get_value(self) -> int:
        total = sum(card.number_value for card in self.cards)
        aces = sum(1 for card in self.cards if card.value == Value.A)

        while total > 21 and aces > 0:
            total -= 10
            aces -= 1

        return total

    def is_blackjack(self) -> bool:
        # A natural is a two-card 21 dealt on the opening hand only; a two-card
        # 21 produced by a split (e.g. split aces + a ten) does not count.
        return len(self.cards) == 2 and self.get_value() == 21 and not self.is_split
    
    def is_done(self) -> bool:
        return self.get_value() == 21

    def is_busted(self) -> bool:
        return self.get_value() > 21
    
    def is_soft(self) -> bool:
        total = sum(card.number_value for card in self.cards)
        aces = sum(1 for card in self.cards if card.value == Value.A)

        while total > 21 and aces > 0:
            total -= 10
            aces -= 1

        return aces > 0
    
    def get_first_Card(self) -> Card:
        return self.cards[0]
    
    def is_first_Card_ace(self) -> bool:
        return self.get_first_Card().value == Value.A
    
    def has_pair(self) -> bool:
        return len(self.cards) == 2 and self.cards[0].value == self.cards[1].value

    def __str__(self):
        return ", ".join(str(card) for card in self.cards)
    