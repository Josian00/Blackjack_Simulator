from Entitys.Action import Action
from Entitys.Deck import Deck
from Entitys.Hand import Hand
from Entitys.Payout import Payout


class GameState:
    def __init__(self):
        self.player_hands: list[Hand] = [Hand()]
        self.dealer_hand: Hand  = Hand()
        self.deck = Deck()
        self.current_hand_idx = 0
        self.current_player_id = 0
        self.round_finished = False

    def start(self, playerIds : list[int]):
        self.deck.shuffle()
        self.player_hands = [Hand(player_id) for player_id in playerIds]
        self.dealer_hand = Hand()
        self.current_hand_idx = 0
        self.current_player_id = self.player_hands[0].player_id if self.player_hands else 0
        self.round_finished = False

        for _ in range(2):
            for i in range(len(playerIds)):
                self.player_hands[i].add_card(self.deck.draw())
            self.dealer_hand.add_card(self.deck.draw())

        self._skip_finished_hands()

    def current_hand(self) -> Hand | None:
        if self.round_finished:
            return None
        return self.player_hands[self.current_hand_idx]
    
    def is_current_hand_finished(self) -> bool:
        hand = self.current_hand()
        if hand is None:
            return True
        return hand.is_blackjack() or hand.is_busted() or hand.is_done()


    def doAction(self, action: Action | None):
        if action is None:
            self._advance_to_next_hand()
            return

        match action:
            case Action.Hit:
                self.player_hands[self.current_hand_idx].add_card(self.deck.draw())
            case Action.Stand:
                self._advance_to_next_hand()

            case Action.Insurance:
                self.player_hands[self.current_hand_idx].insurance = True

            case Action.Double:
                self.player_hands[self.current_hand_idx].bet *= 2
                self.player_hands[self.current_hand_idx].add_card(self.deck.draw())
                self._advance_to_next_hand()

            case Action.Split:
                split_card = self.player_hands[self.current_hand_idx].cards.pop()
                self.player_hands[self.current_hand_idx].add_card(self.deck.draw())
                new_hand = Hand(player_id=self.player_hands[self.current_hand_idx].player_id,bet=self.player_hands[self.current_hand_idx].bet, cards=[split_card,self.deck.draw()])
                self.player_hands.insert(self.current_hand_idx + 1,new_hand)
        self._skip_finished_hands()

    def _advance_to_next_hand(self):
        self.current_hand_idx += 1
        if self.current_hand_idx < len(self.player_hands):
            self.current_player_id = self.player_hands[self.current_hand_idx].player_id
        else:
            self.round_finished = True

    def _skip_finished_hands(self):
        while not self.round_finished:
            hand = self.player_hands[self.current_hand_idx]
            if hand.is_blackjack() or hand.is_busted() or hand.is_done():
                self._advance_to_next_hand()
            else:
                break
    def possibleActions(self):
        if self.round_finished:
            return []
        actions: list[Action] = []
        if self.player_hands[self.current_hand_idx].is_blackjack() or self.player_hands[self.current_hand_idx].is_busted():
            return []
        if len(self.player_hands[self.current_hand_idx].cards) == 2:
            actions.append(Action.Double)
            if self.dealer_hand.is_first_Card_ace() and not self.player_hands[self.current_hand_idx].insurance:
               actions.append(Action.Insurance)
            if self.player_hands[self.current_hand_idx].has_pair():
                actions.append(Action.Split)

        actions.append(Action.Hit)
        actions.append(Action.Stand)
        return actions

    def payoutInsurance(self) -> list[Payout]:
        payout_map: dict[int, float] = {}

        if not self.dealer_hand.is_blackjack():
            return []

        for hand in self.player_hands:
            if hand.insurance:
                payout_map.setdefault(hand.player_id, 0)
                payout_map[hand.player_id] += 0.5 * hand.bet

        return [
            Payout(player_id=player_id, payout=payout)
            for player_id, payout in payout_map.items()
        ]
    
    def evaluateHands(self) -> list[Payout]:
        payout_map: dict[int, float] = {}

        dealer_value = self.dealer_hand.get_value()
        dealer_blackjack = self.dealer_hand.is_blackjack()
        dealer_busted = self.dealer_hand.is_busted()

        for hand in self.player_hands:
            player_id = hand.player_id
            bet = hand.bet

            if hand.is_blackjack():
                if dealer_blackjack:
                    hand_payout = bet
                else:
                    hand_payout = 2.5 * bet
            elif hand.is_busted():
                hand_payout = -bet
            elif dealer_busted:
                hand_payout = 2 * bet
            elif hand.get_value() == dealer_value:
                hand_payout = bet
            elif hand.get_value() > dealer_value:
                hand_payout = 2 * bet
            else:
                hand_payout = -bet

            if player_id not in payout_map:
                payout_map[player_id] = 0

            payout_map[player_id] += hand_payout

        return [Payout(player_id=player_id, payout=payout)
                for player_id, payout in payout_map.items()]

    def executeDealer(self):
        while self.dealer_hand.get_value() < 17 :
            self.dealer_hand.add_card(self.deck.draw())

    def get_state_string(self, beautiful: bool = True) -> str:
        if beautiful:
            state = f"Current Player: {self.current_player_id}\n"
            state += "Round Finished: " + ("Yes" if self.round_finished else "No") + "\n\n"
            
            state += "Player Hands:\n"
            for hand in self.player_hands:
                cards_str = ", ".join(str(card) for card in hand.cards)
                value = hand.get_value()
                status = ""
                if hand.is_blackjack():
                    status = " (Blackjack!)"
                elif hand.is_busted():
                    status = " (Busted!)"
                state += f"Player {hand.player_id}: [{cards_str}] (Value: {value}){status}\n"
            
            state += "\nDealer Hand:\n"
            if self.dealer_hand.cards:
                dealer_cards = [str(self.dealer_hand.cards[0]), "?"] if len(self.dealer_hand.cards) > 1 and not self.round_finished else [str(card) for card in self.dealer_hand.cards]
                dealer_str = ", ".join(dealer_cards)
                dealer_value = self.dealer_hand.get_value() if self.round_finished else "?"
                state += f"Dealer: [{dealer_str}] (Value: {dealer_value})"
            else:
                state += "Dealer: No cards"
            
            return state
        else:
            import json
            player_hands = []
            for hand in self.player_hands:
                player_hands.append({
                    "player_id": hand.player_id,
                    "cards": [str(card) for card in hand.cards],
                    "value": hand.get_value(),
                    "blackjack": hand.is_blackjack(),
                    "busted": hand.is_busted(),
                    "bet": hand.bet,
                    "insurance": hand.insurance
                })
            
            dealer_cards = [str(card) for card in self.dealer_hand.cards] if self.round_finished else ([str(self.dealer_hand.cards[0])] + ["?"] * (len(self.dealer_hand.cards) - 1)) if self.dealer_hand.cards else []
            
            state_dict = {
                "current_player_id": self.current_player_id,
                "round_finished": self.round_finished,
                "player_hands": player_hands,
                "dealer_hand": {
                    "cards": dealer_cards,
                    "value": self.dealer_hand.get_value() if self.round_finished else None,
                    "blackjack": self.dealer_hand.is_blackjack() if self.round_finished else None,
                    "busted": self.dealer_hand.is_busted() if self.round_finished else None
                },
                "possible_actions": [action.name for action in self.possibleActions()]
            }
            return json.dumps(state_dict, indent=2)

