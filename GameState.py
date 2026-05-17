from Entitys.Action import Action
from Entitys.Deck import Deck
from Entitys.Hand import Hand
from Entitys.Payout import Payout
from Entitys.Phase import Phase

#main class that handles game logic and keeps track of current state

class GameState:
    def __init__(self):
        self.player_hands: list[Hand] = [Hand()]
        self.dealer_hand: Hand  = Hand()
        self.deck = Deck()
        self.current_hand_idx = 0
        self.current_player_id: int | None = None
        self.round_finished = False
        self.phase: Phase = Phase.PLAYER_TURNS
        self.insurance_hand_idx = 0

    def start(self, playerIds : list[int]):
        #self.deck.shuffle()
        self.deck = Deck() #currently every round has a new deck if the deck should be limited in size logic needs to be implemented to handle the end of a deck 
        self.player_hands = [Hand(player_id) for player_id in playerIds]
        self.dealer_hand = Hand()
        self.current_hand_idx = 0
        self.insurance_hand_idx: int = 0
        self.current_player_id: int | None = self.player_hands[0].player_id if self.player_hands else None
        self.round_finished = False

        #dealing the first 2 cards
        for _ in range(2):
            for i in range(len(playerIds)):
                self.player_hands[i].add_card(self.deck.draw())
            self.dealer_hand.add_card(self.deck.draw())

        if self.dealer_hand.is_first_Card_ace():
            self.phase = Phase.INSURANCE
        else:
            self.phase = Phase.PLAYER_TURNS
            self._skip_finished_hands()

    def current_hand(self) -> Hand | None:
        return None if self.round_finished else self.player_hands[self.current_hand_idx]
    
    def is_current_hand_finished(self) -> bool:
        hand = self.current_hand()
        return hand is None or hand.is_blackjack() or hand.is_busted() or hand.is_done()

    #special insurance logic
    def _do_insurance_action(self, action: Action):
        if self.round_finished:
            return

        hand = self.player_hands[self.insurance_hand_idx]

        if action == Action.Insurance:
            hand.insurance = True
        elif action is not Action.Skip:
            raise ValueError("Only Insurance or Skip allowed in INSURANCE phase.")

        self.insurance_hand_idx += 1

        while self.insurance_hand_idx < len(self.player_hands):
            next_hand = self.player_hands[self.insurance_hand_idx]

            if next_hand.bet <= 0 or next_hand.insurance:
                self.insurance_hand_idx += 1
            else:
                break

        if self.insurance_hand_idx >= len(self.player_hands):
            if self.dealer_hand.is_blackjack():
                self.phase = Phase.FINISHED
                self.round_finished = True
                self.current_player_id = None
            else:
                self.phase = Phase.PLAYER_TURNS
                self.current_hand_idx = 0
                self.current_player_id = self.player_hands[0].player_id if self.player_hands else None
                self._skip_finished_hands()
        else:
            self.current_player_id = self.player_hands[self.insurance_hand_idx].player_id

    #most action logic should be implemented here
    def doAction(self, action: Action):
        if self.phase == Phase.INSURANCE:
            self._do_insurance_action(action)
            return
        if self.phase == Phase.PLAYER_TURNS:

            if action is Action.Skip:
                self._advance_to_next_hand()
                self._skip_finished_hands()
                self._check_player_phase_end()
                return

            hand: Hand | None  = self.current_hand()
            if hand is None:
                self._advance_to_next_hand()
                self._check_player_phase_end()
                return

            match action:
                case Action.Hit:
                    hand.add_card(self.deck.draw())
                case Action.Stand:
                    self._advance_to_next_hand()

                case Action.Double:
                    hand.bet *= 2
                    hand.add_card(self.deck.draw())
                    self._advance_to_next_hand()

                case Action.Split:
                    split_card = hand.cards.pop()
                    hand.add_card(self.deck.draw())
                    new_hand = Hand(player_id=hand.player_id,bet=hand.bet, cards=[split_card,self.deck.draw()])
                    self.player_hands.insert(self.current_hand_idx + 1,new_hand)
            self._skip_finished_hands()
            self._check_player_phase_end()
            return

        raise RuntimeError(f"No action allowed in phase {self.phase}")

    def _check_player_phase_end(self):
        if self.round_finished:
            if all(hand.is_blackjack() for hand in self.player_hands):
                self.phase = Phase.FINISHED
            else:
                self.phase = Phase.DEALER_TURN

    def _advance_to_next_hand(self):
        self.current_hand_idx += 1
        if self.current_hand_idx < len(self.player_hands):
            self.current_player_id = self.current_hand().player_id
        else:
            self.current_player_id = None
            self.round_finished = True

    def _skip_finished_hands(self):
        while not self.round_finished:
            if self.is_current_hand_finished():
                self._advance_to_next_hand()
            else:
                break
        self._check_player_phase_end()

    #returns all possible actions according to game rules, additional checks e.g. if enough balance is available is handled later    
    def possibleActions(self):
        hand = self.current_hand()
        if hand is None or self.phase in (Phase.FINISHED, Phase.DEALER_TURN):
            return [Action.Skip]
        if self.is_current_hand_finished():
            self._advance_to_next_hand()
            return [Action.Skip]
        if self.phase == Phase.INSURANCE:
            return [Action.Skip, Action.Insurance]

        actions = [Action.Skip, Action.Hit, Action.Stand]
        if len(hand.cards) == 2:
            actions.insert(1, Action.Double)
            if hand.has_pair():
                actions.append(Action.Split)
        return actions

    def payoutInsurance(self) -> list[Payout]:
        if not self.dealer_hand.is_blackjack():
            return []
        return [Payout(player_id=hand.player_id, payout=hand.bet*1.5)
                for hand in self.player_hands if hand.insurance]

    #checks for winning or loosing hand and handles win amount
    def evaluateHands(self) -> list[Payout]:
        if self.phase == Phase.FINISHED:
            dealer_value = self.dealer_hand.get_value()
            dealer_blackjack = self.dealer_hand.is_blackjack()
            dealer_busted = self.dealer_hand.is_busted()
            payout_map: dict[int, list[float]] = {}

            for hand in self.player_hands:
                if hand.is_blackjack():
                    amount = hand.bet if dealer_blackjack else 2.5 * hand.bet
                elif hand.is_busted():
                    amount = -hand.bet
                elif dealer_busted or hand.get_value() > dealer_value:
                    amount = 2 * hand.bet
                elif hand.get_value() == dealer_value:
                    amount = hand.bet
                else:
                    amount = -hand.bet
                payout_map.setdefault(hand.player_id, []).append(amount)

            return [Payout(player_id=pid, payout=payout)
                    for pid, payout in payout_map.items()]
        return None
    
    #the dealer phase which can be modified depending on house rules
    def executeDealer(self):
        if self.phase != Phase.DEALER_TURN:
            raise RuntimeError("Dealer can only play in DEALER_TURN phase.")

        while self.dealer_hand.get_value() < 17:
            self.dealer_hand.add_card(self.deck.draw())

        self.phase = Phase.FINISHED
        self.round_finished = True
        self.current_player_id = None

    #returns a string of the current state
    def get_state_string(self) -> str:
        state = f"Current Player: {self.current_player_id}\n"
        state += "Round Finished: " + ("Yes" if self.round_finished else "No") + "\n\n"

        state += "Player Hands:\n"
        for idx, hand in enumerate(self.player_hands):
            cards_str = ", ".join(str(card) for card in hand.cards)
            value = hand.get_value()
            status = []

            if hand.is_blackjack():
                status.append("Blackjack")
            if hand.is_busted():
                status.append("Busted")
            if hand.is_done():
                status.append("Done")
            if self.phase == Phase.INSURANCE:
                if idx == self.insurance_hand_idx and not self.round_finished:
                    status.append("ACTIVE")
            else:
                if idx == self.current_hand_idx and not self.round_finished:
                    status.append("ACTIVE")

            status_str = f" ({', '.join(status)})" if status else ""

            soft_str = "Soft" if hand.is_soft() else "Hard"
            state += (
                f"Hand #{idx} | Player {hand.player_id}: "
                f"[{cards_str}] ({soft_str} {value}, Bet: {hand.bet}){status_str}\n"
            )

        state += "\nDealer Hand:\n"
        if self.dealer_hand.cards:
            dealer_cards = [str(self.dealer_hand.cards[0]), "?"] \
                if len(self.dealer_hand.cards) > 1 and not self.round_finished \
                else [str(card) for card in self.dealer_hand.cards]
            dealer_str = ", ".join(dealer_cards)
            if self.round_finished:
                d_soft_str = "Soft " if self.dealer_hand.is_soft() else "Hard "
                dealer_value = f"{d_soft_str}{self.dealer_hand.get_value()}"
            else:
                dealer_value = "?"
                
            state += f"Dealer: [{dealer_str}] (Value: {dealer_value})"
        else:
            state += "Dealer: No cards"

        return state

