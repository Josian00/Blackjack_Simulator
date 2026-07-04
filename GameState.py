import random
from Entitys.Action import Action
from Entitys.Deck import Deck
from Entitys.Hand import Hand
from Entitys.Payout import Payout
from Entitys.Phase import Phase
from TableRules import TableRules

# main class that handles game logic and keeps track of current state
class GameState:
    def __init__(self, rules: TableRules | None = None, use_betting=False):
        # Table rules for this session (deck count, penetration, dealer soft-17
        # behaviour, counting system). Defaults reproduce the original 6-deck,
        # S17, Hi-Lo game so existing callers (and tests) are unaffected.
        self.rules = rules if rules is not None else TableRules()

        self.player_hands: list[Hand] = [Hand()]
        self.dealer_hand: Hand  = Hand()

        self.current_hand_idx = 0
        self.current_player_id: int | None = None
        self.round_finished = False
        self.phase: Phase = Phase.PLAYER_TURNS
        self.insurance_hand_idx = 0

        # Internal variables for continuous shoe and card counting
        self.num_decks = self.rules.num_decks
        self.penetration = self.rules.penetration
        # Dealer draws on a soft 17 (H17) vs stands on all 17s (S17), and the
        # {card_value: tag} table used for the running count -- both taken from
        # the active table rules so an experiment can vary either one.
        self.dealer_hits_soft_17 = self.rules.dealer_hits_soft_17
        self.count_values = self.rules.count_values
        self.total_cards = self.num_decks * 52
        self.reshuffle_threshold = self.total_cards * (1.0 - self.penetration)
        self._shoe_cards: list = []
        self.needs_shuffle = True
        self.running_count = 0

        self.use_betting = use_betting

    # ==========================================
    # SHOE & COUNTING LOGIC
    # ==========================================
    
    def _generate_shoe(self):
        """Creates a multi-deck shoe (one fresh 52-card deck per deck)."""
        shoe = []
        for _ in range(self.num_decks):
            shoe.extend(Deck().cards)
        return shoe

    def shuffle_if_needed(self):
        if self.needs_shuffle or len(self._shoe_cards) < self.reshuffle_threshold:
            self._shoe_cards = self._generate_shoe()
            random.shuffle(self._shoe_cards)
            self.running_count = 0  
            self.needs_shuffle = False

    def _update_count(self, card):
        # Add this card's tag under the active point-count system (Hi-Lo by
        # default; e.g. Wong Halves for a richer, fractional count). Keyed by
        # the card's blackjack value (2-10, or 11 for an Ace) -- matching on
        # str(card) is unsafe because the suit names HEART/DIAMOND/SPADE contain
        # an 'A', which used to count neutral 7-9s of those suits as -1 and
        # biased every shoe negative.
        self.running_count += self.count_values.get(card.number_value, 0)

    @property
    def true_count(self) -> float:
        """
        Thorp's Complete Point-Count (High-Low Index).
        Formula: (Point Total / Total Unseen Cards) * 100

        Kept to one decimal place: both the running/unseen division and a
        fractional counting system (e.g. Wong Halves) then survive as a finer
        count instead of collapsing onto integer buckets.
        """
        # shoe stores total of unseen cards
        unseen_cards = len(self._shoe_cards)
        if unseen_cards == 0:
            return 0.0
        # calculate as stated in complete point count system
        return round((self.running_count / unseen_cards) * 100, 1)

    @property
    def cards_remaining(self) -> int:
        """Number of undealt cards left in the shoe."""
        return len(self._shoe_cards)

    def draw_card(self, hidden=False):
        if len(self._shoe_cards) == 0:
            self.needs_shuffle = True
            self.shuffle_if_needed()
        card = self._shoe_cards.pop()
        if not hidden:
            self._update_count(card)
        return card

    # ==========================================
    # CORE GAME FLOW
    # ==========================================

    def start(self, playerIds : list[int]):
        self.shuffle_if_needed()
        
        self.player_hands = [Hand(player_id) for player_id in playerIds]
        self.dealer_hand = Hand()
        self.current_hand_idx = 0
        self.insurance_hand_idx: int = 0
        self.current_player_id: int | None = self.player_hands[0].player_id if self.player_hands else None
        self.round_finished = False

        if self.use_betting:
            self.phase = Phase.BETTING
        else:
            for hand in self.player_hands:
                hand.bet = 1
            self._deal_initial_cards()

    def _deal_initial_cards(self):
        for _ in range(2):
            for i in range(len(self.player_hands)):
                self.player_hands[i].add_card(self.draw_card())
            
            # Hide the dealer's second card from the count
            is_hidden = len(self.dealer_hand.cards) == 1
            self.dealer_hand.add_card(self.draw_card(hidden=is_hidden))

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

    def doAction(self, action: Action):
        if self.phase == Phase.BETTING:
            hand = self.current_hand()
            if hand is None: return

            if action == Action.Bet1: hand.bet = 1
            elif action == Action.Bet2: hand.bet = 2
            elif action == Action.Bet3: hand.bet = 3
            elif action == Action.Bet4: hand.bet = 4
            elif action == Action.Bet5: hand.bet = 5
            else: raise ValueError("Only Bet actions allowed in BETTING phase.")

            self._advance_to_next_hand()
            
            if self.round_finished:
                self.round_finished = False
                self.current_hand_idx = 0
                self.current_player_id = self.player_hands[0].player_id if self.player_hands else None
                self._deal_initial_cards()
            return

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
                    hand.add_card(self.draw_card())
                case Action.Stand:
                    self._advance_to_next_hand()
                case Action.Double:
                    hand.bet = hand.bet*2
                    hand.add_card(self.draw_card())
                    self._advance_to_next_hand()
                case Action.Split:
                    split_card = hand.cards.pop()
                    hand.is_split = True
                    hand.add_card(self.draw_card())
                    new_hand = Hand(player_id=hand.player_id,bet=hand.bet, cards=[split_card,self.draw_card()], is_split=True)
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
  
    def possibleActions(self):
        hand = self.current_hand()
        if hand is None or self.phase in (Phase.FINISHED, Phase.DEALER_TURN):
            return [Action.Skip]
            
        if self.phase == Phase.BETTING:
            return [Action.Bet1, Action.Bet2, Action.Bet3, Action.Bet4, Action.Bet5]
            
        if self.is_current_hand_finished():
            return [Action.Skip]
        if self.phase == Phase.INSURANCE:
            return [Action.Skip, Action.Insurance]

        actions = [Action.Hit, Action.Stand]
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
    
    def _dealer_should_hit(self) -> bool:
        """Dealer always draws below 17. On a soft 17 it draws only under the
        H17 rule; otherwise it stands on all 17s (S17)."""
        value = self.dealer_hand.get_value()
        if value < 17:
            return True
        return value == 17 and self.dealer_hits_soft_17 and self.dealer_hand.is_soft()

    def executeDealer(self):
        if self.phase != Phase.DEALER_TURN:
            raise RuntimeError("Dealer can only play in DEALER_TURN phase.")

        if len(self.dealer_hand.cards) > 1:
            self._update_count(self.dealer_hand.cards[1])

        while self._dealer_should_hit():
            self.dealer_hand.add_card(self.draw_card())

        self.phase = Phase.FINISHED
        self.round_finished = True
        self.current_player_id = None

    def get_state_string(self) -> str:
        state = f"--- True Count: {self.true_count} (Cards Left: {len(self._shoe_cards)}) ---\n"
        state += f"Current Player: {self.current_player_id}\n"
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