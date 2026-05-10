import unittest

from Entitys.Action import Action
from Entitys.Card import Card, Suit, Value
from Entitys.Hand import Hand
from Entitys.Phase import Phase
from GameState import GameState


def make_hand(player_id, cards, bet=0):
    hand = Hand(player_id, bet)
    hand.cards = cards
    return hand


class GameStateTests(unittest.TestCase):
    def test_current_hand_returns_none_after_round_finished(self):
        state = GameState()
        state.round_finished = True
        self.assertIsNone(state.current_hand())

    def test_is_current_hand_finished_detects_done(self):
        state = GameState()
        state.player_hands = [make_hand(1, [Card(Value.K, Suit.SPADE), Card(Value.A, Suit.HEART)])]
        self.assertTrue(state.is_current_hand_finished())

    def test_possible_actions_returns_insurance_in_insurance_phase(self):
        state = GameState()
        state.player_hands = [make_hand(1, [Card(Value.TEN, Suit.HEART), Card(Value.TWO, Suit.CLUB)])]
        state.dealer_hand.cards = [Card(Value.A, Suit.SPADE), Card(Value.TWO, Suit.DIAMOND)]
        state.phase = Phase.INSURANCE
        state.current_player_id = 1
        state.insurance_hand_idx = 0

        self.assertEqual(state.possibleActions(), [Action.Insurance])

    def test_do_action_collects_insurance_then_player_turns(self):
        state = GameState()
        player_hand = make_hand(1, [Card(Value.TEN, Suit.HEART), Card(Value.TWO, Suit.CLUB)], bet=10)
        state.player_hands = [player_hand]
        state.dealer_hand.cards = [Card(Value.A, Suit.SPADE), Card(Value.NINE, Suit.CLUB)]
        state.phase = Phase.INSURANCE
        state.insurance_hand_idx = 0
        state.current_player_id = 1

        state.doAction(Action.Insurance)
        self.assertEqual(state.phase, Phase.PLAYER_TURNS)
        self.assertEqual(state.current_player_id, 1)

    def test_check_player_phase_end_finishes_on_all_blackjacks(self):
        state = GameState()
        state.player_hands = [make_hand(1, [Card(Value.A, Suit.SPADE), Card(Value.K, Suit.HEART)], bet=10)]
        state.round_finished = True
        state._check_player_phase_end()
        self.assertEqual(state.phase, Phase.FINISHED)

    def test_check_player_phase_end_moves_to_dealer(self):
        state = GameState()
        state.player_hands = [make_hand(1, [Card(Value.TEN, Suit.HEART), Card(Value.TWO, Suit.CLUB)], bet=10)]
        state.round_finished = True
        state._check_player_phase_end()
        self.assertEqual(state.phase, Phase.DEALER_TURN)

    def test_execute_dealer_finishes_round(self):
        state = GameState()
        state.phase = Phase.DEALER_TURN
        state.dealer_hand.cards = [Card(Value.SIX, Suit.HEART), Card(Value.NINE, Suit.CLUB)]
        state.deck = state.deck

        state.executeDealer()
        self.assertEqual(state.phase, Phase.FINISHED)
        self.assertTrue(state.round_finished)
        self.assertIsNone(state.current_player_id)

    def test_evaluate_hands_returns_expected_payouts(self):
        state = GameState()
        state.dealer_hand.cards = [Card(Value.TEN, Suit.HEART), Card(Value.NINE, Suit.CLUB)]
        state.player_hands = [
            make_hand(1, [Card(Value.A, Suit.SPADE), Card(Value.K, Suit.DIAMOND)], bet=100),
            make_hand(2, [Card(Value.TEN, Suit.SPADE), Card(Value.NINE, Suit.HEART)], bet=50),
            make_hand(3, [Card(Value.TEN, Suit.SPADE), Card(Value.K, Suit.HEART), Card(Value.TWO, Suit.DIAMOND)], bet=25),
        ]

        payouts = state.evaluateHands()
        payout_values = {p.player_id: p.payout for p in payouts}
        self.assertEqual(payout_values[1], [250.0])
        self.assertEqual(payout_values[2], [50])
        self.assertEqual(payout_values[3], [-25])
