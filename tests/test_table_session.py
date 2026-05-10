import unittest
from types import SimpleNamespace
from unittest.mock import patch

from Entitys.Action import Action
from Entitys.Phase import Phase
from TableSession import TableSession


class TableSessionTests(unittest.TestCase):
    def test_start_round_withdraws_balance(self):
        session = TableSession([1], initial_balance=1000)
        session.start_round({1: 100})
        self.assertEqual(session.get_balance(1), 900)

    def test_start_round_missing_bet_raises(self):
        session = TableSession([1], initial_balance=1000)
        with self.assertRaises(RuntimeError):
            session.start_round({})

    def test_step_before_round_active_raises(self):
        session = TableSession([1], initial_balance=1000)
        with self.assertRaises(RuntimeError):
            session.step(None)

    def test_step_sets_round_inactive_and_deposits_payments(self):
        session = TableSession([1], initial_balance=1000)
        session.start_round({1: 100})

        session.env.step = lambda action: {
            "insurance_payouts": [{"player_id": 1, "payout": 10}],
            "payouts": [{"player_id": 1, "payout": [200]}],
        }
        session.env.is_finished = lambda: True
        session.env.game_state.current_player_id = 1

        session.step(Action.Stand)
        self.assertFalse(session.round_active)
        self.assertEqual(session.get_balance(1), 1110)
