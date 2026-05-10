import unittest

from Entitys.Action import Action
from Entitys.Phase import Phase
from Blackjack_env import Blackjack_env


class BlackjackEnvTests(unittest.TestCase):
    def test_reset_applies_bets(self):
        env = Blackjack_env([1])
        state = env.reset([1], bets={1: 100})
        self.assertEqual(state["players"][1]["hands"][0]["bet"], 100)

    def test_parse_action_returns_enum(self):
        env = Blackjack_env([1])
        self.assertEqual(env.parse_action("hit"), Action.Hit)
        self.assertIsNone(env.parse_action("invalid"))

    def test_is_finished_reflects_phase(self):
        env = Blackjack_env([1])
        env.game_state.phase = Phase.FINISHED
        self.assertTrue(env.is_finished())

    def test_step_raises_when_already_finished(self):
        env = Blackjack_env([1])
        env.game_state.phase = Phase.FINISHED
        with self.assertRaises(RuntimeError):
            env.step(None)
