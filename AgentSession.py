"""
AgentSession.py

Thin reinforcement-learning wrapper around ``Blackjack_env``. It exposes the
usual ``reset`` / ``step`` / ``get_legal_actions`` loop the Trainer and evaluators
drive, and hands out per-hand terminal rewards suited to the TD and Monte Carlo
agents.

Unlike ``env.get_state()`` (a verbose human-readable dict), the observations here
are the compact numeric ``rl_observation`` and rewards are read straight off the
game objects. Both avoid the per-step allocation and string formatting that
otherwise dominated training time at tens of millions of episodes.
"""

from typing import Any

from Blackjack_env import Blackjack_env
from Entitys.Action import Action


class AgentSession:
    def __init__(self, player_ids: list[int], use_betting=False, rules=None):
        self.env = Blackjack_env(player_ids, use_betting=use_betting, rules=rules)
        self.base_bet = 1.0

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        bets = {pid: self.base_bet for pid in self.env.player_ids}
        self.env._reset_core(self.env.player_ids, bets)

        if self.env.phase.name == "DEALER_TURN":
            self.env.game_state.executeDealer()

        obs = self.env.rl_observation()
        info = {}
        if self.env.is_finished():
            info["agent_rewards"] = self._calculate_all_net_rewards()

        return obs, info

    def step(self, action: Action) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self.env.game_state.round_finished and self.env.phase.name not in ["FINISHED", "DEALER_TURN"]:
            self.env.game_state._check_player_phase_end()
        if self.env.phase.name == "DEALER_TURN":
            self.env.game_state.executeDealer()

        if self.env.is_finished():
            obs = self.env.rl_observation()
            info = {"agent_rewards": self._calculate_all_net_rewards()}
            return obs, 0.0, True, False, info

        current_player = self.env.current_player_id
        current_hand_idx = self.env.game_state.current_hand_idx

        if current_player is None:
            raise RuntimeError("No current player available. Is the round already finished?")

        legal_actions = self.get_legal_actions()
        if action is not Action.Skip and action not in legal_actions:
            raise ValueError(f"Illegal action {action}.")

        self.env._advance(action)
        obs = self.env.rl_observation()
        terminated = self.env.is_finished()
        reward = 0.0
        info = {}

        if terminated:
            all_rewards = self._calculate_all_net_rewards()
            player_rewards = all_rewards.get(current_player, [])
            reward = player_rewards[current_hand_idx] if current_hand_idx < len(player_rewards) else 0.0
            info["agent_rewards"] = all_rewards

        return obs, reward, terminated, False, info

    def get_legal_actions(self) -> list[Action]:
        return self.env.get_possible_actions()

    def get_legal_action_names(self) -> list[str]:
        return [a.name for a in self.get_legal_actions()]

    def _calculate_all_net_rewards(self) -> dict[int, list[float]]:
        """Per-hand net profit for every player, read straight off the game
        objects (the env computes payouts at the terminal state)."""
        payouts_by_player = {p.player_id: p.payout for p in self.env.last_payouts}
        insurance_by_player = {p.player_id: p.payout for p in self.env.last_insurance_payouts}

        hands_by_player: dict[int, list] = {}
        for hand in self.env.game_state.player_hands:
            hands_by_player.setdefault(hand.player_id, []).append(hand)

        rewards = {}
        for pid in self.env.player_ids:
            hand_rewards = []
            payout_list = payouts_by_player.get(pid, [])
            ins_payout = insurance_by_player.get(pid, 0.0)

            for i, hand in enumerate(hands_by_player.get(pid, [])):
                net_reward = 0.0
                bet = hand.bet
                if i < len(payout_list):
                    amount = payout_list[i]
                    net_reward += amount if amount < 0 else (amount - bet)

                if hand.insurance:
                    net_reward -= (bet / 2.0)

                if i == 0:
                    net_reward += ins_payout

                hand_rewards.append(net_reward)

            rewards[pid] = hand_rewards

        return rewards
