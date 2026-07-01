from typing import Any

from Blackjack_env import Blackjack_env
from Entitys.Action import Action


class AgentSession:
    """
    A Reinforcement Learning wrapper for the Blackjack environment.
    Uses per-hand terminal rewards for TD and MC agents.
    """
    def __init__(self, player_ids: list[int], use_betting=False):
        self.env = Blackjack_env(player_ids, use_betting=use_betting)
        self.base_bet = 1.0

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        bets = {pid: self.base_bet for pid in self.env.player_ids}
        obs = self.env.reset(player_ids=self.env.player_ids, bets=bets)

        if self.env.phase.name == "DEALER_TURN":
            self.env.game_state.executeDealer()
            obs = self.env.get_state()

        info = {}
        if self.env.is_finished():
            info["agent_rewards"] = self._calculate_all_net_rewards(obs)

        return obs, info

    def step(self, action: Action) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self.env.game_state.round_finished and self.env.phase.name not in ["FINISHED", "DEALER_TURN"]:
            self.env.game_state._check_player_phase_end()
        if self.env.phase.name == "DEALER_TURN":
            self.env.game_state.executeDealer()

        if self.env.is_finished():
            obs = self.env.get_state()
            info = {"agent_rewards": self._calculate_all_net_rewards(obs)}
            return obs, 0.0, True, False, info

        current_player = self.env.current_player_id
        current_hand_idx = self.env.game_state.current_hand_idx

        if current_player is None:
            raise RuntimeError("No current player available. Is the round already finished?")

        legal_actions = self.get_legal_actions()
        if action is not Action.Skip and action not in legal_actions:
            raise ValueError(f"Illegal action {action}.")

        obs = self.env.step(action)
        terminated = self.env.is_finished()
        truncated = False
        reward = 0.0
        info = {}

        if terminated:
            all_rewards = self._calculate_all_net_rewards(obs)
            player_rewards = all_rewards.get(current_player, [])
            reward = player_rewards[current_hand_idx] if current_hand_idx < len(player_rewards) else 0.0
            info["agent_rewards"] = all_rewards

        return obs, reward, terminated, truncated, info

    def get_legal_actions(self) -> list[Action]:
        return self.env.get_possible_actions()

    def get_legal_action_names(self) -> list[str]:
        return [a.name for a in self.get_legal_actions()]

    def _calculate_all_net_rewards(self, state: dict[str, Any]) -> dict[int, list[float]]:
        rewards = {}
        payouts_by_player = {p["player_id"]: p["payout"] for p in state["payouts"]}
        insurance_by_player = {p["player_id"]: p["payout"] for p in state["insurance_payouts"]}

        for pid in self.env.player_ids:
            hand_rewards = []
            player_state = state["players"][pid]
            hands = player_state["hands"]

            payout_list = payouts_by_player.get(pid, [])
            ins_payout = insurance_by_player.get(pid, 0.0)

            for i, hand in enumerate(hands):
                net_reward = 0.0
                bet = hand["bet"]
                if i < len(payout_list):
                    amount = payout_list[i]
                    if amount < 0:
                        net_reward += amount
                    else:
                        net_reward += (amount - bet)

                if hand["insurance"]:
                    net_reward -= (bet / 2.0)

                if i == 0:
                    net_reward += ins_payout

                hand_rewards.append(net_reward)

            rewards[pid] = hand_rewards

        return rewards
