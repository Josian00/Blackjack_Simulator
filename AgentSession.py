from typing import Any

from Blackjack_env import Blackjack_env
from Entitys.Action import Action

class AgentSession:
    """
    A Reinforcement Learning wrapper for the Blackjack environment.
    Removes balance tracking and explicit betting. Uses a base unit of 1.0 
    to calculate expected return/net profit at the end of the round.
    """
    def __init__(self, player_ids: list[int]):
        self.env = Blackjack_env(player_ids)
        self.base_bet = 1.0

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        bets = {pid: self.base_bet for pid in self.env.player_ids}
        obs = self.env.reset(player_ids=self.env.player_ids, bets=bets)
        
        # Check for instant-finishes (like initial Blackjacks)
        if self.env.phase.name == "DEALER_TURN":
            self.env.game_state.executeDealer()
            obs = self.env.get_state()
            
        info = {}
        if self.env.is_finished():
            info["agent_rewards"] = self._calculate_all_net_rewards(obs)
            
        return obs, info

    def step(self, action: Action) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        # --- CORE BUGFIX: Intercept the side-effect from GameState.possibleActions() ---
        # GameState.possibleActions() stealthily advances the hand if it's finished, which 
        # can leave the game in a state where round_finished=True but the dealer never plays.
        if self.env.game_state.round_finished and self.env.phase.name not in ["FINISHED", "DEALER_TURN"]:
            self.env.game_state._check_player_phase_end()
            if self.env.phase.name == "DEALER_TURN":
                self.env.game_state.executeDealer()

        # If the game was stealthily finished while checking actions, return terminal state safely
        if self.env.is_finished():
            obs = self.env.get_state()
            info = {"agent_rewards": self._calculate_all_net_rewards(obs)}
            return obs, 0.0, True, False, info
        # --------------------------------------------------------------------------------

        current_player = self.env.current_player_id
        
        if current_player is None:
            raise RuntimeError("No current player available. Is the round already finished?")

        legal_actions = self.get_legal_actions()
        if action is not Action.Skip and action not in legal_actions:
            raise ValueError(f"Illegal action {action}.")

        # Execute the action in the underlying environment
        obs = self.env.step(action)
        
        terminated = self.env.is_finished()
        truncated = False
        reward = 0.0
        info = {}

        if terminated:
            # Calculate final net winnings for all players
            all_rewards = self._calculate_all_net_rewards(obs)
            reward = all_rewards.get(current_player, 0.0)
            info["agent_rewards"] = all_rewards

        return obs, reward, terminated, truncated, info

    def get_legal_actions(self) -> list[Action]:
        return self.env.get_possible_actions()

    def get_legal_action_names(self) -> list[str]:
        return [a.name for a in self.get_legal_actions()]

    def _calculate_all_net_rewards(self, state: dict[str, Any]) -> dict[int, float]:
        rewards = {}
        payouts_by_player = {p["player_id"]: p["payout"] for p in state["payouts"]}
        insurance_by_player = {p["player_id"]: p["payout"] for p in state["insurance_payouts"]}
        
        for pid in self.env.player_ids:
            net_reward = 0.0
            player_state = state["players"][pid]
            hands = player_state["hands"]
            
            payout_list = payouts_by_player.get(pid, [])
            ins_payout = insurance_by_player.get(pid, 0.0)
            
            for i, hand in enumerate(hands):
                bet = hand["bet"]
                if i < len(payout_list):
                    amount = payout_list[i]
                    if amount < 0:
                        net_reward += amount
                    else:
                        net_reward += (amount - bet)
                        
                if hand["insurance"]:
                    net_reward -= (bet / 2.0)
                    
            net_reward += ins_payout
            rewards[pid] = net_reward
            
        return rewards