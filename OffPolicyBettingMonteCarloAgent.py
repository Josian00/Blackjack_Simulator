import os
import pickle
import random

from Agent import Agent
from Entitys.Action import Action


class OffPolicyBettingMonteCarloAgent(Agent):
    def __init__(self, player_id, play_policy=None, epsilon=0.1, gamma=1.0,
                 use_counting=True, use_side_counts=False):
        # alpha is unused (learning is a running average); pass 0.0 for clarity.
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=0.0,
                         gamma=gamma, use_counting=use_counting,
                         use_side_counts=use_side_counts)
        self.play_policy = play_policy if play_policy is not None else {}
        self.returns_count = {}   # first-visit MC visit count, betting states only
        self.episode_bets = []

    def set_play_policy(self, play_policy):
        self.play_policy = play_policy

    def load_play_policy(self, filename):
        filepath = os.path.join("results", filename)
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.play_policy = data.get("Q", {})
        print(f"[{self.__class__.__name__}] Loaded play policy from {filepath} "
              f"({len(self.play_policy)} states)")

    @staticmethod
    def _is_bet_state(state):
        # "BET" states are ("BET", count) or, with side counts,
        # ("BET", count, five, ace)
        return isinstance(state, tuple) and len(state) >= 2 and state[0] == "BET"

    def choose_action(self, state, legal_actions):
        actions = list(legal_actions)
        if actions == [Action.Skip]:
            return Action.Skip
        if self._is_bet_state(state):
            return self._choose_bet(state, actions)
        return self._play_action(state, actions)

    def _choose_bet(self, state, actions):
        self._ensure_state_exists(state, actions)
        if random.random() < self.epsilon:
            return random.choice(actions)
        return self._greedy_action(state, actions)

    def _play_action(self, state, actions):
        choices = self._playable_actions(actions)

        q = self.play_policy.get(state)
        if not q and state is not None:
            q = self.play_policy.get(state[:-1] + (0,))

        if q:
            legal_q = {a: v for a, v in q.items() if a in choices}
            if legal_q:
                max_q = max(legal_q.values())
                best = [a for a, v in legal_q.items() if v == max_q]
                return random.choice(best)

        return Action.Stand if Action.Stand in choices else choices[0]

    def update(self, state, action, reward, next_state, next_legal_actions,
               terminated, hand_idx=0):
        if self._is_bet_state(state) and action != Action.Skip:
            self.episode_bets.append((state, action))

    def end_episode(self, final_rewards):
        total_return = sum(final_rewards)

        seen = set()
        for (state, action) in self.episode_bets:      # first-visit
            if (state, action) in seen:
                continue
            seen.add((state, action))
            n = self.returns_count.get((state, action), 0) + 1
            self.returns_count[(state, action)] = n
            bucket = self.Q.setdefault(state, {})
            bucket[action] = bucket.get(action, 0.0) + (total_return - bucket.get(action, 0.0)) / n

        self.episode_bets = []

    def _save_payload(self, include_history=False):
        return {
            "Q": self.Q,
            "play_policy": self.play_policy,
            "returns_count": self.returns_count,
            "reward_history": self.reward_history if include_history else [],
            "use_counting": self.use_counting,
            "use_side_counts": self.use_side_counts,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
        }

    def _load_payload(self, data):
        self.Q = data.get("Q", {})
        self.play_policy = data.get("play_policy", self.play_policy)
        self.returns_count = data.get("returns_count", {})
        self.reward_history = data.get("reward_history", [])
        self.use_counting = data.get("use_counting", self.use_counting)
        self.use_side_counts = data.get("use_side_counts", self.use_side_counts)
        self.epsilon = data.get("epsilon", self.epsilon)
        self.gamma = data.get("gamma", self.gamma)

    def save(self, filename="betting_agent.pkl", include_history=False):
        super().save(filename, include_history)

    def load(self, filename="betting_agent.pkl"):
        super().load(filename)
