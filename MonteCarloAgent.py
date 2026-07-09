from Agent import Agent
from Entitys.Action import Action


class MonteCarloAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, gamma=gamma, use_counting=use_counting)
        self.returns_count = {}    # visit count N(s, a) for the running mean
        self.episode_history = {}  # per-hand trajectory recorded during the round

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        """Record the (state, action) visited on hand ``hand_idx`` this round."""
        if state is not None and action != Action.Skip:
            self.episode_history.setdefault(hand_idx, []).append((state, action))

    def end_episode(self, final_rewards):
        """Fold each first-visited pair's return into its running-mean Q-value."""
        for hand_idx, history in self.episode_history.items():
            reward = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0

            seen = set()
            for (state, action) in history:      # first-visit
                if (state, action) in seen:
                    continue
                seen.add((state, action))

                # A split's return is the summed payout of every hand it spawned.
                true_reward = sum(final_rewards) if action == Action.Split else reward

                n = self.returns_count.get((state, action), 0) + 1
                self.returns_count[(state, action)] = n
                bucket = self.Q.setdefault(state, {})
                bucket[action] = bucket.get(action, 0.0) + (true_reward - bucket.get(action, 0.0)) / n

        self.episode_history = {}
