from Agent import Agent
from Entitys.Action import Action

class MonteCarloAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, gamma=gamma, use_counting=use_counting)

        # First-visit MC. We keep only a visit count per (state, action) and fold
        # each new return into a running mean, rather than storing every return
        # and re-summing it. The old approach recomputed sum()/len() over the full
        # list on every visit, which is O(N) per update and O(N^2) over training --
        # the dominant cause of the slowdown at large episode counts.
        self.returns_count = {}
        self.episode_history = {}

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        """Records the states and actions visited during the round."""
        if state is not None and action != Action.Skip:
            if hand_idx not in self.episode_history:
                self.episode_history[hand_idx] = []
            self.episode_history[hand_idx].append((state, action))

    def end_episode(self, final_rewards):
        """Updates the Q-table at the end of the round via incremental averaging."""
        # Loop through each separate hand trajectory
        for hand_idx, history in self.episode_history.items():
            # Safely grab the specific reward for this specific hand
            reward = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0

            seen = set()
            for (state, action) in history:      # first-visit
                if (state, action) in seen:
                    continue
                seen.add((state, action))

                # correctly handle split rewards
                true_reward = sum(final_rewards) if action == Action.Split else reward

                # Incremental sample mean: mean += (x - mean) / n  ==  sum/len.
                n = self.returns_count.get((state, action), 0) + 1
                self.returns_count[(state, action)] = n
                bucket = self.Q.setdefault(state, {})
                bucket[action] = bucket.get(action, 0.0) + (true_reward - bucket.get(action, 0.0)) / n

        # Clear the parallel histories for the next round
        self.episode_history = {}
