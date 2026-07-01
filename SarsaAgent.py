from Agent import Agent
from Entitys.Action import Action


class SarsaAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha, gamma=gamma, use_counting=use_counting)
        self.episode_history = {}

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        if state is None or action == Action.Skip:
            return

        if hand_idx not in self.episode_history:
            self.episode_history[hand_idx] = []

        self.episode_history[hand_idx].append(
            (state, action, next_state, list(next_legal_actions), terminated)
        )

    def _split_return(self, hand_idx, final_rewards):
        total = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0
        if (hand_idx + 1) < len(final_rewards):
            total += final_rewards[hand_idx + 1]
        return total

    def end_episode(self, final_rewards):
        for hand_idx, history in self.episode_history.items():
            hand_reward = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0

            for t in reversed(range(len(history))):
                state, action, next_state, next_legal_actions, terminated = history[t]
                self._ensure_state_exists(state, [action])

                if action == Action.Split:
                    step_reward = self._split_return(hand_idx, final_rewards)
                    next_q = 0.0
                elif terminated or next_state is None:
                    step_reward = hand_reward
                    next_q = 0.0
                else:
                    next_actions = [a for a in next_legal_actions if a != Action.Skip]
                    if not next_actions:
                        step_reward = hand_reward
                        next_q = 0.0
                    else:
                        next_action = history[t + 1][1] if (t + 1) < len(history) else None
                        if next_action not in next_actions:
                            next_action = next_actions[0]
                        self._ensure_state_exists(next_state, [next_action])
                        step_reward = 0.0
                        next_q = self.Q[next_state][next_action]

                current_q = self.Q[state][action]
                target = step_reward + self.gamma * next_q
                self.Q[state][action] = current_q + self.alpha * (target - current_q)

        self.episode_history = {}
