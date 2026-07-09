from Agent import Agent
from Entitys.Action import Action


class OffPolicyMonteCarloAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=1.0, gamma=gamma,
                         use_counting=use_counting)
        self.C = {}  # cumulative importance-sampling weights C(s, a)
        self.episode_history = {}
        self._current_legal_actions = []

    def choose_action(self, state, legal_actions):
        action = super().choose_action(state, legal_actions)
        self._current_legal_actions = list(legal_actions)
        return action

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        if state is not None and action != Action.Skip:
            self.episode_history.setdefault(hand_idx, []).append(
                (state, action, self._current_legal_actions))

    def end_episode(self, final_rewards):
        for hand_idx, history in self.episode_history.items():
            W = 1.0

            # A Split's return is the sum of all hands it spawned; any other
            # trajectory earns only this hand's own terminal reward.
            has_split = any(act == Action.Split for _, act, _ in history)
            if has_split:
                G = sum(final_rewards)
            else:
                G = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0

            for t in reversed(range(len(history))):
                state, action, legal_actions = history[t]

                legal_actions = [a for a in legal_actions if a != Action.Skip] or legal_actions

                self.C.setdefault(state, {})
                self.C[state][action] = self.C[state].get(action, 0.0) + W

                self._ensure_state_exists(state, legal_actions)
                current_q = self.Q[state][action]
                self.Q[state][action] = current_q + (W / self.C[state][action]) * (G - current_q)

                # Greedy target action
                max_q = max(self.Q[state][a] for a in legal_actions)
                best_actions = [a for a in legal_actions if self.Q[state][a] == max_q]
                pi_St = sorted(best_actions, key=lambda x: x.name)[0]

                if action != pi_St:
                    break

                b_At_St = self.epsilon / len(legal_actions) + (1.0 - self.epsilon) / len(best_actions)
                W = W / b_At_St
                G = self.gamma * G

        self.episode_history = {}
