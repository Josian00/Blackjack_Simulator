from Agent import Agent
from Entitys.Action import Action
import random


class DoubleQLearningAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha, gamma=gamma, use_counting=use_counting)
        self.Q1 = {}
        self.Q2 = {}
        self.episode_history = {}

    def _ensure_state_exists(self, state, legal_actions):
        if state not in self.Q:
            self.Q[state] = {}
        if state not in self.Q1:
            self.Q1[state] = {}
        if state not in self.Q2:
            self.Q2[state] = {}

        for a in legal_actions:
            if a not in self.Q[state]:
                self.Q[state][a] = 0.0
            if a not in self.Q1[state]:
                self.Q1[state][a] = 0.0
            if a not in self.Q2[state]:
                self.Q2[state][a] = 0.0

    def choose_action(self, state, legal_actions):
        actions = list(legal_actions)

        if len(actions) == 1 and actions[0] == Action.Skip:
            return Action.Skip

        if Action.Skip in actions and len(actions) > 1 and Action.Insurance not in actions:
            actions.remove(Action.Skip)

        self._ensure_state_exists(state, actions)

        if random.random() < self.epsilon:
            return random.choice(actions)

        q_sum = {a: self.Q1[state][a] + self.Q2[state][a] for a in actions}
        max_q = max(q_sum.values())
        best_actions = [a for a, q in q_sum.items() if q == max_q]
        return random.choice(best_actions)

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

                if random.random() < 0.5:
                    q_update, q_eval = self.Q1, self.Q2
                else:
                    q_update, q_eval = self.Q2, self.Q1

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
                        self._ensure_state_exists(next_state, next_actions)
                        max_q = max(q_update[next_state][a] for a in next_actions)
                        best_actions = [a for a in next_actions if q_update[next_state][a] == max_q]
                        next_action = random.choice(best_actions)
                        step_reward = 0.0
                        next_q = q_eval[next_state][next_action]

                current_q = q_update[state][action]
                target = step_reward + self.gamma * next_q
                q_update[state][action] = current_q + self.alpha * (target - current_q)
                self.Q[state][action] = (self.Q1[state][action] + self.Q2[state][action]) / 2.0

        self.episode_history = {}
