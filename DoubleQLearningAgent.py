import random

from TDAgent import TDAgent
from Entitys.Action import Action


class DoubleQLearningAgent(TDAgent):
    """Double Q-Learning: two value tables remove the maximization bias of
    plain Q-Learning. One table is updated per step; the other evaluates the
    greedy action. ``self.Q`` mirrors their average for the shared plotting /
    policy-extraction code in the base ``Agent``."""

    def __init__(self, player_id, epsilon=0.1, alpha=None, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha,
                         gamma=gamma, use_counting=use_counting)
        self.Q1 = {}
        self.Q2 = {}

    def _ensure_state_exists(self, state, legal_actions):
        for table in (self.Q, self.Q1, self.Q2):
            table.setdefault(state, {})
        for a in legal_actions:
            for table in (self.Q, self.Q1, self.Q2):
                table[state].setdefault(a, 0.0)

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

    def _learn_step(self, state, action, step_reward, next_state, next_actions, history, t):
        if random.random() < 0.5:
            q_update, q_eval = self.Q1, self.Q2
        else:
            q_update, q_eval = self.Q2, self.Q1

        if next_actions is None:
            bootstrap = 0.0
        else:
            max_q = max(q_update[next_state][a] for a in next_actions)
            best_actions = [a for a in next_actions if q_update[next_state][a] == max_q]
            bootstrap = q_eval[next_state][random.choice(best_actions)]

        target = step_reward + self.gamma * bootstrap
        alpha = self._step_size(state, action)
        q_update[state][action] += alpha * (target - q_update[state][action])
        self.Q[state][action] = (self.Q1[state][action] + self.Q2[state][action]) / 2.0
