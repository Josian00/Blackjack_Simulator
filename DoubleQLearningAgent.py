"""
DoubleQLearningAgent.py

Double Q-Learning. Plain Q-Learning bootstraps off ``max_a Q(s', a)``, which
systematically over-estimates action values because the same noisy Q-table is
used both to pick the best next action and to value it. Double Q-Learning removes
that maximisation bias by keeping two independent tables: on each step one table
is updated toward a target valued by the *other* table (one selects the greedy
action, the other evaluates it). ``self.Q`` mirrors the average of the two so the
shared plotting and policy-extraction code in ``Agent`` works unchanged. Only the
action selection (``_greedy_action``) and the update (``_learn_step``) differ
from the base ``TDAgent``; trajectory recording is inherited.
"""

import random

from TDAgent import TDAgent


class DoubleQLearningAgent(TDAgent):
    def __init__(self, player_id, epsilon=0.1, alpha=None, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha,
                         gamma=gamma, use_counting=use_counting)
        self.Q1 = {}
        self.Q2 = {}

    def _ensure_state_exists(self, state, legal_actions):
        for table in (self.Q, self.Q1, self.Q2):
            table.setdefault(state, {})
            for a in legal_actions:
                table[state].setdefault(a, 0.0)

    def _greedy_action(self, state, actions):
        q_sum = {a: self.Q1[state][a] + self.Q2[state][a] for a in actions}
        max_q = max(q_sum.values())
        best_actions = [a for a, q in q_sum.items() if q == max_q]
        return random.choice(best_actions)

    def _learn_step(self, state, action, step_reward, next_state, next_actions, history, t):
        # Update one table; value its greedy next action with the other table.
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
