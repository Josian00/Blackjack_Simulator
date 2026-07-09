"""
QLearningAgent.py

Off-policy temporal-difference control. This concrete ``TDAgent`` only has to
define the bootstrap target: Q-Learning backs up the *greedy* value
``max_a Q(s', a)`` of the next state, ignoring the action the exploratory
behaviour policy actually takes next -- which is exactly what makes it
off-policy. All trajectory recording and the backward TD update itself live in
``TDAgent``.
"""

from TDAgent import TDAgent


class QLearningAgent(TDAgent):
    def _bootstrap_value(self, next_state, next_actions, history, t):
        return max(self.Q[next_state][a] for a in next_actions)
