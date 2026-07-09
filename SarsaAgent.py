"""
SarsaAgent.py

On-policy temporal-difference control. This concrete ``TDAgent`` bootstraps off
the action the behaviour policy *actually takes next* on the same hand, so it
learns the value of the epsilon-greedy policy it is following (unlike Q-Learning,
which backs up the greedy action regardless). Trajectory recording and the
backward TD update are inherited from ``TDAgent``; only the bootstrap differs.
"""

from TDAgent import TDAgent


class SarsaAgent(TDAgent):
    def _bootstrap_value(self, next_state, next_actions, history, t):
        # Only called for non-terminal steps (t < last), so the next decision on
        # this hand is history[t + 1].
        next_action = history[t + 1][1]
        if next_action not in next_actions:
            next_action = next_actions[0]
        self._ensure_state_exists(next_state, [next_action])
        return self.Q[next_state][next_action]
