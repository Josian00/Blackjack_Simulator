"""
ESarsaAgent.py

Expected SARSA. Instead of bootstrapping off a single sampled next action (plain
SARSA), it backs up the *expectation* of Q over the next state under the current
epsilon-greedy policy. Averaging out the choice of next action removes that
sampling noise, giving a lower-variance update while remaining on-policy. Only
the bootstrap differs from the base ``TDAgent``.
"""

from TDAgent import TDAgent


class ESarsaAgent(TDAgent):
    def _bootstrap_value(self, next_state, next_actions, history, t):
        q = self.Q[next_state]
        max_q = max(q[a] for a in next_actions)
        best_actions = [a for a in next_actions if q[a] == max_q]

        n, b = len(next_actions), len(best_actions)
        expected_q = 0.0
        for a in next_actions:
            prob = self.epsilon / n
            if a in best_actions:
                prob += (1.0 - self.epsilon) / b
            expected_q += prob * q[a]
        return expected_q
