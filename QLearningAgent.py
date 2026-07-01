from TDAgent import TDAgent


class QLearningAgent(TDAgent):
    """Off-policy TD control: bootstrap off the greedy (max) next action."""

    def _bootstrap_value(self, next_state, next_actions, history, t):
        return max(self.Q[next_state][a] for a in next_actions)
