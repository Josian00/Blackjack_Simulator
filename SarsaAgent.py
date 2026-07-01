from TDAgent import TDAgent


class SarsaAgent(TDAgent):
    """On-policy TD control: bootstrap off the action actually taken next."""

    def _bootstrap_value(self, next_state, next_actions, history, t):
        # ``_bootstrap_value`` is only called for non-terminal steps (t < last),
        # so the following decision on this hand is history[t + 1].
        next_action = history[t + 1][1]
        if next_action not in next_actions:
            next_action = next_actions[0]
        self._ensure_state_exists(next_state, [next_action])
        return self.Q[next_state][next_action]
