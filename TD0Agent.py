from Agent import Agent

class TD0Agent(Agent):
    def __init__(self, player_id, target_policy, alpha=0.1, gamma=1.0, use_counting=False):
        # We set epsilon to 0.0 because we are strictly following the target policy
        super().__init__(player_id=player_id, epsilon=0.0, alpha=alpha, gamma=gamma, use_counting=use_counting)
        self.target_policy = target_policy

    def choose_action(self, state, legal_actions):
        # Simply look up what the fixed policy says to do
        if state in self.target_policy and self.target_policy[state] in legal_actions:
            return self.target_policy[state]
        return super().choose_action(state, legal_actions)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        if state is None:
            return
        self._ensure_state_exists(state, [action])

        if terminated or next_state is None:
            next_q = 0.0
        else:
            self._ensure_state_exists(next_state, next_legal_actions)
            # Find what action the policy WOULD take next
            next_action = self.choose_action(next_state, next_legal_actions)
            next_q = self.Q[next_state][next_action]

        # The TD update rule, but applied to Q(s,a) instead of V(s)
        current_q = self.Q[state][action]
        self.Q[state][action] = current_q + self.alpha * (reward + self.gamma * next_q - current_q)