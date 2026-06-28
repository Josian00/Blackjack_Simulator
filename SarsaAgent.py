from Agent import Agent
from Entitys.Action import Action

class SarsaAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, alpha=0.1):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha)

        self.planned_action = None

    def choose_action(self, state, legal_actions):
        if self.planned_action is not None:
            action_to_take = self.planned_action
            self.planned_action = None
            return action_to_take
        
        return super().choose_action(state, legal_actions)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):

        self._ensure_state_exists(state, [action])

        if terminated or next_state == None:
            future_q = 0.0
        else:
            self._ensure_state_exists(next_state, next_legal_actions)

            self.planned_action = super().choose_action(next_state, next_legal_actions)

            future_q = self.Q[next_state][self.planned_action]

        current_q = self.Q[state][action]

        self.Q[state][action] = current_q + self.alpha * (reward + self.gamma * future_q - current_q)
