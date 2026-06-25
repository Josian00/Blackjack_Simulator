from Agent import Agent
from Entitys.Action import Action

class QLearningAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0):
        super().__init__(player_id=player_id, epsilon=epsilon,alpha=alpha, gamma=gamma)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        ### Abgleichen mit Buch
        self._ensure_state_exists(state, [action])

        if terminated or next_state == None:
            max_future_q = 0.0
        else:
            self._ensure_state_exists(next_state, next_legal_actions)

            max_future_q  = max(self.Q[next_state][action] for action in next_legal_actions)
        
        current_q = self.Q[state][action]

        self.Q[state][action] = current_q + self.alpha * (reward + self.gamma * max_future_q - current_q)

