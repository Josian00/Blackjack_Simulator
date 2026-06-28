from Agent import Agent
from Entitys.Action import Action

class ESarsaAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, alpha=0.1):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):

        self._ensure_state_exists(state, [action])

        if terminated or next_state == None:
            future_q = 0.0
        else:
            self._ensure_state_exists(next_state, next_legal_actions)

            max_q  = max(self.Q[next_state][action] for action in next_legal_actions)
            best_actions = [a for a in next_legal_actions if self.Q[next_state][a] == max_q]
            num_legal = len(next_legal_actions)
            num_best = len(best_actions)

            future_q = 0.0
            for a in next_legal_actions:
                prob_explore = self.epsilon / num_legal
                prob_exploit = (1.0 - self.epsilon) / num_best if action in best_actions else 0.0
                total_prob_a = prob_explore+prob_exploit

                future_q += total_prob_a * self.Q[next_state][a]

        current_q = self.Q[state][action]

        self.Q[state][action] = current_q + self.alpha * (reward + self.gamma * future_q - current_q)
