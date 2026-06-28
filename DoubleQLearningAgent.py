from Agent import Agent
from Entitys.Action import Action
import random

class DoubleQLearningAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0):
        super().__init__(player_id=player_id, epsilon=epsilon,alpha=alpha, gamma=gamma)

        self.Q1 = {}
        self.Q2 = {}

    def _ensure_state_exists(self, state, legal_actions):
        super()._ensure_state_exists(state, legal_actions)
        
        if state not in self.Q1:
            self.Q1[state] = {}
            self.Q2[state] = {}
            
        for a in legal_actions:
            if a not in self.Q1[state]:
                self.Q1[state][a] = 0.0
                self.Q2[state][a] = 0.0

    def choose_action(self, state, legal_actions):
        if len(legal_actions) == 1 and legal_actions[0] == Action.Skip:
            return Action.Skip

        if Action.Skip in legal_actions and len(legal_actions) > 1:
            legal_actions.remove(Action.Skip)

        self._ensure_state_exists(state, legal_actions)

        if random.random() < self.epsilon:
            return random.choice(legal_actions)

        # Exploit using average of Q1 and Q2
        q_sums = {a: self.Q1[state][a] + self.Q2[state][a] for a in legal_actions}
        max_q = max(q_sums.values())
        best_actions = [a for a, q in q_sums.items() if q == max_q]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        self._ensure_state_exists(state, [action])

        if random.random() < 0.5:
            q_update, q_eval = self.Q1, self.Q2
        else:
            q_update, q_eval = self.Q2, self.Q1

        if terminated or next_state is None:
            eval_q = 0.0
        else:
            self._ensure_state_exists(next_state, next_legal_actions)

            # Use evaluating table to find best action
            max_q = max(q_update[next_state][a] for a in next_legal_actions)
            best_actions = [a for a in next_legal_actions if q_update[next_state][a] == max_q]
            best_next_action = random.choice(best_actions)
            
            # Evaluate with evaluating table
            eval_q = q_eval[next_state][best_next_action]

        # Apply the Bellman equation
        current_q = q_update[state][action]
        q_update[state][action] = current_q + self.alpha * (reward + self.gamma * eval_q - current_q)

        # Sync the final combined value back to the parent class's Q-table for visualization
        self.Q[state][action] = (self.Q1[state][action] + self.Q2[state][action]) / 2.0