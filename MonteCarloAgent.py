from Agent import Agent
from Entitys.Action import Action

class MonteCarloAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, gamma=1.0):
        super().__init__(player_id=player_id, epsilon=epsilon, gamma=gamma)
        
        self.returns = {}
        self.episode_history = []

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        """Records the states and actions visited during the round."""
        if state is not None and action != Action.Skip:
            self.episode_history.append((state, action))

    def end_episode(self, final_reward):
        """Updates the Q-table at the end of the round."""
        visited_state_actions = []
        for item in self.episode_history:
            if item not in visited_state_actions:
                visited_state_actions.append(item)
        
        for (state, action) in visited_state_actions:
            if (state, action) not in self.returns:
                self.returns[(state, action)] = []
            
            self.returns[(state, action)].append(final_reward)
            
            if state not in self.Q:
                self.Q[state] = {}
                
            self.Q[state][action] = sum(self.returns[(state, action)]) / len(self.returns[(state, action)])
            
        self.episode_history = []