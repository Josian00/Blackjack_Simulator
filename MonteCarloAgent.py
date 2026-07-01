from Agent import Agent
from Entitys.Action import Action

class MonteCarloAgent(Agent):
    def __init__(self, player_id, epsilon=0.1, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, gamma=gamma, use_counting=use_counting)
        
        self.returns = {}
        self.episode_history = {}

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        """Records the states and actions visited during the round."""
        if state is not None and action != Action.Skip:
            if hand_idx not in self.episode_history:
                self.episode_history[hand_idx] = []
            self.episode_history[hand_idx].append((state, action))

    def end_episode(self, final_rewards):
        """Updates the Q-table at the end of the round."""
        # Loop through each separate hand trajectory
        for hand_idx, history in self.episode_history.items():
            # Safely grab the specific reward for this specific hand
            reward = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0
            
            visited_state_actions = []
            for item in history:
                if item not in visited_state_actions:
                    visited_state_actions.append(item)
            
            for (state, action) in visited_state_actions:
                if (state, action) not in self.returns:
                    self.returns[(state, action)] = []

                # correctly handle split rewards
                if action == Action.Split:
                    true_reward = sum(final_rewards)
                else:
                    true_reward = reward
                
                # Apply the isolated reward
                self.returns[(state, action)].append(true_reward)
                
                if state not in self.Q:
                    self.Q[state] = {}
                    
                self.Q[state][action] = sum(self.returns[(state, action)]) / len(self.returns[(state, action)])
                
        # Clear the parallel histories for the next round
        self.episode_history = {}