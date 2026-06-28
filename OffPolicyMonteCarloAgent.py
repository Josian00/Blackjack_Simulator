from Agent import Agent
from Entitys.Action import Action

class OffPolicyMonteCarloAgent(Agent):
    """
    Off-Policy Monte Carlo Control algorithm.
    Learns the optimal target policy while following an exploratory behavior policy.
    """
    def __init__(self, player_id, epsilon=0.1, gamma=1.0):
        # Initialize BaseAgent (Q-table, epsilon, gamma)
        # Note: We don't need alpha for this algorithm, as the step size is W / C
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=1.0, gamma=gamma)
        
        # C(s, a): Cumulative sum of importance sampling weights
        self.C = {}
        
        # Tracks the episode: S_t, A_t, and the available legal actions at time t
        self.episode_history = []
        self._current_legal_actions = []

    def choose_action(self, state, legal_actions):
        """
        Behavior policy b: Uses the parent class's epsilon-greedy implementation.
        We intercept the call to save the exact legal actions considered at this step.
        """
        # Let the parent class handle the epsilon-greedy logic and Action.Skip removal
        action = super().choose_action(state, legal_actions)
        
        # Save the active legal actions so we can calculate b(At|St) later
        self._current_legal_actions = list(legal_actions)
        
        return action

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        """
        Records the states, actions, and legal choices visited during the round.
        """
        if state is not None and action != Action.Skip:
            self.episode_history.append((state, action, self._current_legal_actions))

    def end_episode(self, final_reward):
        """
        The core Off-Policy MC math. 
        Loops backward through the episode to update Q-values using importance sampling.
        """
        G = 0.0
        W = 1.0
        
        # Loop for each step of episode, t = T-1, T-2, ..., 0
        for t in reversed(range(len(self.episode_history))):
            state, action, legal_actions = self.episode_history[t]
            
            # G <- gamma * G + R_{t+1}
            # In Blackjack, the only reward is dealt at the terminal state
            if t == len(self.episode_history) - 1:
                G = final_reward
            else:
                G = self.gamma * G
                
            # Initialize C(s, a) if it doesn't exist
            if state not in self.C:
                self.C[state] = {}
            if action not in self.C[state]:
                self.C[state][action] = 0.0
                
            # C(St, At) <- C(St, At) + W
            self.C[state][action] += W
            
            # Q(St, At) <- Q(St, At) + (W / C(St, At)) * [G - Q(St, At)]
            self._ensure_state_exists(state, legal_actions)
            current_q = self.Q[state][action]
            self.Q[state][action] = current_q + (W / self.C[state][action]) * (G - current_q)
            
            # Pi(St) <- argmax_a Q(St, a)
            max_q = max(self.Q[state][a] for a in legal_actions)
            best_actions = [a for a in legal_actions if self.Q[state][a] == max_q]
            
            # Break ties consistently (e.g., sort alphabetically by action name)
            pi_St = sorted(best_actions, key=lambda x: x.name)[0]
            
            # If At != Pi(St) then exit inner Loop
            if action != pi_St:
                break
                
            # W <- W * (1 / b(At|St))
            # Calculate the behavior policy's probability of picking At
            num_legal = len(legal_actions)
            num_best = len(best_actions)
            
            # In our epsilon-greedy behavior policy:
            # P(explore) = epsilon / num_legal
            # P(exploit) = (1 - epsilon) / num_best (only if action is among best_actions)
            prob_explore = self.epsilon / num_legal
            prob_exploit = (1.0 - self.epsilon) / num_best if action in best_actions else 0.0
            
            b_At_St = prob_explore + prob_exploit
            
            # Update importance sampling weight
            W = W * (1.0 / b_At_St)
            
        # Clear history for the next episode
        self.episode_history = []