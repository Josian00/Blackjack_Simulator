from Agent import Agent
from Entitys.Action import Action

class OffPolicyMonteCarloAgent(Agent):
    """
    Off-Policy Monte Carlo Control algorithm.
    Learns the optimal target policy while following an exploratory behavior policy.
    """
    def __init__(self, player_id, epsilon=0.1, gamma=1.0, use_counting=False):
        # Initialize BaseAgent (Q-table, epsilon, gamma)
        # Note: We don't need alpha for this algorithm, as the step size is W / C
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=1.0, gamma=gamma, use_counting=use_counting)
        
        # C(s, a): Cumulative sum of importance sampling weights
        self.C = {}
        
        # Tracks the episode: S_t, A_t, and the available legal actions at time t
        self.episode_history = {}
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

    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        """
        Records the states, actions, and legal choices visited during the round.
        """
        if state is not None and action != Action.Skip:
            if hand_idx not in self.episode_history:
                self.episode_history[hand_idx] = []
            self.episode_history[hand_idx].append((state, action, self._current_legal_actions))

    def end_episode(self, final_rewards):
        for hand_idx, history in self.episode_history.items():
            W = 1.0
            
            # 1. Isolate the exact true reward this specific action path earned.
            # If the action was a Split, its return is the sum of ALL hands it spawned.
            # Otherwise, its return is strictly the reward for this individual hand.
            has_split = any(act == Action.Split for _, act, _ in history)
            if has_split:
                G = sum(final_rewards)
            else:
                G = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0
            
            # 2. Correct backward loop traversal
            for t in reversed(range(len(history))):
                state, action, legal_actions = history[t]

                # The greedy target policy and the behaviour probabilities are
                # defined over the real choices only; Skip is a no-op filler
                # whose Q stays 0 and would otherwise win the argmax over
                # losing actions and break the importance-sampling chain.
                legal_actions = [a for a in legal_actions if a != Action.Skip] or legal_actions

                # If using gamma < 1.0 and rewards were step-based, you'd accumulate here.
                # Since Blackjack rewards are purely terminal, G remains constant up the chain if gamma=1.0.
                # If gamma < 1.0, you must track step offsets: G = step_reward + self.gamma * G
                
                if state not in self.C:
                    self.C[state] = {}
                if action not in self.C[state]:
                    self.C[state][action] = 0.0
                    
                self.C[state][action] += W
                
                self._ensure_state_exists(state, legal_actions)
                current_q = self.Q[state][action]
                
                # Update Q-value using Cumulative Importance Weights
                self.Q[state][action] = current_q + (W / self.C[state][action]) * (G - current_q)
                
                # Determine the greedy target policy choice (deterministic)
                max_q = max(self.Q[state][a] for a in legal_actions)
                best_actions = [a for a in legal_actions if self.Q[state][a] == max_q]
                pi_St = sorted(best_actions, key=lambda x: x.name)[0]
                
                # Off-policy convergence guard: If the behavior action diverges 
                # from the target policy, the target probability becomes 0, breaking the chain.
                if action != pi_St:
                    break
                    
                # 3. Correct Behavior Probability Math
                num_legal = len(legal_actions)
                num_best = len(best_actions)
                
                prob_explore = self.epsilon / num_legal
                prob_exploit = (1.0 - self.epsilon) / num_best # Guaranteed to be in best_actions if action == pi_St
                b_At_St = prob_explore + prob_exploit
                
                # Update Importance Sampling Weight
                W = W * (1.0 / b_At_St)
                
                # If gamma was fractional, apply discounting for the next step up:
                G = self.gamma * G
                
        self.episode_history = {}