# Import the universal loop
from Trainer import train_agent

# Import whatever agents you've built
from MonteCarloAgent import MonteCarloAgent
from QLearningAgent import QLearningAgent

if __name__ == "__main__":
    PLAYER_ID = 1
    
    # ---------------------------------------------------------
    # Scenario A: Train a Q-Learning Agent
    # ---------------------------------------------------------
    q_agent = QLearningAgent(player_id=PLAYER_ID, epsilon=0.1)
    
    # Plug it in!
    trained_q_agent = train_agent(q_agent, episodes=500000)
    trained_q_agent.save_policy_image("q_learning_policy.png")
    
    # ---------------------------------------------------------
    # Scenario B: Train a Monte Carlo Agent
    # ---------------------------------------------------------
    mc_agent = MonteCarloAgent(player_id=PLAYER_ID, epsilon=0.1)
    
    # Plug it in!
    trained_mc_agent = train_agent(mc_agent, episodes=50000)
    trained_mc_agent.save_policy_image("monte_carlo_policy.png")