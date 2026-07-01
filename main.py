# Import the universal loop
from Trainer import train_agent, evaluate_agent

# Import whatever agents you've built
from MonteCarloAgent import MonteCarloAgent
from QLearningAgent import QLearningAgent
from OffPolicyMonteCarloAgent import OffPolicyMonteCarloAgent
from ESarsaAgent import ESarsaAgent
from SarsaAgent import SarsaAgent
from DoubleQLearningAgent import DoubleQLearningAgent
from TD0Agent import TD0Agent

if __name__ == "__main__":
    PLAYER_ID = 1

    ### MonteCarlo ###
    agent = MonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=5000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("mc_hard_totals.png")
    trained_agent.save_soft_totals_policy("mc_soft_totals.png")
    trained_agent.save_pairs_policy("mc_pairs.png")
    
    trained_agent.plot_convergence("mc_convergence.png", window_size=10000)
    trained_agent.save_betting_policy("mc_betting_policy.png")

    trained_agent.save(filename="mc_5m_expdecay_episodes.pkl")
    
    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### OffPolicyMonteCarlo ###
    agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=5000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("offmc_hard_totals.png")
    trained_agent.save_soft_totals_policy("offmc_soft_totals.png")
    trained_agent.save_pairs_policy("offmc_pairs.png")
    
    trained_agent.plot_convergence("offmc_convergence.png", window_size=500000)
    trained_agent.save_betting_policy("offmc_betting_policy.png")

    trained_agent.save(filename="offmc_5m_expdecay_episodes.pkl")
    
    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    # ### Q-Learning ###
    # agent = QLearningAgent(player_id=PLAYER_ID, epsilon=0.1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=1000000, use_betting=False)
    
    # trained_agent.save_hard_totals_policy("qlearning_hard_totals.png")
    # trained_agent.save_soft_totals_policy("qlearning_soft_totals.png")
    # trained_agent.save_pairs_policy("qlearning_pairs.png")
    
    # trained_agent.plot_convergence("qlearning_convergence.png", window_size=100000)
    # trained_agent.save_betting_policy("qlearning_betting_policy.png")

    # trained_agent.save(filename="qlearning_1m_episodes.pkl")
    
    # expected_value = evaluate_agent(trained_agent, episodes=500000, use_betting=False)

    # ### Expected Sarsa ###
    # agent = ESarsaAgent(player_id=PLAYER_ID, epsilon=0.1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=1000000, use_betting=False)
    
    # trained_agent.save_hard_totals_policy("esarsa_hard_totals.png")
    # trained_agent.save_soft_totals_policy("esarsa_soft_totals.png")
    # trained_agent.save_pairs_policy("esarsa_pairs.png")
    
    # trained_agent.plot_convergence("esarsa_convergence.png", window_size=100000)
    # trained_agent.save_betting_policy("esarsa_betting_policy.png")
    
    # trained_agent.save(filename="esarsa_1m_episodes.pkl")

    # expected_value = evaluate_agent(trained_agent, episodes=500000, use_betting=False)

    # ### Sarsa ###
    # agent = SarsaAgent(player_id=PLAYER_ID, epsilon=0.1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=5000000, use_betting=False)
    
    # trained_agent.save_hard_totals_policy("sarsa_hard_totals.png")
    # trained_agent.save_soft_totals_policy("sarsa_soft_totals.png")
    # trained_agent.save_pairs_policy("sarsa_pairs.png")
    
    # trained_agent.plot_convergence("sarsa_convergence.png", window_size=200000)
    # trained_agent.save_betting_policy("sarsa_betting_policy.png")
    
    # trained_agent.save(filename="sarsa_5m_episodes.pkl")

    # expected_value = evaluate_agent(trained_agent, episodes=500000, use_betting=False)

    # ### Double Q-Learning ###
    # agent = DoubleQLearningAgent(player_id=PLAYER_ID, epsilon=0.1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=1000000, use_betting=False)
    
    # trained_agent.save_hard_totals_policy("doubleq_hard_totals.png")
    # trained_agent.save_soft_totals_policy("doubleq_soft_totals.png")
    # trained_agent.save_pairs_policy("doubleq_pairs.png")
    
    # trained_agent.plot_convergence("doubleq_convergence.png", window_size=100000)
    # trained_agent.save_betting_policy("doubleq_betting_policy.png")
    
    # trained_agent.save(filename="doubleq_1m_episodes.pkl")

    # expected_value = evaluate_agent(trained_agent, episodes=500000, use_betting=False)

    ### TD 0 Agent ###
    # agent = TD0Agent(player_id=PLAYER_ID)
    
    # trained_agent = train_agent(agent, episodes=5000)
    
    # trained_agent.save_hard_totals_policy("td0_hard_totals.png")
    # trained_agent.save_soft_totals_policy("td0_soft_totals.png")
    # trained_agent.save_pairs_policy("td0_pairs.png")
    
    # trained_agent.plot_convergence("td0_convergence.png", window_size=500)
    
    # expected_value = evaluate_agent(trained_agent, episodes=1000)