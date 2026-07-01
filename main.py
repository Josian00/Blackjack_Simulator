# Import the universal loop
from Trainer import train_agent, evaluate_agent

# Import whatever agents you've built
from MonteCarloAgent import MonteCarloAgent
from QLearningAgent import QLearningAgent
from OffPolicyMonteCarloAgent import OffPolicyMonteCarloAgent
from OffPolicyBettingMonteCarloAgent import OffPolicyBettingMonteCarloAgent
from ESarsaAgent import ESarsaAgent
from SarsaAgent import SarsaAgent
from DoubleQLearningAgent import DoubleQLearningAgent
from TD0Agent import TD0Agent

if __name__ == "__main__":
    PLAYER_ID = 1

    ### MonteCarlo ###
    agent = MonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=1000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("mc_hard_totals.png")
    trained_agent.save_soft_totals_policy("mc_soft_totals.png")
    trained_agent.save_pairs_policy("mc_pairs.png")
    
    trained_agent.plot_convergence("mc_convergence.png", window_size=10000)
    trained_agent.save_betting_policy("mc_betting_policy.png")

    trained_agent.save(filename="mc_1m_expdecay_episodes.pkl")
    
    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### OffPolicyMonteCarlo ###
    agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=1000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("offmc_hard_totals.png")
    trained_agent.save_soft_totals_policy("offmc_soft_totals.png")
    trained_agent.save_pairs_policy("offmc_pairs.png")
    
    trained_agent.plot_convergence("offmc_convergence.png", window_size=500000)
    trained_agent.save_betting_policy("offmc_betting_policy.png")

    trained_agent.save(filename="offmc_1m_expdecay_episodes.pkl")
    
    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### Off-Policy Betting Monte Carlo ###
    # Learns ONLY the bet-sizing policy Q(("BET", true_count), Bet_k) while
    # playing every hand with the fixed policy learned by the on-policy MC agent
    # above. Needs use_betting=True, and use_counting=True for the bet to depend
    # on the count. epsilon_end=0.0 gives a fully-greedy tail so the per-bet
    # return averages settle.
    play_agent = MonteCarloAgent(player_id=PLAYER_ID, use_counting=False)
    play_agent.load("mc_5m_expdecay_episodes.pkl")

    bettor = OffPolicyBettingMonteCarloAgent(
        player_id=PLAYER_ID, play_policy=play_agent.Q, use_counting=True)

    bettor = train_agent(bettor, episodes=1000000, use_betting=True,
                         use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.0,
                         decay_fraction=0.8)

    bettor.save_betting_policy("bettor_betting_policy.png")
    bettor.plot_convergence("bettor_convergence.png", window_size=10000)
    bettor.save(filename="1m_betting_agent.pkl")

    evaluate_agent(bettor, episodes=100000, use_betting=True)




    ### Q-Learning ###
    agent = QLearningAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=1000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("qlearning_hard_totals.png")
    trained_agent.save_soft_totals_policy("qlearning_soft_totals.png")
    trained_agent.save_pairs_policy("qlearning_pairs.png")
    
    trained_agent.plot_convergence("qlearning_convergence.png", window_size=100000)
    trained_agent.save_betting_policy("qlearning_betting_policy.png")

    trained_agent.save(filename="qlearning_1m_episodes.pkl")
    
    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### Expected Sarsa ###
    agent = ESarsaAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=1000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("esarsa_hard_totals.png")
    trained_agent.save_soft_totals_policy("esarsa_soft_totals.png")
    trained_agent.save_pairs_policy("esarsa_pairs.png")
    
    trained_agent.plot_convergence("esarsa_convergence.png", window_size=100000)
    trained_agent.save_betting_policy("esarsa_betting_policy.png")
    
    trained_agent.save(filename="esarsa_1m_episodes.pkl")

    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### Sarsa ###
    agent = SarsaAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=1000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("sarsa_hard_totals.png")
    trained_agent.save_soft_totals_policy("sarsa_soft_totals.png")
    trained_agent.save_pairs_policy("sarsa_pairs.png")
    
    trained_agent.plot_convergence("sarsa_convergence.png", window_size=100000)
    trained_agent.save_betting_policy("sarsa_betting_policy.png")
    
    trained_agent.save(filename="sarsa_1m_episodes.pkl")

    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### Double Q-Learning ###
    agent = DoubleQLearningAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    trained_agent = train_agent(agent, episodes=1000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    trained_agent.save_hard_totals_policy("doubleq_hard_totals.png")
    trained_agent.save_soft_totals_policy("doubleq_soft_totals.png")
    trained_agent.save_pairs_policy("doubleq_pairs.png")
    
    trained_agent.plot_convergence("doubleq_convergence.png", window_size=100000)
    trained_agent.save_betting_policy("doubleq_betting_policy.png")
    
    trained_agent.save(filename="doubleq_1m_episodes.pkl")

    expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)