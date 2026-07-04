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

    # ### MonteCarlo ###
    # agent = MonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=50000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    # trained_agent.save_hard_totals_policy("mc50m_hard_totals.png")
    # trained_agent.save_soft_totals_policy("mc50m_soft_totals.png")
    # trained_agent.save_pairs_policy("mc50m_pairs.png")
    
    # trained_agent.plot_convergence("mc50m_convergence.png", window_size=10000000)
    # trained_agent.save_betting_policy("mc50m_betting_policy.png")

    # trained_agent.save(filename="mc_50m_expdecay_episodes.pkl")
    
    # expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    ### OffPolicyMonteCarlo with counting and betting ###
    agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=True)
    
    trained_agent = train_agent(agent, episodes=100000000, use_betting=True, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    trained_agent.save(filename="offmc_100m_counting_betting_expdecay_episodes.pkl")

    trained_agent.save_hard_totals_policy("offmc100m_counting_hard_betting_totals.png")
    trained_agent.save_soft_totals_policy("offmc100m_counting_betting_soft_totals.png")
    trained_agent.save_pairs_policy("offmc100m_counting_betting_pairs.png")
    trained_agent.save_betting_policy("offmc100m_counting_betting_policy.png")

    #trained_agent.plot_convergence("offmc100m_counting_betting_convergence.png", window_size=10000000)

    #expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=True)

    # ### Off-Policy Betting Monte Carlo ###
    # # Learns ONLY the bet-sizing policy Q(("BET", true_count), Bet_k) while
    # # playing every hand with the fixed policy learned by the on-policy MC agent
    # # above. Needs use_betting=True, and use_counting=True for the bet to depend
    # # on the count.
    # play_agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=False)
    # play_agent.load("offmc_50m_expdecay_episodes.pkl")

    # bettor = OffPolicyBettingMonteCarloAgent(
    #     player_id=PLAYER_ID, play_policy=play_agent.Q, use_counting=True)

    # bettor = train_agent(bettor, episodes=30000000, use_betting=True,
    #                      use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.1,
    #                      decay_fraction=0.8)

    # bettor.save_betting_policy("30m_episode_bettor_betting_policy.png")
    # bettor.plot_convergence("30mbettor_convergence.png", window_size=10000000)
    # bettor.save(filename="30m_betting_agent.pkl")

    # evaluate_agent(bettor, episodes=100000, use_betting=True)

    ### with counting

    # play_agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=True)
    # play_agent.load("offmc_50m_counting_expdecay_episodes.pkl")

    # bettor = OffPolicyBettingMonteCarloAgent(
    #     player_id=PLAYER_ID, play_policy=play_agent.Q, use_counting=True)

    # bettor = train_agent(bettor, episodes=30000000, use_betting=True,
    #                      use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.1,
    #                      decay_fraction=0.8)

    # bettor.save_betting_policy("30m_counting_episode_bettor_betting_policy.png")
    # bettor.plot_convergence("30m_counting_bettor_convergence.png", window_size=10000000)
    # bettor.save(filename="30m_counting_betting_agent.pkl")

    # evaluate_agent(bettor, episodes=100000, use_betting=True)




    # ### Q-Learning ###
    # agent = QLearningAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=50000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    # trained_agent.save_hard_totals_policy("qlearning50m_hard_totals.png")
    # trained_agent.save_soft_totals_policy("qlearning50m_soft_totals.png")
    # trained_agent.save_pairs_policy("qlearning50m_pairs.png")
    
    # trained_agent.plot_convergence("qlearning50m_convergence.png", window_size=10000000)
    # trained_agent.save_betting_policy("qlearning50m_betting_policy.png")

    # trained_agent.save(filename="qlearning_50m_episodes.pkl")
    
    # expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    # ### Expected Sarsa ###
    # agent = ESarsaAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=50000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    # trained_agent.save_hard_totals_policy("esarsa50m_hard_totals.png")
    # trained_agent.save_soft_totals_policy("esarsa50m_soft_totals.png")
    # trained_agent.save_pairs_policy("esarsa50m_pairs.png")
    
    # trained_agent.plot_convergence("esarsa50m_convergence.png", window_size=10000000)
    # trained_agent.save_betting_policy("esarsa50m_betting_policy.png")
    
    # trained_agent.save(filename="esarsa_50m_episodes.pkl")

    # expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)

    # ### Sarsa ###
    # agent = SarsaAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    
    # trained_agent = train_agent(agent, episodes=50000000, use_betting=False, use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8)
    
    # trained_agent.save_hard_totals_policy("sarsa50m_hard_totals.png")
    # trained_agent.save_soft_totals_policy("sarsa50m_soft_totals.png")
    # trained_agent.save_pairs_policy("sarsa50m_pairs.png")
    
    # trained_agent.plot_convergence("sarsa50m_convergence.png", window_size=10000000)
    # trained_agent.save_betting_policy("sarsa50m_betting_policy.png")
    
    # trained_agent.save(filename="sarsa_50m_episodes.pkl")

    # expected_value = evaluate_agent(trained_agent, episodes=100000, use_betting=False)