from Trainer import train_agent, evaluate_agent
from TableRules import TableRules
from OffPolicyMonteCarloAgent import OffPolicyMonteCarloAgent
from OffPolicyBettingMonteCarloAgent import OffPolicyBettingMonteCarloAgent

PLAYER_ID = 1
EPISODES = 100_000_000
CONV_WINDOW = 10_000_000
EVAL_EPISODES = 100_000

PLAY_POLICY_FILE = "offmc_50m_expdecay_episodes.pkl"


def experiment_1_dealer_hits_soft_17():
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Dealer hits soft 17 (H17)")
    print("=" * 70)

    rules = TableRules(dealer_hits_soft_17=True)  # 6 decks, Hi-Lo, H17

    agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    agent = train_agent(
        agent, episodes=EPISODES, rules=rules, use_betting=False,
        use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8,
    )

    agent.save_hard_totals_policy("100m_offmc_h17_hard_totals.png")
    agent.save_soft_totals_policy("100m_offmc_h17_soft_totals.png")
    agent.save_pairs_policy("100m_offmc_h17_pairs.png")
    agent.plot_convergence("100m_offmc_h17_convergence.png", window_size=CONV_WINDOW)
    agent.save(filename="100m_offmc_h17_episodes.pkl")

    evaluate_agent(agent, episodes=EVAL_EPISODES, rules=rules, use_betting=False)


def experiment_2_single_deck():
    """OffPolicyMonteCarlo play policy on a single-deck shoe (standard S17)."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Single-deck shoe (1 deck, S17)")
    print("=" * 70)

    rules = TableRules(num_decks=1)  # 1 deck, Hi-Lo, S17

    agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=True)
    agent = train_agent(
        agent, episodes=EPISODES, rules=rules, use_betting=False,
        use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8,
    )

    agent.save_hard_totals_policy("100m_offmc_1deck_hard_totals.png")
    agent.save_soft_totals_policy("100m_offmc_1deck_soft_totals.png")
    agent.save_pairs_policy("100m_offmc_1deck_pairs.png")
    agent.plot_convergence("100m_offmc_1deck_convergence.png", window_size=CONV_WINDOW)
    agent.save(filename="100m_offmc_1deck_episodes.pkl")

    evaluate_agent(agent, episodes=EVAL_EPISODES, rules=rules, use_betting=False)


def experiment_3_side_count_betting():
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Richer count (Hi-Lo + five/ace side counts) betting, S17")
    print("=" * 70)

    rules = TableRules()

    play_agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=False)
    play_agent.load(PLAY_POLICY_FILE)

    bettor = OffPolicyBettingMonteCarloAgent(
        player_id=PLAYER_ID, play_policy=play_agent.Q,
        use_counting=True, use_side_counts=True)
    bettor = train_agent(
        bettor, episodes=EPISODES, rules=rules, use_betting=True,
        use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.05, decay_fraction=0.8,
    )
    bettor.save(filename="sidecount_betting_agent.pkl")
    bettor.save_betting_policy("offmc_sidecount_betting_policy.png")
    bettor.plot_convergence("offmc_sidecount_convergence.png", window_size=CONV_WINDOW)

    evaluate_agent(bettor, episodes=EVAL_EPISODES, rules=rules, use_betting=True)


if __name__ == "__main__":
    #experiment_1_dealer_hits_soft_17()
    experiment_2_single_deck()
    #experiment_3_side_count_betting()
    print("\nAll experiments complete.")
