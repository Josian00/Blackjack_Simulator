"""
Rule-variation experiments, run back-to-back from a single entry point.

Each experiment reuses the framework's off-policy Monte Carlo machinery and
changes exactly one table rule via a ``TableRules`` config that is threaded down
to the shoe and the dealer:

  1. Dealer HITS soft 17 (H17)      - learns a PLAY policy. 6 decks, S17 -> H17.
  2. Single-deck shoe (1 deck, S17) - learns a PLAY policy. Standard S17, Hi-Lo.
  3. Richer count (Wong Halves)     - learns a BETTING policy on top of the
                                      already-trained standard play policy.
                                      Standard S17, 6 decks.

Experiments 1 and 2 produce basic-strategy charts (hard/soft/pairs) that can be
compared against the standard-rules OffPolicyMonteCarlo baseline
(offmc50m_*.png / offmc_50m_expdecay_episodes.pkl).

Experiment 3 keeps the standard play policy fixed and only re-learns bet size as
a function of the *Wong Halves* true count, so its betting chart
(offmc_wonghalves_betting_policy.png) can be compared directly against the
existing Hi-Lo betting agent (50m_episode_bettor_betting_policy.png). This is the
one that answers "does a richer, fractional count change the betting policy?".
"""

from Trainer import train_agent, evaluate_agent
from TableRules import TableRules
from OffPolicyMonteCarloAgent import OffPolicyMonteCarloAgent
from OffPolicyBettingMonteCarloAgent import OffPolicyBettingMonteCarloAgent

# Tunables (kept identical to the existing 50M baselines; drop EPISODES to a few
# hundred thousand for a quick end-to-end smoke run).
PLAYER_ID = 1
EPISODES = 100_000_000
CONV_WINDOW = 10_000_000
EVAL_EPISODES = 100_000

# Standard-rules play policy reused by experiment 3's betting agent. Trained
# without counting, so its states are count-agnostic and can be paired with any
# counting system. Produced by the existing main.py OffPolicyMonteCarlo run.
PLAY_POLICY_FILE = "offmc_50m_expdecay_episodes.pkl"


def experiment_1_dealer_hits_soft_17():
    """OffPolicyMonteCarlo play policy against a dealer that hits soft 17."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Dealer hits soft 17 (H17)")
    print("=" * 70)

    rules = TableRules(dealer_hits_soft_17=True)  # 6 decks, Hi-Lo, H17

    agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1, use_counting=False)
    agent = train_agent(
        agent, episodes=EPISODES, rules=rules, use_betting=False,
        use_epsilon_decay=True, epsilon_start=1, epsilon_end=0.05, decay_fraction=0.8,
    )

    agent.save_hard_totals_policy("offmc_h17_hard_totals.png")
    agent.save_soft_totals_policy("offmc_h17_soft_totals.png")
    agent.save_pairs_policy("offmc_h17_pairs.png")
    agent.plot_convergence("offmc_h17_convergence.png", window_size=CONV_WINDOW)
    agent.save(filename="offmc_h17_episodes.pkl")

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

    agent.save_hard_totals_policy("offmc_1deck_hard_totals.png")
    agent.save_soft_totals_policy("offmc_1deck_soft_totals.png")
    agent.save_pairs_policy("offmc_1deck_pairs.png")
    agent.plot_convergence("offmc_1deck_convergence.png", window_size=CONV_WINDOW)
    agent.save(filename="offmc_1deck_episodes.pkl")

    evaluate_agent(agent, episodes=EVAL_EPISODES, rules=rules, use_betting=False)


def experiment_3_wong_halves_betting():
    """Betting policy learned against a richer (Wong Halves) count.

    Keeps the standard play policy fixed and only learns Q(("BET", true_count),
    Bet_k). Compare its betting chart with the existing Hi-Lo bettor's to see
    whether the fractional count changes how money moves with the count.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Richer count (Wong Halves) betting policy, S17")
    print("=" * 70)

    rules = TableRules(count_system="wong-halves")  # 6 decks, S17, Wong Halves

    # Fixed, count-agnostic play policy (same one the Hi-Lo bettor in main.py
    # uses), so only the counting system differs between the two betting agents.
    play_agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=False)
    play_agent.load(PLAY_POLICY_FILE)

    bettor = OffPolicyBettingMonteCarloAgent(
        player_id=PLAYER_ID, play_policy=play_agent.Q, use_counting=True)
    bettor = train_agent(
        bettor, episodes=EPISODES, rules=rules, use_betting=True,
        use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.05, decay_fraction=0.8,
    )
    bettor.save(filename="wonghalves_betting_agent.pkl")
    bettor.save_betting_policy("offmc_wonghalves_betting_policy.png")
    bettor.plot_convergence("offmc_wonghalves_convergence.png", window_size=CONV_WINDOW)
    

    evaluate_agent(bettor, episodes=EVAL_EPISODES, rules=rules, use_betting=True)


if __name__ == "__main__":
    #experiment_1_dealer_hits_soft_17()
    #experiment_2_single_deck()
    experiment_3_wong_halves_betting()
    print("\nAll experiments complete.")
