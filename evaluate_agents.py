"""
evaluate_agents.py

Compares multiple trained Monte Carlo Blackjack agents (saved as .pkl files)
across metrics that matter for blackjack strategy evaluation:

- Expected Value (house edge / player edge) per hand
- Standard deviation & standard error of returns (variance/risk)
- Win / Loss / Push rates
- Blackjack (natural) rate
- Bust rate
- Average bet size (if betting/counting enabled)
- Risk of Ruin estimate for a given bankroll
- Bankroll timeline simulation (starting at 5000 units, can go negative)
- Convergence stability (reward trend over training history)

Usage:
    python evaluate_agents.py

Configure the AGENTS list below with (label, AgentClass, pkl_filename, use_betting, use_counting).
Set pkl_filename to None for deterministic agents that don't need a saved Q-table
(e.g. BasicStrategyAgent).
"""

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from MonteCarloAgent import MonteCarloAgent
from OffPolicyMonteCarloAgent import OffPolicyMonteCarloAgent
from BasicStrategyAgent import BasicStrategyAgent
from AgentSession import AgentSession
from Entitys.Action import Action

# ------------------------------------------------------------------
# 1. CONFIGURE THE AGENT VARIANTS YOU WANT TO COMPARE
# ------------------------------------------------------------------
AGENTS = [
    # (label,                AgentClass,               pkl filename,                use_betting, use_counting)
    ("On-Policy MC",         MonteCarloAgent,           "mc_5m_expdecay_episodes.pkl",        False, False),
    #("On-Policy MC + Count", MonteCarloAgent,           "mc_agent_counting.pkl",     False, True),
    ("Off-Policy MC",        OffPolicyMonteCarloAgent,  "offmc_5m_expdecay_episodes.pkl",     False, False),
    #("Off-Policy MC + Bet",  OffPolicyMonteCarloAgent,  "off_policy_agent_bet.pkl",  True,  True),
    ("Basic_Strategy",       BasicStrategyAgent,        None,                        False, False),
]

EVAL_EPISODES = 500_000
BANKROLL_UNITS = 100          # starting bankroll for risk-of-ruin estimate
RUIN_SIMULATIONS = 2_000      # bootstrap resamples of episode returns for ruin estimate
RUIN_HORIZON = 5_000          # hands simulated per bootstrap path
STARTING_BANKROLL = 500      # starting bankroll for the bankroll timeline chart


def evaluate_agent_detailed(agent, episodes=EVAL_EPISODES, use_betting=False):
    """
    Runs an evaluation loop (greedy policy, epsilon/alpha=0) and collects
    every metric needed for the comparison, including the raw per-episode
    net-reward series (needed for variance / risk-of-ruin / bankroll calculations).
    """
    original_epsilon, original_alpha = agent.epsilon, agent.alpha
    agent.epsilon, agent.alpha = 0.0, 0.0

    session = AgentSession([agent.player_id], use_betting=use_betting)

    episode_returns = []
    wins = losses = draws = blackjacks = busts = 0
    bets = []
    action_counts = {}

    for _ in range(episodes):
        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)

        player_busted_this_ep = False

        while not terminated:
            legal_actions = session.get_legal_actions()
            if session.env.current_player_id == agent.player_id:
                action = agent.choose_action(state, legal_actions)
                action_counts[action] = action_counts.get(action, 0) + 1
            else:
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]

            obs, _, terminated, _, info = session.step(action)
            state = agent.extract_state(obs)

            player_state = obs.get("players", {}).get(agent.player_id)
            if player_state:
                for hand in player_state["hands"]:
                    if hand["busted"]:
                        player_busted_this_ep = True

        final_rewards_list = info.get("agent_rewards", {}).get(agent.player_id, [0.0])
        episode_total = sum(final_rewards_list)
        episode_returns.append(episode_total)

        if episode_total > 0:
            wins += 1
        elif episode_total < 0:
            losses += 1
        else:
            draws += 1

        player_state = obs.get("players", {}).get(agent.player_id)
        if player_state:
            for hand in player_state["hands"]:
                if hand["blackjack"]:
                    blackjacks += 1
                bets.append(hand["bet"])

        if player_busted_this_ep:
            busts += 1

    agent.epsilon, agent.alpha = original_epsilon, original_alpha

    episode_returns = np.array(episode_returns, dtype=float)
    n = len(episode_returns)
    mean_ev = episode_returns.mean()
    std_dev = episode_returns.std(ddof=1)
    sem = std_dev / math.sqrt(n)
    decisive = wins + losses

    return {
        "episode_returns": episode_returns,
        "n_episodes": n,
        "expected_value": mean_ev,
        "house_edge_pct": -mean_ev / (np.mean(bets) if bets else 1.0) * 100,
        "std_dev": std_dev,
        "sem": sem,
        "win_rate_pct": wins / n * 100,
        "loss_rate_pct": losses / n * 100,
        "push_rate_pct": draws / n * 100,
        "win_rate_decisive_pct": (wins / decisive * 100) if decisive else 0.0,
        "blackjack_rate_pct": blackjacks / n * 100,
        "bust_rate_pct": busts / n * 100,
        "avg_bet": np.mean(bets) if bets else 1.0,
        "action_counts": action_counts,
    }


def estimate_risk_of_ruin(episode_returns, bankroll=BANKROLL_UNITS,
                           horizon=RUIN_HORIZON, sims=RUIN_SIMULATIONS):
    """
    Bootstrap-resamples the observed per-episode return distribution to
    simulate bankroll trajectories and estimate probability of ruin
    (bankroll hitting <= 0) within `horizon` hands.
    """
    rng = np.random.default_rng(42)
    ruin_count = 0
    for _ in range(sims):
        draws = rng.choice(episode_returns, size=horizon, replace=True)
        path = bankroll + np.cumsum(draws)
        if np.any(path <= 0):
            ruin_count += 1
    return ruin_count / sims * 100


def convergence_stability(agent, window=5000):
    """
    Measures how stable the trained agent's rewards were near the end of
    training: compares the moving-average reward of the last window vs.
    the second-to-last window. Small delta => converged.
    """
    hist = np.array(agent.reward_history, dtype=float)
    if len(hist) < 2 * window:
        return np.nan
    last = hist[-window:].mean()
    prev = hist[-2*window:-window].mean()
    return abs(last - prev)


def compute_bankroll_timeline(episode_returns, starting_bankroll=STARTING_BANKROLL):
    """
    Walks through the actual sequence of episode returns (in the order they
    were played) and returns the cumulative bankroll over time, starting at
    `starting_bankroll`. Allowed to go negative to visualize ruin.
    """
    return starting_bankroll + np.cumsum(episode_returns)


def plot_bankroll_timelines(bankroll_series: dict, filename="output/agent_bankroll_timeline.png"):
    """
    bankroll_series: dict of {label: np.array(bankroll_over_time)}
    Plots one line per agent showing bankroll evolution over the evaluation
    episodes, starting at STARTING_BANKROLL and allowed to dip below zero.
    This is a separate, standalone chart from the 4-panel summary chart.
    """
    plt.figure(figsize=(12, 6))

    for label, series in bankroll_series.items():
        plt.plot(range(1, len(series) + 1), series, label=label, linewidth=1.2)

    plt.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.7, label="Ruin (0 units)")
    plt.axhline(STARTING_BANKROLL, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    plt.title(f"Bankroll Timeline (Starting Bankroll: {STARTING_BANKROLL} units)",
              fontsize=14, fontweight="bold")
    plt.xlabel("Hand Number")
    plt.ylabel("Bankroll (units)")
    plt.legend(loc="best")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


def main():
    results = []
    action_dist_rows = []
    bankroll_series = {}

    for label, AgentClass, pkl_file, use_betting, use_counting in AGENTS:
        print(f"\n=== Loading & evaluating: {label} ===")
        agent = AgentClass(player_id=1, use_counting=use_counting)

        if pkl_file is not None:
            agent.load(pkl_file)
        else:
            print(f"[{label}] Deterministic agent — skipping load(), no Q-table needed.")

        metrics = evaluate_agent_detailed(agent, episodes=EVAL_EPISODES, use_betting=use_betting)
        ror = estimate_risk_of_ruin(metrics["episode_returns"])
        bankroll_timeline = compute_bankroll_timeline(metrics["episode_returns"])
        stability = convergence_stability(agent)

        bankroll_series[label] = bankroll_timeline

        total_actions = sum(metrics["action_counts"].values()) or 1
        for action, count in metrics["action_counts"].items():
            action_dist_rows.append({
                "Agent": label,
                "Action": action.name,
                "Pct": count / total_actions * 100
            })

        results.append({
            "Agent": label,
            "Episodes": metrics["n_episodes"],
            "EV_per_hand": round(metrics["expected_value"], 4),
            "House_Edge_%": round(metrics["house_edge_pct"], 3),
            "Std_Dev": round(metrics["std_dev"], 4),
            "SEM": round(metrics["sem"], 5),
            "Win_%": round(metrics["win_rate_pct"], 2),
            "Loss_%": round(metrics["loss_rate_pct"], 2),
            "Push_%": round(metrics["push_rate_pct"], 2),
            "Win_%_Decisive": round(metrics["win_rate_decisive_pct"], 2),
            "Blackjack_%": round(metrics["blackjack_rate_pct"], 2),
            "Bust_%": round(metrics["bust_rate_pct"], 2),
            "Avg_Bet": round(metrics["avg_bet"], 2),
            f"RiskOfRuin_%_{BANKROLL_UNITS}u": round(ror, 2),
            "Convergence_Delta": round(stability, 5) if not np.isnan(stability) else "N/A",
        })

    df = pd.DataFrame(results)
    df.to_csv("output/agent_comparison.csv", index=False)
    print("\nSaved: output/agent_comparison.csv")
    print(df.to_string(index=False))

    action_df = pd.DataFrame(action_dist_rows)
    action_df.to_csv("output/agent_action_distribution.csv", index=False)

    # ---------------- Summary Charts (4-panel) ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].bar(df["Agent"], df["EV_per_hand"], color="#5DA5DA")
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title("Expected Value per Hand")
    axes[0, 0].tick_params(axis='x', rotation=20)

    axes[0, 1].bar(df["Agent"], df["Win_%_Decisive"], color="#60BD68")
    axes[0, 1].set_title("Win Rate (Decisive Hands, %)")
    axes[0, 1].tick_params(axis='x', rotation=20)

    axes[1, 0].bar(df["Agent"], df["Std_Dev"], color="#F17CB0")
    axes[1, 0].set_title("Std Dev of Returns (Variance/Risk)")
    axes[1, 0].tick_params(axis='x', rotation=20)

    axes[1, 1].bar(df["Agent"], df[f"RiskOfRuin_%_{BANKROLL_UNITS}u"], color="#FAA43A")
    axes[1, 1].set_title(f"Risk of Ruin (%) @ {BANKROLL_UNITS}u bankroll, {RUIN_HORIZON} hands")
    axes[1, 1].tick_params(axis='x', rotation=20)

    plt.tight_layout()
    plt.savefig("output/agent_comparison_charts.png", dpi=200)
    plt.close()
    print("Saved: output/agent_comparison_charts.png")

    # ---------------- Bankroll Timeline Chart (separate) ----------------
    plot_bankroll_timelines(bankroll_series)


if __name__ == "__main__":
    main()