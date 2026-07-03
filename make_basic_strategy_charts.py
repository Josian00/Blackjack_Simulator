"""
make_basic_strategy_charts.py

Renders the known-optimum reference charts from [3] in the project's own styles:

  * Basic Strategy play charts (hard totals, soft totals, pairs) via the Agent
    policy renderers (save_hard_totals_policy / save_soft_totals_policy /
    save_pairs_policy), so they match the learned-agent policy charts exactly.
  * The Complete Point-Count betting ramp (units wagered vs. high-low index) in
    the style of the evaluation charts (evaluate_agents.py).

BasicStrategyAgent decides on the fly and keeps an empty Q-table, which the
policy renderers would draw as blank cells. We therefore first populate its
Q-table by asking the agent's *own* choose_action for every chart cell -- the
play charts are then the agent's actual policy, drawn by the existing project
code rather than a re-implementation. The betting ramp is likewise read from the
agent's own _thorp_bet, so both charts are ground truth straight from the code.

Output (results/): basic_strategy_hard_totals.png, _soft_totals.png, _pairs.png,
and complete_point_count_betting.{pdf,png}.
Requires the scientific stack (matplotlib); run with the project's Python env.

Usage:
    python make_basic_strategy_charts.py
"""

import os

import matplotlib.pyplot as plt

from BasicStrategyAgent import BasicStrategyAgent
from Entitys.Action import Action

# Actions the play renderers colour in (must match the valid_actions used inside
# the corresponding save_*_policy methods).
PLAY_ACTIONS = [Action.Hit, Action.Stand, Action.Double]
PAIR_ACTIONS = [Action.Hit, Action.Stand, Action.Double, Action.Split]
BET_ACTIONS = [Action.Bet1, Action.Bet2, Action.Bet3, Action.Bet4, Action.Bet5]

# (row label, player value, is_soft) for the pair chart -- same order/values the
# renderer expects.
PAIR_CONFIGS = [
    ("A,A", 12, True), ("10,10", 20, False), ("9,9", 18, False),
    ("8,8", 16, False), ("7,7", 14, False), ("6,6", 12, False),
    ("5,5", 10, False), ("4,4", 8, False), ("3,3", 6, False), ("2,2", 4, False),
]

# Visual style borrowed from the evaluation charts (evaluate_agents.py):
# colorblind-safe palette + clean, paper-ready axes.
EVAL_STYLE = {
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 12,
    "axes.titlesize": 13, "axes.labelsize": 12, "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
}


# ==========================================================================
# Basic Strategy play charts
# ==========================================================================
def _set(agent, state, legal_actions):
    """Store the agent's own greedy decision for `state` as a one-entry Q-row so
    the renderers pick it up."""
    agent.Q[state] = {agent.choose_action(state, legal_actions): 1.0}


def build_basic_strategy_qtable(agent):
    """Fill `agent.Q` with the Basic Strategy action for every chart cell
    (dealer upcard 2..11, count bucket 0)."""
    for dealer in range(2, 12):
        for player_val in range(8, 22):        # hard totals 8..21
            _set(agent, (player_val, dealer, False, False, 0), PLAY_ACTIONS)
        for player_val in range(13, 22):       # soft totals A,2 .. A,10
            _set(agent, (player_val, dealer, True, False, 0), PLAY_ACTIONS)
        for _label, player_val, is_soft in PAIR_CONFIGS:
            _set(agent, (player_val, dealer, is_soft, True, 0), PAIR_ACTIONS)


def save_basic_strategy_charts():
    agent = BasicStrategyAgent(player_id=1)     # use_counting=False -> clean titles
    build_basic_strategy_qtable(agent)
    agent.save_hard_totals_policy("basic_strategy_hard_totals.png")
    agent.save_soft_totals_policy("basic_strategy_soft_totals.png")
    agent.save_pairs_policy("basic_strategy_pairs.png")


# ==========================================================================
# Complete Point-Count betting ramp (evaluation-chart style)
# ==========================================================================
def save_point_count_betting_chart(filename="complete_point_count_betting"):
    """Thorp's Complete Point-Count bet ramp: units wagered as a function of the
    high-low index, read from BasicStrategyAgent._thorp_bet and drawn in the
    evaluation-chart style. This is the betting-side ground truth, the
    counterpart to the Basic Strategy play charts."""
    agent = BasicStrategyAgent(player_id=1, use_counting=True)
    counts = list(range(agent.COUNT_MIN, agent.COUNT_MAX + 1))
    bets = [int(agent._thorp_bet(c, BET_ACTIONS).name[len("Bet"):]) for c in counts]

    os.makedirs("results", exist_ok=True)
    with plt.rc_context(EVAL_STYLE):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(counts, bets, marker="o", ms=6, lw=2, color="#0072B2",
                label="Thorp Complete Point-Count")
        for c, b in zip(counts, bets):
            ax.annotate(str(b), (c, b), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9)
        ax.set_xlabel("True count (high-low index)")
        ax.set_ylabel("Units wagered")
        ax.set_title("Complete Point-Count betting ramp", fontweight="bold")
        ax.set_xticks(counts)
        ax.set_ylim(0.5, 5.7)
        ax.legend(loc="upper left")
        fig.tight_layout()
        for ext in ("pdf", "png"):   # vector for the paper + png for quick view
            fig.savefig(os.path.join("results", f"{filename}.{ext}"), bbox_inches="tight")
        plt.close(fig)
    print(f"Saved: results/{filename}.{{pdf,png}}")


def main():
    os.makedirs("results", exist_ok=True)
    save_basic_strategy_charts()
    save_point_count_betting_chart()


if __name__ == "__main__":
    main()
