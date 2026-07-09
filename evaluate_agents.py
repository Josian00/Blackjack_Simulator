"""
evaluate_agents.py

Publication-oriented evaluation of the Blackjack agents. Three headline pieces,
all designed to be paper-ready (vector output, uncertainty everywhere):

  (a) Common-Random-Numbers (CRN) paired evaluation -> an EV table with 95%
      confidence intervals and a paired significance test against a baseline
      (Basic Strategy). Every agent is played on the *same* seeded shoes, so the
      comparison is paired and the variance collapses.

  (b) Learning curves with variance bands. Each learning agent is trained from
      several seeds; at checkpoints its greedy policy is evaluated (again with
      CRN), and the mean +/- std across seeds is shaded. This is the canonical
      "return vs. training episodes" figure and shows sample efficiency.

  (c) Basic-strategy deviation heatmaps. Each agent's greedy policy is compared
      cell by cell against the known-optimal Basic Strategy chart; only the
      disagreements are highlighted, and a single "% agreement" score is
      reported per agent.

The old four-panel bar chart is gone (single scalars with no uncertainty are not
publishable); the bankroll timeline and risk-of-ruin estimate are kept.

Usage:
    python evaluate_agents.py
"""

import os
import gc
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

try:  # exact paired p-values if SciPy is present; otherwise a normal approx.
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover
    _scipy_stats = None

from Trainer import train_agent
from MonteCarloAgent import MonteCarloAgent
from OffPolicyMonteCarloAgent import OffPolicyMonteCarloAgent
from OffPolicyBettingMonteCarloAgent import OffPolicyBettingMonteCarloAgent
from BasicStrategyAgent import BasicStrategyAgent
from SarsaAgent import SarsaAgent
from ESarsaAgent import ESarsaAgent
from QLearningAgent import QLearningAgent
from DoubleQLearningAgent import DoubleQLearningAgent
from AgentSession import AgentSession
from TableRules import TableRules
from Entitys.Action import Action


# ==========================================================================
# CONFIG
# ==========================================================================
@dataclass
class AgentSpec:
    label: str
    factory: Callable[[], object]          # builds a fresh, untrained agent
    pkl: Optional[str] = None              # saved Q-table for the eval/heatmaps
    use_betting: bool = False
    use_counting: bool = False
    baseline: bool = False                 # reference row: skip agreement/delta/LC
    rules: object = None                   # table rules the agent was trained under
    train_kwargs: dict = field(default_factory=dict)


PLAYER_ID = 1
_DECAY = dict(use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.05, decay_fraction=0.8)

# Playing-policy agents, evaluated on identical shoes (CRN). Betting agents are
# NOT here -- paired CRN reshuffles every hand, which erases the running count;
# they are evaluated separately in run_betting_comparison() on a continuous shoe.
# Basic Strategy is the single paired-test baseline. The H17 and 1-deck agents
# live under different table rules, so they carry their own `rules` (and are
# marked baseline=True to skip the rule-confounded agreement/delta-vs-Basic).
AGENTS = [
    AgentSpec("Basic Strategy", lambda: BasicStrategyAgent(player_id=PLAYER_ID),
              pkl=None, baseline=True),
    AgentSpec("MC", lambda: MonteCarloAgent(player_id=PLAYER_ID, epsilon=1.0),
              pkl="mc_50m_expdecay_episodes.pkl", train_kwargs=_DECAY),
    AgentSpec("Off-MC", lambda: OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1.0),
              pkl="offmc_50m_expdecay_episodes.pkl", train_kwargs=_DECAY),
    AgentSpec("Sarsa", lambda: SarsaAgent(player_id=PLAYER_ID, epsilon=1.0),
              pkl="sarsa_50m_episodes.pkl", train_kwargs=_DECAY),
    AgentSpec("Q-Learning", lambda: QLearningAgent(player_id=PLAYER_ID, epsilon=1.0),
              pkl="qlearning_50m_episodes.pkl", train_kwargs=_DECAY),
    AgentSpec("E-Sarsa", lambda: ESarsaAgent(player_id=PLAYER_ID, epsilon=1.0),
              pkl="esarsa_50m_episodes.pkl", train_kwargs=_DECAY),
    AgentSpec("Off-MC + counting", lambda: OffPolicyMonteCarloAgent(player_id=PLAYER_ID, epsilon=1.0),
              pkl="offmc_50m_counting_expdecay_episodes.pkl", use_counting=True, train_kwargs=_DECAY),
    AgentSpec("Off-MC H17", lambda: OffPolicyMonteCarloAgent(player_id=PLAYER_ID),
              pkl="100m_offmc_h17_episodes.pkl", baseline=True,
              rules=TableRules(dealer_hits_soft_17=True)),
    AgentSpec("Off-MC 1-Deck", lambda: OffPolicyMonteCarloAgent(player_id=PLAYER_ID),
              pkl="100m_offmc_1deck_episodes.pkl", baseline=True, use_counting=True,
              rules=TableRules(num_decks=1)),
]

# Evaluation (final-performance table + figures)
EVAL_EPISODES = 1000_000
EVAL_SEED = 676869
N_BOOTSTRAP = 5_000

# Learning curves
LC_TOTAL_EPISODES = 1_000_000
LC_CHECKPOINT_EVERY = 100_00
LC_EVAL_EPISODES = 500_000
LC_SEEDS = [67, 68, 69]

# Risk / bankroll
BANKROLL_UNITS = 100
RUIN_HORIZON = 5_000
RUIN_SIMULATIONS = 2_000
STARTING_BANKROLL = 100

# Betting comparison: Thorp's Complete Point-Count bet ramp vs. the learned
# betting agent (and a flat-betting control). These run on a *continuous* shoe
# so the running count persists across rounds (a fresh shoe per hand would
# erase the count). Any agent whose pkl is missing is skipped with a warning.
BETTING_EPISODES = 1000_000
BETTING_SEED = 676869
BETTING_AGENTS = [
    AgentSpec("Basic + Thorp bet",
              lambda: BasicStrategyAgent(player_id=PLAYER_ID, use_counting=True),
              pkl=None, use_betting=True, use_counting=True),
    AgentSpec("Basic + flat bet",
              lambda: BasicStrategyAgent(player_id=PLAYER_ID, use_counting=False),
              pkl=None, use_betting=True, use_counting=False),
    # Learned Hi-Lo bettors (integer count, clamped to [-10, 10]). Any whose pkl
    # isn't present is skipped with a warning, so copying them over from the
    # other machine is all that's needed to include them.
    AgentSpec("Off-MC + learned bet",
              lambda: OffPolicyBettingMonteCarloAgent(player_id=PLAYER_ID, use_counting=True),
              pkl="30m_betting_agent.pkl", use_betting=True, use_counting=True),
    AgentSpec("Counting Off-MC + learned bet",
              lambda: OffPolicyBettingMonteCarloAgent(player_id=PLAYER_ID, use_counting=True),
              pkl="30m_counting_betting_agent.pkl", use_betting=True, use_counting=True),
    AgentSpec("Off-MC + learned count and bet",
              lambda: OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=True),
              pkl="offmc_100m_counting_betting_expdecay_episodes.pkl", use_betting=True, use_counting=True),
    AgentSpec("Off-MC + sidecount and bet",
              lambda: OffPolicyBettingMonteCarloAgent(player_id=PLAYER_ID, use_counting=True),
              pkl="sidecount_betting_agent.pkl", use_betting=True, use_counting=True),
]

OUTPUT_DIR = "evaluationtest3"

# Colorblind-safe palette (Wong 2011) + clean, paper-ish styling.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 12,
    "axes.titlesize": 13, "axes.labelsize": 12, "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
    "figure.autolayout": False,
})


def _save_fig(fig, name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):  # pdf = vector for the paper, png for quick view
        path = os.path.join(OUTPUT_DIR, f"{name}.{ext}")
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {os.path.join(OUTPUT_DIR, name)}.{{pdf,png}}")


# ==========================================================================
# CORE: Common-Random-Numbers evaluation
# ==========================================================================
def evaluate_returns(agent, episodes, base_seed, use_betting=False, paired=True, rules=None):
    """
    Greedily play `episodes` rounds and return the per-episode net return series.

    paired=True  -> Common Random Numbers: episode i is dealt from a *fresh shoe
                    shuffled with seed base_seed+i*, identical for every agent, so
                    all agents face the same initial hands (paired comparison,
                    huge variance reduction). Appropriate for comparing playing
                    strategy. Note: a fresh shoe per hand means the count is reset,
                    so this is NOT suitable for counting/betting agents.
    paired=False -> a single seeded, *continuous* shoe (needed for counting/betting
                    agents, where the running count must persist across rounds).
    """
    orig_eps, orig_alpha = agent.epsilon, agent.alpha
    agent.epsilon, agent.alpha = 0.0, 0.0

    session = AgentSession([agent.player_id], use_betting=use_betting, rules=rules)
    returns = np.empty(episodes, dtype=float)
    wagered = np.empty(episodes, dtype=float)

    if not paired:
        random.seed(base_seed)

    for i in range(episodes):
        if paired:
            random.seed(base_seed + i)
            session.env.game_state.needs_shuffle = True  # force a deterministic fresh shoe

        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)

        while not terminated:
            legal = session.get_legal_actions()
            if session.env.current_player_id == agent.player_id:
                action = agent.choose_action(state, legal)
            else:
                action = Action.Skip if Action.Skip in legal else legal[0]
            obs, _, terminated, _, info = session.step(action)
            state = agent.extract_state(obs)

        hand_rewards = info.get("agent_rewards", {}).get(agent.player_id, [0.0])
        returns[i] = float(sum(hand_rewards))
        hands = [h for h in session.env.game_state.player_hands if h.player_id == agent.player_id]
        wagered[i] = sum(h.bet for h in hands) if hands else 1.0

    agent.epsilon, agent.alpha = orig_eps, orig_alpha
    return returns, wagered


# ==========================================================================
# STATISTICS
# ==========================================================================
def mean_ci(x, alpha=0.05):
    """Mean and a (1-alpha) confidence interval for the mean (t-based)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = x.mean()
    sem = x.std(ddof=1) / math.sqrt(n)
    crit = _scipy_stats.t.ppf(1 - alpha / 2, n - 1) if _scipy_stats else 1.959964
    half = crit * sem
    return mean, mean - half, mean + half, sem


def paired_delta(agent_returns, baseline_returns, alpha=0.05):
    """Paired difference (agent - baseline) with CI and a paired significance
    test. Requires the two series to be aligned (same CRN seeds)."""
    d = np.asarray(agent_returns) - np.asarray(baseline_returns)
    mean, lo, hi, sem = mean_ci(d, alpha)
    if _scipy_stats is not None:
        t_stat, p_val = _scipy_stats.ttest_rel(agent_returns, baseline_returns)
    else:  # large-N normal approximation
        t_stat = mean / sem if sem > 0 else 0.0
        p_val = 2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2))))
    return dict(mean=mean, lo=lo, hi=hi, t=float(t_stat), p=float(p_val))


def bootstrap_ruin(returns, bankroll=BANKROLL_UNITS, horizon=RUIN_HORIZON,
                   sims=RUIN_SIMULATIONS, seed=7):
    """Bootstrap the observed per-episode returns to estimate P(ruin) within
    `horizon` hands starting from `bankroll` units."""
    rng = np.random.default_rng(seed)
    ruin = 0
    for _ in range(sims):
        path = bankroll + np.cumsum(rng.choice(returns, size=horizon, replace=True))
        ruin += bool(np.any(path <= 0))
    return ruin / sims * 100


# ==========================================================================
# (c) POLICY vs BASIC STRATEGY  (agreement score + deviation heatmaps)
# ==========================================================================
_PAIR_CONFIGS = [
    ("A,A", 12, True), ("T,T", 20, False), ("9,9", 18, False), ("8,8", 16, False),
    ("7,7", 14, False), ("6,6", 12, False), ("5,5", 10, False), ("4,4", 8, False),
    ("3,3", 6, False), ("2,2", 4, False),
]
_DEALERS = list(range(2, 12))            # 2..10, 11 = Ace
_DEALER_LABELS = [str(d) if d < 11 else "A" for d in _DEALERS]
_CHAR = {Action.Hit: "H", Action.Stand: "S", Action.Double: "D", Action.Split: "P"}


def _grid_rows(kind):
    if kind == "hard":
        rows = [(str(p), p, False, False) for p in range(20, 7, -1)]
        return rows, {Action.Hit, Action.Stand, Action.Double}
    if kind == "soft":
        rows = [(f"A,{p - 11}", p, True, False) for p in range(20, 12, -1)]
        return rows, {Action.Hit, Action.Stand, Action.Double}
    rows = [(lbl, p, soft, True) for lbl, p, soft in _PAIR_CONFIGS]
    return rows, {Action.Hit, Action.Stand, Action.Double, Action.Split}


def _agent_action(agent, state, valid):
    q = agent.Q.get(state)
    if not q:  # allow reuse of count-agnostic policies for counting agents
        q = agent.Q.get(state[:-1] + (0,)) if state[-1] != 0 else None
    if not q:
        return None
    legal = {a: v for a, v in q.items() if a in valid}
    if not legal:
        return None
    best = max(legal.values())
    return min((a for a, v in legal.items() if v == best), key=lambda a: a.value)


def _optimal_action(basic, p_val, dealer, is_soft, is_pair):
    """What BasicStrategyAgent would play for this cell (its choose_action logic)."""
    if is_pair:
        a = basic._pair_decision(p_val, dealer, is_soft)
        if a == Action.Split:
            return Action.Split
    return basic._soft_decision(p_val, dealer) if is_soft else basic._hard_decision(p_val, dealer)


def policy_agreement(agent, basic, target_count=0):
    """Fraction of visited cells where the agent matches Basic Strategy."""
    match = visited = 0
    for kind in ("hard", "soft", "pairs"):
        rows, valid = _grid_rows(kind)
        for _lbl, p_val, is_soft, is_pair in rows:
            for d in _DEALERS:
                a = _agent_action(agent, (p_val, d, is_soft, is_pair, target_count), valid)
                if a is None:
                    continue
                visited += 1
                if a == _optimal_action(basic, p_val, d, is_soft, is_pair):
                    match += 1
    return (match / visited if visited else float("nan")), visited


def plot_deviation_heatmaps(specs_agents, filename="agent_policy_deviation", target_count=0,
                            ncols=2, cell_fontsize=11):
    """Each agent is shown as its own hard/soft/pairs block (green = matches Basic
    Strategy, red = deviation agent->optimal, grey/· = never visited). The agents
    are laid out in an `ncols`-wide grid (default 2) instead of one long row, so
    the figure fits a paper page; `cell_fontsize` sizes the in-cell action text."""
    basic = BasicStrategyAgent(player_id=PLAYER_ID)
    kinds = ["hard", "soft", "pairs"]
    kind_rows = {"hard": 13, "soft": 8, "pairs": 10}          # panel heights
    cat_label = {"hard": "Hard", "soft": "Soft", "pairs": "Pairs"}
    cmap = ListedColormap(["#CDEAD4", "#F4A79B", "#E0E0E0"])  # match / deviate / unvisited

    n = len(specs_agents)
    n_arows = math.ceil(n / ncols)                            # rows of agent-blocks
    height_ratios = [kind_rows[k] for _ in range(n_arows) for k in kinds]

    fig, axes = plt.subplots(
        3 * n_arows, ncols,
        figsize=(6.2 * ncols, 0.2 * sum(height_ratios) + 1.1 * n_arows),
        gridspec_kw={"height_ratios": height_ratios}, squeeze=False,
    )

    used = set()
    for idx, (label, agent) in enumerate(specs_agents):
        arow, acol = divmod(idx, ncols)
        agree, _ = policy_agreement(agent, basic, target_count)
        for k, kind in enumerate(kinds):
            grow = arow * 3 + k
            ax = axes[grow][acol]
            used.add((grow, acol))
            rows, valid = _grid_rows(kind)
            codes = np.zeros((len(rows), len(_DEALERS)))
            for r, (_lbl, p_val, is_soft, is_pair) in enumerate(rows):
                for c, d in enumerate(_DEALERS):
                    a = _agent_action(agent, (p_val, d, is_soft, is_pair, target_count), valid)
                    opt = _optimal_action(basic, p_val, d, is_soft, is_pair)
                    if a is None:
                        codes[r, c] = 2
                        txt, color = "·", "#888888"
                    elif a == opt:
                        codes[r, c] = 0
                        txt, color = _CHAR[a], "#33691E"
                    else:
                        codes[r, c] = 1
                        txt, color = f"{_CHAR[a]}→{_CHAR[opt]}", "#B71C1C"
                    ax.text(c, r, txt, ha="center", va="center", fontsize=cell_fontsize,
                            color=color, fontweight="bold" if codes[r, c] == 1 else "normal")

            ax.imshow(codes, cmap=cmap, vmin=0, vmax=2, aspect="auto")
            ax.set_xticks(range(len(_DEALERS)), _DEALER_LABELS, fontsize=9)
            ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
            ax.grid(False)
            ax.set_ylabel(cat_label[kind], fontsize=11)
            if k == 0:
                ax.set_title(f"{label} — {agree:.0%} match to Basic",
                             fontsize=14, fontweight="bold")
            if k == len(kinds) - 1:
                ax.set_xlabel("Dealer upcard", fontsize=10)

    # Blank any leftover cells (e.g. an odd number of agents leaves one column empty).
    for gr in range(3 * n_arows):
        for gc in range(ncols):
            if (gr, gc) not in used:
                axes[gr][gc].axis("off")

    fig.suptitle("Learned policy vs. Basic Strategy   (green = match, red = deviation A→optimal, · = unvisited)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    _save_fig(fig, filename)


def _agents_lookup(label):
    """(pkl, use_counting) for an AGENTS entry, so the rule-variation charts
    stay in sync with the AGENTS list (single source of truth for filenames)."""
    s = next((a for a in AGENTS if a.label == label), None)
    return (s.pkl, s.use_counting) if s else (None, False)


# Rule-variation play agents whose policy deviations we visualise, as
# (label, pkl, use_counting). Filenames are pulled from AGENTS so that updating
# the model there (e.g. to the 100M H17/1-Deck pkls) is reflected here too. The
# standard-rules Off-MC agent is the first entry and doubles as the reference.
RULE_VARIATION_AGENTS = [
    ("Standard Off-MC (ref)", *_agents_lookup("Off-MC")),
    ("Off-MC H17",            *_agents_lookup("Off-MC H17")),
    ("Off-MC 1-Deck",         *_agents_lookup("Off-MC 1-Deck")),
]


def plot_rule_variation_deviations(agents=RULE_VARIATION_AGENTS,
                                   filename="rule_variation_deviation"):
    """Deviation-from-Basic-Strategy heatmaps (identical style to
    plot_deviation_heatmaps) for the rule-variation agents, with the standard
    Off-MC agent as a reference block so the rule-induced policy changes stand
    out against the baseline learning noise."""
    specs_agents = []
    for label, pkl, use_counting in agents:
        if not os.path.exists(os.path.join("results", pkl)):
            print(f"[skip] {label}: results/{pkl} not found.")
            continue
        agent = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=use_counting)
        agent.load(pkl)
        agent.reward_history = []          # free the large training curve
        gc.collect()
        specs_agents.append((label, agent))
    if specs_agents:
        plot_deviation_heatmaps(specs_agents, filename=filename)


def _reference_action(reference, state, valid):
    """Greedy action of the diff reference: computed on the fly for Basic
    Strategy (which keeps no Q-table), or read from the Q-table of a learned
    agent."""
    if isinstance(reference, BasicStrategyAgent):
        p_val, dealer, is_soft, is_pair, _ = state
        return _optimal_action(reference, p_val, dealer, is_soft, is_pair)
    return _agent_action(reference, state, valid)


def plot_policy_diff(rule_specs, reference, ref_label="reference", target_count=0,
                     ncols=2, cell_fontsize=11, filename="rule_policy_diff"):
    """For each (label, rule_agent) in `rule_specs`, highlight only the cells
    where the rule agent's greedy play differs from `reference` (Basic Strategy
    or a learned agent), labelled reference->rule. Against Basic Strategy the red
    cells are the rule agent's departures from the known S17 optimum (rule effect
    plus that agent's own learning noise, with no reference noise); against a
    learned agent the shared learning noise instead cancels. Same style as the
    deviation chart."""
    kinds = ["hard", "soft", "pairs"]
    kind_rows = {"hard": 13, "soft": 8, "pairs": 10}
    cat_label = {"hard": "Hard", "soft": "Soft", "pairs": "Pairs"}
    cmap = ListedColormap(["#CDEAD4", "#F4A79B", "#E0E0E0"])  # same / changed / unvisited

    n = len(rule_specs)
    n_arows = math.ceil(n / ncols)
    height_ratios = [kind_rows[k] for _ in range(n_arows) for k in kinds]
    fig, axes = plt.subplots(
        3 * n_arows, ncols,
        figsize=(6.2 * ncols, 0.2 * sum(height_ratios) + 1.1 * n_arows),
        gridspec_kw={"height_ratios": height_ratios}, squeeze=False,
    )

    used = set()
    for idx, (label, agent) in enumerate(rule_specs):
        arow, acol = divmod(idx, ncols)
        changed = compared = 0
        for k, kind in enumerate(kinds):
            grow = arow * 3 + k
            ax = axes[grow][acol]
            used.add((grow, acol))
            rows, valid = _grid_rows(kind)
            codes = np.zeros((len(rows), len(_DEALERS)))
            for r, (_lbl, p_val, is_soft, is_pair) in enumerate(rows):
                for c, d in enumerate(_DEALERS):
                    st = (p_val, d, is_soft, is_pair, target_count)
                    a = _agent_action(agent, st, valid)
                    ref = _reference_action(reference, st, valid)
                    if a is None or ref is None:
                        codes[r, c] = 2
                        txt, color = "·", "#888888"
                    elif a == ref:
                        codes[r, c] = 0
                        txt, color = _CHAR[a], "#33691E"
                        compared += 1
                    else:
                        codes[r, c] = 1
                        txt, color = f"{_CHAR[ref]}→{_CHAR[a]}", "#B71C1C"
                        changed += 1
                        compared += 1
                    ax.text(c, r, txt, ha="center", va="center", fontsize=cell_fontsize,
                            color=color, fontweight="bold" if codes[r, c] == 1 else "normal")
            ax.imshow(codes, cmap=cmap, vmin=0, vmax=2, aspect="auto")
            ax.set_xticks(range(len(_DEALERS)), _DEALER_LABELS, fontsize=9)
            ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
            ax.grid(False)
            ax.set_ylabel(cat_label[kind], fontsize=11)
            if k == len(kinds) - 1:
                ax.set_xlabel("Dealer upcard", fontsize=10)
        frac = changed / compared if compared else 0.0
        axes[arow * 3][acol].set_title(
            f"{label}: {changed} cells changed ({frac:.0%})",
            fontsize=14, fontweight="bold")

    for gr in range(3 * n_arows):
        for gc in range(ncols):
            if (gr, gc) not in used:
                axes[gr][gc].axis("off")

    fig.suptitle(f"Rule-induced policy changes vs. the {ref_label} agent   "
                 f"(green = same, red = changed {ref_label}→rule, · = unvisited)",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    _save_fig(fig, filename)


def plot_rule_variation_policy_diff(filename="rule_variation_policy_diff"):
    """Diff each rule-variation agent's play against Basic Strategy, so the red
    cells are its departures from the known S17 optimum -- the rule's effect
    (there is no 100M standard agent to diff against, and Basic Strategy is
    noise-free). Rule filenames come from RULE_VARIATION_AGENTS (i.e. AGENTS)."""
    def _load(pkl, use_counting):
        if pkl is None or not os.path.exists(os.path.join("results", pkl)):
            print(f"[skip] results/{pkl} not found.")
            return None
        a = OffPolicyMonteCarloAgent(player_id=PLAYER_ID, use_counting=use_counting)
        a.load(pkl)
        a.reward_history = []
        gc.collect()
        return a

    reference = BasicStrategyAgent(player_id=PLAYER_ID)          # noise-free S17 optimum
    rule_specs = []
    for label, pkl, use_counting in RULE_VARIATION_AGENTS[1:]:   # H17, 1-Deck
        agent = _load(pkl, use_counting)
        if agent is not None:
            rule_specs.append((label, agent))
    if rule_specs:
        plot_policy_diff(rule_specs, reference, ref_label="Basic Strategy", filename=filename)


# ==========================================================================
# (a) EV TABLE with CIs + forest plot
# ==========================================================================
def build_results_table(records):
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUTPUT_DIR, "agent_comparison.csv"), index=False, encoding="utf-8")
    # LaTeX table for direct inclusion in the paper.
    with open(os.path.join(OUTPUT_DIR, "agent_comparison.tex"), "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, float_format="%.4f"))
    print(f"Saved: {os.path.join(OUTPUT_DIR, 'agent_comparison')}.{{csv,tex}}")
    return df


def plot_ev_forest(records, betting_labels=frozenset(), filename="agent_ev_forest"):
    """Dot-and-95%-CI plot of EV/hand. Play agents (evaluated with Common Random
    Numbers) and betting agents (evaluated on a continuous shoe) are coloured
    differently because they use different evaluation protocols."""
    labels = [r["Agent"] for r in records]
    ev = [r["EV/hand"] for r in records]
    lo = [r["EV_CI_low"] for r in records]
    hi = [r["EV_CI_high"] for r in records]
    y = np.arange(len(labels))[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(labels) + 1.8))
    for yi, lab, xi, l, h in zip(y, labels, ev, lo, hi):
        color = PALETTE[1] if lab in betting_labels else PALETTE[0]
        ax.errorbar([xi], [yi], xerr=[[xi - l], [h - xi]], fmt="o", color=color,
                    capsize=5, markersize=8, lw=2)
        ax.annotate(f"{xi:+.4f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.axvline(0, color="black", lw=0.8, ls="--", alpha=0.7)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Expected value per hand (units), $\\pm$95% CI")
    ax.set_title("Expected value per hand", fontweight="bold")
    if betting_labels:
        from matplotlib.lines import Line2D
        ax.legend(handles=[
            Line2D([0], [0], marker="o", color=PALETTE[0], lw=0, label="Play (common random numbers)"),
            Line2D([0], [0], marker="o", color=PALETTE[1], lw=0, label="Betting (continuous shoe)"),
        ], loc="best", fontsize=9)
    _save_fig(fig, filename)


def plot_return_distribution(returns_by_label, filename="agent_return_distribution"):
    """Empirical CDF of per-hand net returns -- shows push mass, blackjack spike
    and the fat double/split tails that a single 'std' bar hides."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (label, r) in enumerate(returns_by_label.items()):
        xs = np.sort(r)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.plot(xs, ys, label=label, color=PALETTE[i % len(PALETTE)], lw=2)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("Net return per hand (units)")
    ax.set_ylabel("Cumulative probability")
    ax.set_title("Distribution of per-hand returns (ECDF)", fontweight="bold")
    ax.legend(loc="lower right")
    _save_fig(fig, filename)


# ==========================================================================
# (b) LEARNING CURVES with variance bands
# ==========================================================================
def _learning_curve_one_seed(spec, train_seed):
    """Train one agent from scratch; return (episodes, ev_at_each_checkpoint)."""
    random.seed(train_seed)
    agent = spec.factory()
    paired = not (spec.use_counting or spec.use_betting)
    checkpoints = []

    def on_checkpoint(ag, ep):
        rng_state = random.getstate()                 # keep training trajectory intact
        r, _ = evaluate_returns(ag, LC_EVAL_EPISODES, EVAL_SEED,
                                use_betting=spec.use_betting, paired=paired, rules=spec.rules)
        random.setstate(rng_state)
        checkpoints.append((ep, r.mean()))

    train_agent(agent, episodes=LC_TOTAL_EPISODES, use_betting=spec.use_betting,
                rules=spec.rules, on_checkpoint=on_checkpoint,
                checkpoint_every=LC_CHECKPOINT_EVERY, **spec.train_kwargs)
    eps, evs = zip(*checkpoints)
    return np.array(eps), np.array(evs)


def compute_learning_curves(specs):
    curves = {}
    for spec in specs:
        if spec.baseline or not spec.train_kwargs:
            continue  # non-learning agents are drawn as a flat reference line
        print(f"\n[learning curve] {spec.label}: {len(LC_SEEDS)} seeds x "
              f"{LC_TOTAL_EPISODES:,} episodes")
        per_seed = [_learning_curve_one_seed(spec, s) for s in LC_SEEDS]
        eps = per_seed[0][0]
        evs = np.vstack([c[1] for c in per_seed])
        curves[spec.label] = (eps, evs.mean(axis=0), evs.std(axis=0))
    return curves


def plot_learning_curves(curves, baseline_ev=None, filename="agent_learning_curves"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (label, (eps, mean, std)) in enumerate(curves.items()):
        color = PALETTE[i % len(PALETTE)]
        ax.plot(eps, mean, label=label, color=color, lw=2)
        ax.fill_between(eps, mean - std, mean + std, color=color, alpha=0.2)
    if baseline_ev is not None:
        ax.axhline(baseline_ev, color="black", ls="--", lw=1.2,
                   label=f"Basic Strategy ({baseline_ev:+.4f})")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Greedy EV per hand (units)")
    ax.set_title(f"Learning curves (mean ± std over {len(LC_SEEDS)} seeds)", fontweight="bold")
    ax.legend(loc="lower right")
    _save_fig(fig, filename)


# ==========================================================================
# Bankroll timeline (kept from the original)
# ==========================================================================
def plot_bankroll_timelines(bankroll_series, filename="agent_bankroll_timeline"):
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (label, series) in enumerate(bankroll_series.items()):
        ax.plot(range(1, len(series) + 1), series, label=label,
                color=PALETTE[i % len(PALETTE)], lw=1.2)
    ax.axhline(0, color="red", ls="--", lw=1, alpha=0.7, label="Ruin (0 units)")
    ax.axhline(STARTING_BANKROLL, color="gray", ls=":", lw=1, alpha=0.5)
    ax.set_title(f"Bankroll timeline (start = {STARTING_BANKROLL} units)", fontweight="bold")
    ax.set_xlabel("Hand number")
    ax.set_ylabel("Bankroll (units)")
    ax.legend(loc="best")
    _save_fig(fig, filename)


# ==========================================================================
# BETTING COMPARISON: Thorp's ramp vs. the learned bettor
# ==========================================================================
def evaluate_betting(agent, episodes, seed, rules=None):
    """Continuous-shoe evaluation (the running count must persist across rounds).
    Returns per-episode net return and total wagered, plus the true count seen at
    the bet and the number of units actually wagered there (for the bet ramp)."""
    orig_eps, orig_alpha = agent.epsilon, agent.alpha
    agent.epsilon, agent.alpha = 0.0, 0.0

    session = AgentSession([agent.player_id], use_betting=True, rules=rules)
    returns = np.empty(episodes)
    wagered = np.empty(episodes)
    counts = np.full(episodes, np.nan)
    bets = np.full(episodes, np.nan)

    random.seed(seed)
    for i in range(episodes):
        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)

        while not terminated:
            legal = session.get_legal_actions()
            if session.env.current_player_id == agent.player_id:
                action = agent.choose_action(state, legal)
            else:
                action = Action.Skip if Action.Skip in legal else legal[0]

            # Record the bet against the *true* count (even for the flat agent,
            # which ignores it) so every ramp shares one x-axis.
            if session.env.phase.name == "BETTING" and action.name.startswith("Bet"):
                counts[i] = agent._clamp_count(session.env.game_state.true_count)
                bets[i] = int(action.name[3:])

            obs, _, terminated, _, info = session.step(action)
            state = agent.extract_state(obs)

        hand_rewards = info.get("agent_rewards", {}).get(agent.player_id, [0.0])
        returns[i] = float(sum(hand_rewards))
        hands = [h for h in session.env.game_state.player_hands if h.player_id == agent.player_id]
        wagered[i] = sum(h.bet for h in hands) if hands else 1.0

    agent.epsilon, agent.alpha = orig_eps, orig_alpha
    return returns, wagered, counts, bets


def plot_bet_ramp(ramps, filename="agent_bet_ramp"):
    """Mean units wagered vs. true count for each agent, over Thorp's textbook
    ramp (clamp(round(index/2), 1, 5)) drawn as a reference."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    xs = np.arange(-10, 11)
    ax.plot(xs, np.clip(np.round(xs / 2), 1, 5), color="black", ls="--", lw=1.5,
            label="Thorp textbook ramp", zorder=1)
    for i, (label, (c, mean_bet)) in enumerate(ramps.items()):
        ax.plot(c, mean_bet, marker="o", ms=4, color=PALETTE[i % len(PALETTE)],
                label=label, zorder=2)
    ax.set_xlabel("True count (high-low index) at the bet")
    ax.set_ylabel("Mean units wagered")
    ax.set_title("Betting ramp: learned vs. Thorp's Complete Point-Count", fontweight="bold")
    ax.set_ylim(0.5, 5.5)
    ax.legend(loc="upper left")
    _save_fig(fig, filename)


def run_betting_comparison(specs=BETTING_AGENTS, episodes=BETTING_EPISODES, seed=BETTING_SEED):
    print(f"\n{'='*60}\nBETTING COMPARISON ({episodes:,} continuous-shoe hands)\n{'='*60}")
    records, ramps, bankrolls = [], {}, {}

    for spec in specs:
        agent = spec.factory()
        agent.epsilon, agent.alpha = 0.0, 0.0
        if spec.pkl is not None:
            try:
                agent.load(spec.pkl)
                agent.reward_history = []   # drop the huge training curve; unused here
                gc.collect()
            except FileNotFoundError:
                print(f"[skip] {spec.label}: '{spec.pkl}' not found "
                      f"(train & save the betting agent first).")
                continue

        print(f"=== {spec.label} ===")
        r, w, counts, bets = evaluate_betting(agent, episodes, seed, rules=spec.rules)

        mean, lo, hi, _ = mean_ci(r)
        valid = ~np.isnan(counts)
        ramp = pd.DataFrame({"c": counts[valid].astype(int), "b": bets[valid]}).groupby("c")["b"]
        ramps[spec.label] = (ramp.mean().index.values, ramp.mean().values)
        bankrolls[spec.label] = STARTING_BANKROLL + np.cumsum(r)
        records.append({
            "Agent": spec.label,
            "EV/hand": round(mean, 4),
            "EV_CI_low": round(lo, 4),
            "EV_CI_high": round(hi, 4),
            "EV_CI": f"[{lo:+.4f}, {hi:+.4f}]",
            "Avg_bet": round(w.mean(), 3),
            "EV/unit_%": round(mean / w.mean() * 100, 3),   # advantage per unit wagered
            "SD/hand": round(r.std(ddof=1), 3),
            "RoR_%": round(bootstrap_ruin(r), 1),
        })

    if not records:
        return records
    df = pd.DataFrame(records).drop(columns=["EV_CI_low", "EV_CI_high"])
    df.to_csv(os.path.join(OUTPUT_DIR, "betting_comparison.csv"), index=False, encoding="utf-8")
    print("\n" + df.to_string(index=False))
    print("Saved: " + os.path.join(OUTPUT_DIR, "betting_comparison.csv"))

    plot_bet_ramp(ramps)
    plot_bankroll_timelines(bankrolls, filename="betting_bankroll_timeline")
    return records


# ==========================================================================
# MAIN
# ==========================================================================
def load_agent(spec):
    agent = spec.factory()
    agent.epsilon, agent.alpha = 0.0, 0.0
    if spec.pkl is not None:
        agent.load(spec.pkl)
        # The pickled reward_history is the per-episode training curve (~99% of
        # the file, hundreds of MB) and is never used for evaluation. Drop it
        # immediately so several loaded agents don't exhaust RAM.
        agent.reward_history = []
        gc.collect()
    else:
        print(f"[{spec.label}] deterministic / no saved Q-table needed.")
    return agent


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    basic = BasicStrategyAgent(player_id=PLAYER_ID)
    # The paired significance test is against Basic Strategy specifically -- pick
    # it by name rather than "first baseline", which used to grab the H17 agent.
    baseline_spec = next(s for s in AGENTS if s.label == "Basic Strategy")

    # Skip agents whose saved Q-table isn't present so a not-yet-trained agent
    # doesn't kill the whole run.
    specs = []
    for s in AGENTS:
        if s.pkl is not None and not os.path.exists(os.path.join("results", s.pkl)):
            print(f"[skip] {s.label}: results/{s.pkl} not found.")
            continue
        specs.append(s)

    # ---- evaluate every agent on the SAME shoes (CRN) ----
    agents, returns_by_label = [], {}
    for spec in specs:
        print(f"\n=== Evaluating {spec.label} ({EVAL_EPISODES:,} paired hands) ===")
        agent = load_agent(spec)
        agents.append((spec, agent))
        paired = not (spec.use_counting or spec.use_betting)
        r, w = evaluate_returns(agent, EVAL_EPISODES, EVAL_SEED,
                                use_betting=spec.use_betting, paired=paired, rules=spec.rules)
        returns_by_label[spec.label] = r
        spec._returns, spec._wagered = r, w

    baseline_returns = returns_by_label[baseline_spec.label]

    # ---- (a) table with CIs + paired test vs baseline ----
    records = []
    for spec, agent in agents:
        r, w = spec._returns, spec._wagered
        mean, lo, hi, sem = mean_ci(r)
        sd = r.std(ddof=1)
        agree, _ = policy_agreement(agent, basic) if not spec.baseline else (1.0, 0)
        delta = (None if spec.baseline
                 else paired_delta(r, baseline_returns))
        records.append({
            "Agent": spec.label,
            "N": len(r),
            "EV/hand": round(mean, 4),
            "EV_CI_low": round(lo, 4),
            "EV_CI_high": round(hi, 4),
            "House_Edge_%": round(-mean / w.mean() * 100, 3),
            "SD": round(sd, 3),
            "N0_hands": (round((sd / mean) ** 2) if mean > 0 else "n/a"),
            "RoR_%": round(bootstrap_ruin(r), 1),
            "Agreement_%": (round(agree * 100, 1) if not spec.baseline else 100.0),
            "Delta_vs_Basic": ("ref" if delta is None else round(delta["mean"], 4)),
            "Delta_CI": ("ref" if delta is None
                         else f"[{delta['lo']:+.4f}, {delta['hi']:+.4f}]"),
            "p_value": ("ref" if delta is None else f"{delta['p']:.2e}"),
        })
    df = build_results_table(records)
    print("\n" + df.to_string(index=False))

    # ---- betting: Thorp's ramp vs. the learned bettor (continuous shoe) ----
    # Run first so its EV/CI can be folded into the combined forest below.
    betting_records = run_betting_comparison() or []

    # ---- figures ----
    plot_ev_forest(records + betting_records,
                   betting_labels={r["Agent"] for r in betting_records})
    
    plot_return_distribution(returns_by_label)
    plot_deviation_heatmaps([(spec.label, agent) for spec, agent in agents
                             if not spec.baseline])

    # Rule-variation policy figures (H17 / 1-Deck, from the 100M pkls via AGENTS):
    #   - deviation vs Basic Strategy, with the standard agent as a noise reference
    #   - agent-vs-standard diff, which isolates the cells the rule actually moved
    plot_rule_variation_deviations()
    plot_rule_variation_policy_diff()

    bankroll_series = {spec.label: STARTING_BANKROLL + np.cumsum(spec._returns)
                       for spec, _ in agents}
    plot_bankroll_timelines(bankroll_series)

    # ---- (b) learning curves ----
    #curves = compute_learning_curves(AGENTS)
    #if curves:
    #    plot_learning_curves(curves, baseline_ev=returns_by_label[baseline_spec.label].mean())

    #plot_ev_forest(records, filename="agent_ev_forest_no_betting")


if __name__ == "__main__":
    main()
