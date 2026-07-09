"""
Agent.py

Base class shared by every tabular reinforcement-learning agent in the project
(Monte Carlo, the temporal-difference agents, off-policy MC and the betting
agent). It owns the machinery that is identical across algorithms so each
concrete agent only has to supply its own learning rule:

  * epsilon-greedy ``choose_action`` over the legal actions, including the
    Blackjack-specific handling of the ``Skip`` filler action;
  * the tabular Q-table and its ``_ensure_state_exists`` bookkeeping;
  * ``extract_state`` -- the single place that turns the environment's compact
    ``rl_observation`` into the discrete state key every agent shares (optionally
    enriched with the Hi-Lo true count, or with five/ace side counts);
  * pickling (``save`` / ``load``) plus the policy, convergence and betting-ramp
    plots used to produce the report figures.

Subclasses implement ``update`` (and usually ``end_episode``) to define how
returns are folded into ``self.Q``; everything else is inherited from here.
"""

import os
import pickle
import random

import matplotlib.pyplot as plt

from Entitys.Action import Action


class Agent:
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0, use_counting=False,
                 use_side_counts=False):
        self.player_id = player_id
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.use_counting = use_counting
        # When True the betting state also carries separate five/ace side counts
        # (the richer-count experiment); off by default so no other agent's state
        # encoding changes.
        self.use_side_counts = use_side_counts
        self.Q = {}
        self.reward_history = []

    def _ensure_state_exists(self, state, legal_actions):
        self.Q.setdefault(state, {})
        for a in legal_actions:
            self.Q[state].setdefault(a, 0.0)

    def _playable_actions(self, legal_actions):
        """Drop the ``Skip`` filler unless it is the only legal action, or this is
        an insurance decision (where declining is itself a genuine choice)."""
        actions = list(legal_actions)
        if Action.Skip in actions and len(actions) > 1 and Action.Insurance not in actions:
            actions.remove(Action.Skip)
        return actions

    def _greedy_action(self, state, actions):
        """Greedy action for ``state``, ties broken uniformly at random."""
        q = self.Q[state]
        max_q = max(q[a] for a in actions)
        best_actions = [a for a in actions if q[a] == max_q]
        return random.choice(best_actions)

    def choose_action(self, state, legal_actions):
        actions = self._playable_actions(legal_actions)
        if actions == [Action.Skip]:
            return Action.Skip

        self._ensure_state_exists(state, actions)
        if random.random() < self.epsilon:
            return random.choice(actions)
        return self._greedy_action(state, actions)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        raise NotImplementedError("You must write an update method for this specific agent!")

    def end_episode(self, final_reward):
        """Hook for episodic learning."""
        pass

    def record_reward(self, final_reward):
        """Called by the Trainer after every episode to track convergence."""
        self.reward_history.append(final_reward)

    # Counts are bucketed into this symmetric range so the state space stays
    # finite while the sign of the count is preserved. An earlier version clamped
    # to [2, 10], which collapsed every neutral/negative count and destroyed the
    # counting signal.
    COUNT_MIN, COUNT_MAX = -10, 10

    def _clamp_count(self, raw_count):
        return max(self.COUNT_MIN, min(self.COUNT_MAX, raw_count))

    def extract_state(self, obs):
        """Turn the compact ``rl_observation`` into the tabular state key:
        ``(player_value, dealer_upcard, is_soft, can_split, count_bucket)`` while
        playing, ``("BET", count_bucket[, five, ace])`` during betting, or
        ``None`` when the agent has no active hand."""
        true_count = self._clamp_count(obs.get("true_count", 0)) if self.use_counting else 0

        if obs.get("phase") == "BETTING":
            if self.use_side_counts:
                return ("BET", true_count, obs.get("five_count", 0), obs.get("ace_count", 0))
            return ("BET", true_count)

        active = obs.get("active")
        if active is None or active[0] != self.player_id:
            return None

        _player_id, player_val, is_soft, can_split = active
        dealer_val = obs.get("dealer_upcard_value", 0)
        return (player_val, dealer_val, is_soft, can_split, true_count)

    # ==========================================
    # PERSISTENCE
    # ==========================================
    def _save_payload(self, include_history=False):
        """The dict pickled by ``save``; subclasses extend it to persist any extra
        state (e.g. the betting agent's attached play policy).

        ``reward_history`` is the per-episode training curve -- typically ~99% of
        the file and never read back (evaluation and reloads discard it, and
        convergence is plotted in-memory at training time), so it is dropped by
        default to keep the pickle tiny. Pass ``include_history=True`` to keep it."""
        return {
            'Q': self.Q,
            'reward_history': self.reward_history if include_history else [],
            'use_counting': self.use_counting,
            'epsilon': self.epsilon,
            'alpha': self.alpha,
            'gamma': self.gamma,
        }

    def _load_payload(self, data):
        self.Q = data.get('Q', {})
        self.reward_history = data.get('reward_history', [])
        self.use_counting = data.get('use_counting', self.use_counting)
        self.epsilon = data.get('epsilon', self.epsilon)
        self.alpha = data.get('alpha', self.alpha)
        self.gamma = data.get('gamma', self.gamma)

    def save(self, filename="trained_agent.pkl", include_history=False):
        """Pickle the agent's memory and configuration into ``results/``. The large
        per-episode ``reward_history`` is omitted unless ``include_history=True``
        (see ``_save_payload``)."""
        filepath = os.path.join("results", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self._save_payload(include_history), f)
        print(f"[{self.__class__.__name__}] Successfully saved to {filepath}")

    def load(self, filename="trained_agent.pkl"):
        """Restore the agent from a pickle written by ``save``."""
        filepath = os.path.join("results", filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Could not find the saved agent file: {filepath}")
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self._load_payload(data)
        print(f"[{self.__class__.__name__}] Successfully loaded from {filepath}")

    # ==========================================
    # VISUALIZATION & ANALYSIS
    # ==========================================
    def _get_visual_configs(self):
        """Consistent colours and formatting across all policy charts."""
        action_chars = {
            Action.Hit: "H", Action.Stand: "S", Action.Double: "D",
            Action.Split: "P", Action.Insurance: "I", Action.Skip: "-"
        }
        color_map = {
            "S": "#FF9999", "H": "#85E085", "D": "#99CCFF",
            "P": "#FFE680", "I": "#E0E0E0", " ": "#FFFFFF"
        }
        dealer_range = list(range(2, 12))
        dealer_labels = [str(x) if x < 11 else "A" for x in dealer_range]
        return action_chars, color_map, dealer_range, dealer_labels

    def _draw_table(self, title, row_labels, col_labels, cell_text, cell_colors, filename):
        """Render a single policy table to a standalone image."""
        fig, ax = plt.subplots(figsize=(8, len(row_labels) * 0.4 + 1.5))
        ax.axis('off')
        ax.axis('tight')

        agent_name = self.__class__.__name__
        fig.suptitle(f"{agent_name}: {title}\n(H=Hit, S=Stand, D=Double, P=Split)",
                     fontsize=14, fontweight="bold", y=0.98)

        table = ax.table(cellText=cell_text, cellColours=cell_colors,
                         rowLabels=row_labels, colLabels=col_labels,
                         loc='center', cellLoc='center')

        table.scale(1, 2)
        for key, cell in table.get_celld().items():
            cell.set_edgecolor('black')
            if key[0] == 0 or key[1] == -1:
                cell.set_text_props(weight='bold')
                cell.set_facecolor('#F0F0F0')

        plt.tight_layout()
        plt.savefig("results/" + filename, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved: results/{filename}")

    def _best_plot_action_char(self, state, valid_actions):
        action_chars, _, _, _ = self._get_visual_configs()
        q_data = self.Q.get(state, {})
        filtered_q = {a: q for a, q in q_data.items() if a in valid_actions}
        if not filtered_q:
            return " "
        best_action = max(filtered_q, key=filtered_q.get)
        return action_chars.get(best_action, " ")

    def _save_policy_table(self, title_base, filename, rows, valid_actions, target_count):
        """Render a policy chart. ``rows`` is a list of
        ``(row_label, player_val, is_soft, can_split)`` describing one table row
        each; the greedy action is looked up per dealer upcard."""
        _, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        count = self._clamp_count(target_count) if self.use_counting else 0

        cell_text, cell_colors = [], []
        for _label, p_val, is_soft, can_split in rows:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, is_soft, can_split, count)
                char = self._best_plot_action_char(state, valid_actions)
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)

        title = f"{title_base} (Count: {target_count})" if self.use_counting else title_base
        row_labels = [row[0] for row in rows]
        self._draw_table(title, row_labels, dealer_labels, cell_text, cell_colors, filename)

    def save_hard_totals_policy(self, filename="policy_hard_totals.png", target_count=0):
        rows = [(p_val, p_val, False, False) for p_val in range(21, 7, -1)]
        self._save_policy_table("Hard Totals", filename, rows,
                                {Action.Hit, Action.Stand, Action.Double}, target_count)

    def save_soft_totals_policy(self, filename="policy_soft_totals.png", target_count=0):
        rows = [(f"A,{p_val-11}", p_val, True, False) for p_val in range(21, 12, -1)]
        self._save_policy_table("Soft Totals", filename, rows,
                                {Action.Hit, Action.Stand, Action.Double}, target_count)

    def save_pairs_policy(self, filename="policy_pairs.png", target_count=0):
        pair_configs = [
            ("A,A", 12, True), ("10,10", 20, False), ("9,9", 18, False),
            ("8,8", 16, False), ("7,7", 14, False), ("6,6", 12, False),
            ("5,5", 10, False), ("4,4", 8, False), ("3,3", 6, False), ("2,2", 4, False)
        ]
        rows = [(label, p_val, is_soft, True) for label, p_val, is_soft in pair_configs]
        self._save_policy_table("Pairs", filename, rows,
                                {Action.Hit, Action.Stand, Action.Double, Action.Split}, target_count)

    def plot_convergence(self, filename="convergence.png", window_size=1000):
        """Plot the moving average of per-episode reward to visualise learning."""
        if len(self.reward_history) < window_size:
            print(f"Not enough data to plot convergence with window {window_size}.")
            return

        moving_avg = []
        window_sum = sum(self.reward_history[:window_size])
        moving_avg.append(window_sum / window_size)
        for i in range(window_size, len(self.reward_history)):
            window_sum += self.reward_history[i] - self.reward_history[i - window_size]
            moving_avg.append(window_sum / window_size)

        plt.figure(figsize=(10, 5))
        plt.plot(range(window_size, len(self.reward_history) + 1), moving_avg, color='b', alpha=0.8)

        agent_name = self.__class__.__name__
        plt.title(f"{agent_name} Convergence\n(Moving Average Window: {window_size})",
                  fontsize=14, fontweight="bold")
        plt.xlabel("Episodes")
        plt.ylabel("Average Net Profit")
        plt.grid(True, linestyle="--", alpha=0.6)

        plt.tight_layout()
        plt.savefig("results/" + filename, dpi=300)
        plt.close()
        print(f"Saved: {filename}")

    def save_betting_policy(self, filename="policy_betting.png"):
        """Bar chart of the greedy bet size: a ramp across counts when counting is
        enabled, otherwise the single flat bet the agent ever sees at count 0."""
        true_counts = list(range(self.COUNT_MIN, self.COUNT_MAX + 1)) if self.use_counting else [0]
        bet_amounts = []

        for count in true_counts:
            # With side counts the betting state is 4-D; chart the ramp at the
            # neutral (0, 0) five/ace slice so it stays comparable to the plain
            # count-only bettor.
            state = ("BET", count, 0, 0) if self.use_side_counts else ("BET", count)

            if state in self.Q and self.Q[state]:
                best_action = max(self.Q[state], key=self.Q[state].get)
                try:
                    bet_val = int(best_action.name.replace("Bet", "")) if "Bet" in best_action.name else 0
                except ValueError:
                    bet_val = 0
                bet_amounts.append(bet_val)
            else:
                bet_amounts.append(0)

        plt.figure(figsize=(10, 6))
        bars = plt.bar(true_counts, bet_amounts, color='#99CCFF', edgecolor='black', zorder=3)

        agent_name = self.__class__.__name__
        title_suffix = "vs True Count" if self.use_counting else "(Flat Betting)"
        plt.title(f"{agent_name}: Optimal Bet Size {title_suffix}", fontsize=14, fontweight="bold")

        plt.xlabel("True Count" if self.use_counting else "Default State", fontsize=12)
        plt.ylabel("Bet Amount (Units)", fontsize=12)
        plt.xticks(true_counts)
        plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

        for bar in bars:
            height = bar.get_height()
            if height > 0:
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                         f'{int(height)}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig("results/" + filename, dpi=300)
        plt.close()
        print(f"Saved: results/{filename}")
