import random
import matplotlib.pyplot as plt
from Entitys.Action import Action
import pickle
import os

class Agent:
    """
    A template class for Reinforcement Learning agents.
    Handles the shared logic, memory, convergence tracking, and visualization.
    """
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0, use_counting=False):
        self.player_id = player_id
        self.epsilon = epsilon
        self.alpha = alpha      
        self.gamma = gamma      
        self.use_counting = use_counting
        self.Q = {}             
        self.reward_history = []  # Tracks every episode's reward for convergence graphs

    def _ensure_state_exists(self, state, legal_actions):
        if state not in self.Q:
            self.Q[state] = {}
        for a in legal_actions:
            if a not in self.Q[state]:
                self.Q[state][a] = 0.0

    def choose_action(self, state, legal_actions):
        actions = list(legal_actions)

        if len(actions) == 1 and actions[0] == Action.Skip:
            return Action.Skip

        if Action.Skip in actions and len(actions) > 1 and Action.Insurance not in actions:
            actions.remove(Action.Skip)

        self._ensure_state_exists(state, actions)

        if random.random() < self.epsilon:
            return random.choice(actions)

        max_q = max(self.Q[state][a] for a in actions)
        best_actions = [a for a in actions if self.Q[state][a] == max_q]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        raise NotImplementedError("You must write an update method for this specific agent!")

    def end_episode(self, final_reward):
        """Hook for episodic learning."""
        pass
        
    def record_reward(self, final_reward):
        """Called by the Trainer at the end of every episode to track convergence."""
        self.reward_history.append(final_reward)

    # Card counts are bucketed into this symmetric range so that (a) the state
    # space stays finite and (b) the sign of the count is preserved -- an
    # earlier version clamped to [2, 10], which collapsed every neutral and
    # negative count to 2 and destroyed the counting signal.
    COUNT_MIN, COUNT_MAX = -10, 10

    def _clamp_count(self, raw_count):
        return max(self.COUNT_MIN, min(self.COUNT_MAX, raw_count))

    def extract_state(self, obs):
        """Build the tabular state key from the compact rl_observation.
        (player_value, dealer_upcard_value, is_soft, can_split, count_bucket),
        or ("BET", count_bucket) in the betting phase, or None when the agent
        has no active hand."""
        true_count = self._clamp_count(obs.get("true_count", 0)) if self.use_counting else 0

        if obs.get("phase") == "BETTING":
            # Betting has a tiny state space, so it keeps the full decimal count
            # -- this is where a finer/fractional count can actually register.
            return ("BET", true_count)

        active = obs.get("active")
        if active is None or active[0] != self.player_id:
            return None

        _player_id, player_val, is_soft, can_split = active
        dealer_val = obs.get("dealer_upcard_value", 0)
        # The play policy uses coarse integer count buckets so its state space
        # (and its basic-strategy charts, which are drawn at count 0) stay
        # manageable; only the bet reacts to the decimal count.
        return (player_val, dealer_val, is_soft, can_split, round(true_count))
    
    ### save and load an agent 

    def save(self, filename="trained_agent.pkl"):
        """Saves the agent's memory and configuration to a file."""
        filepath = os.path.join("results", filename)
        
        # Ensure the results directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Package everything the agent needs to remember
        data = {
            'Q': self.Q,
            'reward_history': self.reward_history,
            'use_counting': self.use_counting,
            'epsilon': self.epsilon,
            'alpha': self.alpha,
            'gamma': self.gamma
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
            
        print(f"[{self.__class__.__name__}] Successfully saved to {filepath}")

    def load(self, filename="trained_agent.pkl"):
        """Loads the agent's memory and configuration from a file."""
        filepath = os.path.join("results", filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Could not find the saved agent file: {filepath}")
            
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            
        # Restore the agent's brain and settings
        self.Q = data.get('Q', {})
        self.reward_history = data.get('reward_history', [])
        self.use_counting = data.get('use_counting', self.use_counting)
        self.epsilon = data.get('epsilon', self.epsilon)
        self.alpha = data.get('alpha', self.alpha)
        self.gamma = data.get('gamma', self.gamma)
        
        print(f"[{self.__class__.__name__}] Successfully loaded from {filepath}")

    # ==========================================
    # VISUALIZATION & ANALYSIS METHODS
    # ==========================================

    def _get_visual_configs(self):
        """Helper to return consistent colors and formatting across all charts."""
        action_chars = {
            Action.Hit: "H", Action.Stand: "S", Action.Double: "D", 
            Action.Split: "P", Action.Insurance: "I", Action.Skip: "-"
        }
        color_map = {
            "S": "#FF9999", # Soft Red
            "H": "#85E085", # Soft Green
            "D": "#99CCFF", # Light Blue
            "P": "#FFE680", # Yellow
            "I": "#E0E0E0", # Gray
            " ": "#FFFFFF"  # White (Unvisited)
        }
        dealer_range = list(range(2, 12))
        dealer_labels = [str(x) if x < 11 else "A" for x in dealer_range]
        return action_chars, color_map, dealer_range, dealer_labels

    def _draw_table(self, title, row_labels, col_labels, cell_text, cell_colors, filename):
        """Generates a high-quality standalone image for a single table."""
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
            if key[0] == 0 or key[1] == -1: # Header rows/cols
                cell.set_text_props(weight='bold')
                cell.set_facecolor('#F0F0F0')

        plt.tight_layout()
        plt.savefig("results/"+filename, dpi=300, bbox_inches="tight")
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
        """Plots the moving average of rewards over time to visualize learning progress."""
        if len(self.reward_history) < window_size:
            print(f"Not enough data to plot convergence with window {window_size}.")
            return

        moving_avg = []
        window_sum = sum(self.reward_history[:window_size])
        moving_avg.append(window_sum / window_size)

        for i in range(window_size, len(self.reward_history)):
            window_sum = window_sum - self.reward_history[i - window_size] + self.reward_history[i]
            moving_avg.append(window_sum / window_size)

        plt.figure(figsize=(10, 5))
        plt.plot(range(window_size, len(self.reward_history) + 1), moving_avg, color='b', alpha=0.8)
        
        agent_name = self.__class__.__name__
        plt.title(f"{agent_name} Convergence\n(Moving Average Window: {window_size})", fontsize=14, fontweight="bold")
        plt.xlabel("Episodes")
        plt.ylabel("Average Net Profit")
        plt.grid(True, linestyle="--", alpha=0.6)
        
        plt.tight_layout()
        plt.savefig("results/"+filename, dpi=300)
        plt.close()
        print(f"Saved: {filename}")

    def save_betting_policy(self, filename="policy_betting.png"):
        """
        Creates a bar chart showing the optimal bet. 
        Shows a range of counts if counting is enabled, otherwise a single bar.
        """
        # Read the count buckets straight from the Q-table so this works whether
        # the count is integer- or decimal-valued. If counting is off, the only
        # count the agent ever sees is 0.
        if self.use_counting:
            true_counts = sorted(
                s[1] for s in self.Q
                if isinstance(s, tuple) and len(s) == 2 and s[0] == "BET"
            )
        else:
            true_counts = [0]

        if not true_counts:
            print(f"No betting states to plot for {filename}.")
            return

        bet_amounts = []
        for count in true_counts:
            q = self.Q.get(("BET", count), {})
            if q:
                best_action = max(q, key=q.get)
                try:
                    bet_val = int(best_action.name.replace("Bet", "")) if "Bet" in best_action.name else 0
                except ValueError:
                    bet_val = 0
                bet_amounts.append(bet_val)
            else:
                bet_amounts.append(0)

        # Bar width from the tightest gap so dense decimal buckets don't overlap.
        gaps = [b - a for a, b in zip(true_counts, true_counts[1:]) if b > a]
        width = (min(gaps) * 0.9) if gaps else 0.8

        plt.figure(figsize=(10, 6))
        bars = plt.bar(true_counts, bet_amounts, width=width,
                       color='#99CCFF', edgecolor='black', zorder=3)

        agent_name = self.__class__.__name__
        title_suffix = "vs True Count" if self.use_counting else "(Flat Betting)"
        plt.title(f"{agent_name}: Optimal Bet Size {title_suffix}", fontsize=14, fontweight="bold")

        plt.xlabel("True Count" if self.use_counting else "Default State", fontsize=12)
        plt.ylabel("Bet Amount (Units)", fontsize=12)
        # Integer ticks even when the counts themselves are decimal.
        plt.xticks(range(int(min(true_counts)) - 1, int(max(true_counts)) + 2))
        plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

        # Per-bar value labels are only legible for a handful of bars.
        if len(true_counts) <= 25:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                             f'{int(height)}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig("results/" + filename, dpi=300)
        plt.close()
        print(f"Saved: results/{filename}")