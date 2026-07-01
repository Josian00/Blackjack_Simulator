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

    def extract_state(self, obs):
        true_count = 0
        if self.use_counting:
            raw_count = obs.get("true_count", 0)
            true_count = max(2, min(10, raw_count))

        if obs.get("phase") == "BETTING":
            return ("BET", true_count)

        current_hand_idx = obs.get("current_hand_index", 0)
        player_data = obs["players"].get(self.player_id)
        if not player_data:
            return None

        hand = next(
            (h for h in player_data["hands"] if h["hand_index"] == current_hand_idx),
            None
        )
        if hand is None:
            return None

        player_val = hand["value"]
        is_soft = hand["is_soft"]
        can_split = hand["has_pair"]

        dealer_upcard_str = obs["dealer"]["upcard"]
        dealer_val = self._parse_card_value(dealer_upcard_str)

        return (player_val, dealer_val, is_soft, can_split, true_count)

    def _parse_card_value(self, card_str):
        if not card_str or card_str == "?":
            return 0
        name = card_str.split(" of ")[0]
        mapping = {
            "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5, "SIX": 6,
            "SEVEN": 7, "EIGHT": 8, "NINE": 9, "TEN": 10,
            "J": 10, "Q": 10, "K": 10, "A": 11
        }
        return mapping.get(name, 0)
    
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
        print(f"Saved: {"results/"+filename}")

    def _best_plot_action_char(self, state, valid_actions):
        action_chars, _, _, _ = self._get_visual_configs()
        q_data = self.Q.get(state, {})

        filtered_q = {a: q for a, q in q_data.items() if a in valid_actions}

        if not filtered_q:
            return " "

        best_action = max(filtered_q, key=filtered_q.get)
        return action_chars.get(best_action, " ")

    def save_hard_totals_policy(self, filename="policy_hard_totals.png", target_count=0):
        action_chars, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        player_range = list(range(21, 7, -1))
        valid_actions = {Action.Hit, Action.Stand, Action.Double}

        cell_text, cell_colors = [], []
        for p_val in player_range:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                if self.use_counting:
                    state = (p_val, d_val, False, False, max(2, min(10, target_count)))
                else:
                    state = (p_val, d_val, False, False, 0)

                char = self._best_plot_action_char(state, valid_actions)
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))

            cell_text.append(row_text)
            cell_colors.append(row_colors)

        title = f"Hard Totals (Count: {target_count})" if self.use_counting else "Hard Totals"
        self._draw_table(title, player_range, dealer_labels, cell_text, cell_colors, filename)

    def save_soft_totals_policy(self, filename="policy_soft_totals.png", target_count=0):
        action_chars, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        player_range = list(range(21, 12, -1))
        row_labels = [f"A,{x-11}" for x in player_range]
        valid_actions = {Action.Hit, Action.Stand, Action.Double}

        cell_text, cell_colors = [], []
        for p_val in player_range:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                if self.use_counting:
                    state = (p_val, d_val, True, False, max(2, min(10, target_count)))
                else:
                    state = (p_val, d_val, True, False, 0)

                char = self._best_plot_action_char(state, valid_actions)
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))

            cell_text.append(row_text)
            cell_colors.append(row_colors)

        title = f"Soft Totals (Count: {target_count})" if self.use_counting else "Soft Totals"
        self._draw_table(title, row_labels, dealer_labels, cell_text, cell_colors, filename)

    def save_pairs_policy(self, filename="policy_pairs.png", target_count=0):
        action_chars, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        pair_configs = [
            ("A,A", 12, True), ("10,10", 20, False), ("9,9", 18, False),
            ("8,8", 16, False), ("7,7", 14, False), ("6,6", 12, False),
            ("5,5", 10, False), ("4,4", 8, False), ("3,3", 6, False), ("2,2", 4, False)
        ]
        row_labels = [cfg[0] for cfg in pair_configs]
        valid_actions = {Action.Hit, Action.Stand, Action.Double, Action.Split}

        cell_text, cell_colors = [], []
        for label, p_val, is_soft in pair_configs:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                if self.use_counting:
                    state = (p_val, d_val, is_soft, True, max(2, min(10, target_count)))
                else:
                    state = (p_val, d_val, is_soft, True, 0)

                char = self._best_plot_action_char(state, valid_actions)
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))

            cell_text.append(row_text)
            cell_colors.append(row_colors)

        title = f"Pairs (Count: {target_count})" if self.use_counting else "Pairs"
        self._draw_table(title, row_labels, dealer_labels, cell_text, cell_colors, filename)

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
        # If counting is off, the only count the agent ever sees is 0
        true_counts = list(range(2, 10)) if self.use_counting else [0]
        bet_amounts = []

        for count in true_counts:
            state = ("BET", count) if self.use_counting else ("BET", 1)
            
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