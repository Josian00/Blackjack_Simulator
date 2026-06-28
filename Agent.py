import random
import matplotlib.pyplot as plt
from Entitys.Action import Action

class Agent:
    """
    A template class for Reinforcement Learning agents.
    Handles the shared logic, memory, convergence tracking, and visualization.
    """
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0):
        self.player_id = player_id
        self.epsilon = epsilon
        self.alpha = alpha      
        self.gamma = gamma      
        
        self.Q = {}             
        self.reward_history = []  # Tracks every episode's reward for convergence graphs

    def _ensure_state_exists(self, state, legal_actions):
        if state not in self.Q:
            self.Q[state] = {}
        for a in legal_actions:
            if a not in self.Q[state]:
                self.Q[state][a] = 0.0

    def choose_action(self, state, legal_actions):
        if len(legal_actions) == 1 and legal_actions[0] == Action.Skip:
            return Action.Skip

        if Action.Skip in legal_actions and len(legal_actions) > 1:
            legal_actions.remove(Action.Skip)

        self._ensure_state_exists(state, legal_actions)

        if random.random() < self.epsilon:
            return random.choice(legal_actions)

        max_q = max(self.Q[state][a] for a in legal_actions)
        best_actions = [a for a in legal_actions if self.Q[state][a] == max_q]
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
        current_hand_idx = obs["current_hand_index"]
        player_data = obs["players"].get(self.player_id)
        
        if not player_data or current_hand_idx >= len(player_data["hands"]):
            return None
            
        hand = player_data["hands"][current_hand_idx]
        player_val = hand["value"]
        is_soft = hand["is_soft"]
        can_split = hand["has_pair"]
        
        dealer_upcard_str = obs["dealer"]["upcard"]
        dealer_val = self._parse_card_value(dealer_upcard_str)
        
        return (player_val, dealer_val, is_soft, can_split)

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

    def save_hard_totals_policy(self, filename="policy_hard_totals.png"):
        action_chars, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        player_range = list(range(21, 7, -1))
        
        cell_text, cell_colors = [], []
        for p_val in player_range:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, False, False)
                if state in self.Q and self.Q[state]:
                    char = action_chars.get(max(self.Q[state], key=self.Q[state].get), " ")
                else:
                    char = " "
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)
            
        self._draw_table("Hard Totals", player_range, dealer_labels, cell_text, cell_colors, filename)

    def save_soft_totals_policy(self, filename="policy_soft_totals.png"):
        action_chars, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        player_range = list(range(21, 12, -1))
        row_labels = [f"A,{x-11}" for x in player_range]
        
        cell_text, cell_colors = [], []
        for p_val in player_range:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, True, False)
                if state in self.Q and self.Q[state]:
                    char = action_chars.get(max(self.Q[state], key=self.Q[state].get), " ")
                else:
                    char = " "
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)
            
        self._draw_table("Soft Totals", row_labels, dealer_labels, cell_text, cell_colors, filename)

    def save_pairs_policy(self, filename="policy_pairs.png"):
        action_chars, color_map, dealer_range, dealer_labels = self._get_visual_configs()
        pair_configs = [
            ("A,A", 12, True), ("10,10", 20, False), ("9,9", 18, False),
            ("8,8", 16, False), ("7,7", 14, False), ("6,6", 12, False),
            ("5,5", 10, False), ("4,4", 8, False), ("3,3", 6, False), ("2,2", 4, False)
        ]
        row_labels = [cfg[0] for cfg in pair_configs]
        
        cell_text, cell_colors = [], []
        for label, p_val, is_soft in pair_configs:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, is_soft, True)
                if state in self.Q and self.Q[state]:
                    char = action_chars.get(max(self.Q[state], key=self.Q[state].get), " ")
                else:
                    char = " "
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)
            
        self._draw_table("Pairs", row_labels, dealer_labels, cell_text, cell_colors, filename)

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