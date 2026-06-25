import random
from Entitys.Action import Action
import matplotlib.pyplot as plt

class Agent:
    """
    A template class for Reinforcement Learning agents.
    Handles the shared logic (like the Q-table and action selection),
    but leaves the specific learning algorithm (update rule) to the child classes.
    """
    def __init__(self, player_id, epsilon=0.1, alpha=0.1, gamma=1.0):
        self.player_id = player_id
        self.epsilon = epsilon
        self.alpha = alpha      # Learning rate 
        self.gamma = gamma      # Discount factor
        
        self.Q = {}             # Standard dictionary for our Q-table

    def _ensure_state_exists(self, state, legal_actions):
        """Helper function to keep our standard dictionary from throwing KeyErrors."""
        if state not in self.Q:
            self.Q[state] = {}
            
        for a in legal_actions:
            if a not in self.Q[state]:
                self.Q[state][a] = 0.0

    def choose_action(self, state, legal_actions):
        """Standard Epsilon-Greedy action selection."""
        if len(legal_actions) == 1 and legal_actions[0] == Action.Skip:
            return Action.Skip

        if Action.Skip in legal_actions and len(legal_actions) > 1:
            legal_actions.remove(Action.Skip)

        self._ensure_state_exists(state, legal_actions)

        # Explore
        if random.random() < self.epsilon:
            return random.choice(legal_actions)

        # Exploit
        max_q = max(self.Q[state][a] for a in legal_actions)
        best_actions = [a for a in legal_actions if self.Q[state][a] == max_q]
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, next_legal_actions, terminated):
        """
        The core learning function. 
        If a child class doesn't write its own 'update' function, 
        calling this will crash the program with the message below.
        """
        raise NotImplementedError("You must write an update method for this specific agent!")
        
    def extract_state(self, obs):
        """The shared memory structure (State Space)."""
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
    
    def end_episode(self, final_reward):
        """
        Hook for episodic learning (like Monte Carlo).
        Q-Learning will just ignore this, but Monte Carlo will use it to do math.
        """
        pass

    def save_policy_image(self, filename="blackjack_learned_policy.png"):
        """Universal plotting function for any agent."""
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
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 16))
        
        # Use the class name dynamically in the title so you know which agent generated the chart!
        agent_name = self.__class__.__name__
        fig.suptitle(f"{agent_name} Policy\n(H=Hit, S=Stand, D=Double, P=Split)", fontsize=16, fontweight="bold")

        # 1. HARD TOTALS
        ax = axes[0]
        ax.axis('off')
        ax.axis('tight')
        ax.set_title("Hard Totals", fontweight="bold", pad=10)
        
        hard_range = list(range(21, 7, -1))
        cell_text, cell_colors = [], []
        for p_val in hard_range:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, False, False)
                if state in self.Q and self.Q[state]:
                    best_action = max(self.Q[state], key=self.Q[state].get)
                    char = action_chars.get(best_action, " ")
                else:
                    char = " "
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)
            
        table1 = ax.table(cellText=cell_text, cellColours=cell_colors, rowLabels=hard_range, colLabels=dealer_labels, loc='center', cellLoc='center')
        table1.scale(1, 1.6)

        # 2. SOFT TOTALS
        ax = axes[1]
        ax.axis('off')
        ax.axis('tight')
        ax.set_title("Soft Totals", fontweight="bold", pad=10)
        
        soft_range = list(range(21, 12, -1))
        cell_text, cell_colors = [], []
        for p_val in soft_range:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, True, False)
                if state in self.Q and self.Q[state]:
                    best_action = max(self.Q[state], key=self.Q[state].get)
                    char = action_chars.get(best_action, " ")
                else:
                    char = " "
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)
            
        table2 = ax.table(cellText=cell_text, cellColours=cell_colors, rowLabels=[f"A,{x-11}" for x in soft_range], colLabels=dealer_labels, loc='center', cellLoc='center')
        table2.scale(1, 1.6)

        # 3. PAIRS
        ax = axes[2]
        ax.axis('off')
        ax.axis('tight')
        ax.set_title("Pairs", fontweight="bold", pad=10)
        
        pair_configs = [
            ("A,A", 12, True), ("10,10", 20, False), ("9,9", 18, False),
            ("8,8", 16, False), ("7,7", 14, False), ("6,6", 12, False),
            ("5,5", 10, False), ("4,4", 8, False), ("3,3", 6, False), ("2,2", 4, False)
        ]
        
        cell_text, cell_colors = [], []
        for label, p_val, is_soft in pair_configs:
            row_text, row_colors = [], []
            for d_val in dealer_range:
                state = (p_val, d_val, is_soft, True)
                if state in self.Q and self.Q[state]:
                    best_action = max(self.Q[state], key=self.Q[state].get)
                    char = action_chars.get(best_action, " ")
                else:
                    char = " "
                row_text.append(char)
                row_colors.append(color_map.get(char, "#FFFFFF"))
            cell_text.append(row_text)
            cell_colors.append(row_colors)
            
        table3 = ax.table(cellText=cell_text, cellColours=cell_colors, rowLabels=[cfg[0] for cfg in pair_configs], colLabels=dealer_labels, loc='center', cellLoc='center')
        table3.scale(1, 1.6)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig('results/'+filename, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Policy successfully saved as {filename}")