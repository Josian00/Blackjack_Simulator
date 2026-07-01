
"""
BasicStrategyAgent.py

A deterministic "expert system" agent that plays according to the well known
Blackjack Basic Strategy chart (dealer stands on all 17s, since GameState's
executeDealer hits while value < 17). It plugs directly into the existing
framework (Agent base class / AgentSession / Trainer) so it can be trained
"for free" (no learning needed) and evaluated side-by-side with the Monte
Carlo agents using evaluate_agents.py.

It is meant to serve as a benchmark / baseline: any learned agent should be
judged against how close it gets to this fixed, mathematically-optimal
(no-counting) policy.
"""

from Agent import Agent
from Entitys.Action import Action


class BasicStrategyAgent(Agent):
    """
    Deterministic Basic Strategy agent.

    - Ignores epsilon/alpha/gamma entirely (no exploration, no learning).
    - Q-table stays empty; save()/load() still work (they just persist an
      empty Q-table + config), included for interface compatibility.
    - Does not use card counting to deviate from basic strategy by default;
      set use_counting=True only if you want it to also use a flat bet
      policy while tracking true_count (betting logic can be extended later).
    """

    def __init__(self, player_id, use_counting=False):
        # epsilon=0 -> never explores randomly, alpha/gamma unused
        super().__init__(player_id=player_id, epsilon=0.0, alpha=0.0, gamma=1.0,
                          use_counting=use_counting)

    # ------------------------------------------------------------------
    # Core decision logic
    # ------------------------------------------------------------------
    def choose_action(self, state, legal_actions):
        legal = list(legal_actions)

        if len(legal) == 1 and legal[0] == Action.Skip:
            return Action.Skip

        # Betting phase: flat bet of 1 unit regardless of count
        if state is not None and state[0] == "BET":
            return Action.Bet1 if Action.Bet1 in legal else legal[0]

        # Never take insurance (basic strategy: insurance is a sucker bet)
        if Action.Insurance in legal:
            return Action.Skip

        if state is None:
            return Action.Skip if Action.Skip in legal else legal[0]

        player_val, dealer_val, is_soft, can_split, _true_count = state

        can_double = Action.Double in legal
        can_split_now = Action.Split in legal and can_split

        if can_split_now:
            action = self._pair_decision(player_val, dealer_val, is_soft)
            if action == Action.Split:
                return Action.Split
            # fall through: pair decision said not to split, re-decide as
            # normal hard/soft total below using the pair's total value

        if is_soft:
            action = self._soft_decision(player_val, dealer_val)
        else:
            action = self._hard_decision(player_val, dealer_val)

        if action == Action.Double and not can_double:
            action = Action.Hit
        if action not in legal:
            action = Action.Stand if Action.Stand in legal else legal[0]

        return action

    # ------------------------------------------------------------------
    # Learning hooks are no-ops: this agent does not learn.
    # ------------------------------------------------------------------
    def update(self, state, action, reward, next_state, next_legal_actions,
               terminated, hand_idx=0):
        pass

    def end_episode(self, final_rewards):
        pass

    # ------------------------------------------------------------------
    # Strategy tables
    # dealer_val: 2..10, 11 (Ace)
    # ------------------------------------------------------------------
    def _hard_decision(self, total, dealer):
        if total >= 17:
            return Action.Stand
        if total >= 13:
            return Action.Stand if dealer <= 6 else Action.Hit
        if total == 12:
            return Action.Stand if 4 <= dealer <= 6 else Action.Hit
        if total == 11:
            return Action.Double
        if total == 10:
            return Action.Double if dealer <= 9 else Action.Hit
        if total == 9:
            return Action.Double if 3 <= dealer <= 6 else Action.Hit
        return Action.Hit  # 5-8 or lower

    def _soft_decision(self, total, dealer):
        # total is the full hand value (e.g. Soft 18 -> total=18)
        if total >= 20:
            return Action.Stand
        if total == 19:
            return Action.Double if dealer == 6 else Action.Stand
        if total == 18:
            if dealer in (2, 7, 8):
                return Action.Stand
            if 3 <= dealer <= 6:
                return Action.Double
            return Action.Hit  # 9, 10, A
        if total == 17:
            return Action.Double if 3 <= dealer <= 6 else Action.Hit
        if total in (15, 16):
            return Action.Double if 4 <= dealer <= 6 else Action.Hit
        if total in (13, 14):
            return Action.Double if 5 <= dealer <= 6 else Action.Hit
        return Action.Hit

    def _pair_decision(self, total, dealer, is_soft):
        # total is the hand value of the pair (e.g. A,A=12; 8,8=16)
        if is_soft and total == 12:  # A,A
            return Action.Split
        if total == 20:  # 10,10
            return Action.Stand
        if total == 18:  # 9,9
            return Action.Split if dealer in (2, 3, 4, 5, 6, 8, 9) else Action.Stand
        if total == 16:  # 8,8
            return Action.Split
        if total == 14:  # 7,7
            return Action.Split if dealer <= 7 else Action.Hit
        if total == 12:  # 6,6
            return Action.Split if dealer <= 6 else Action.Hit
        if total == 10:  # 5,5 -> treat as hard 10
            return Action.Double if dealer <= 9 else Action.Hit
        if total == 8:  # 4,4
            return Action.Split if dealer in (5, 6) else Action.Hit
        if total == 6:  # 3,3
            return Action.Split if dealer <= 7 else Action.Hit
        if total == 4:  # 2,2
            return Action.Split if dealer <= 7 else Action.Hit
        return Action.Hit
