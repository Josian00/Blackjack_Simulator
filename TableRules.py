from dataclasses import dataclass

# ==========================================================================
# CARD-COUNTING POINT SYSTEMS
# ==========================================================================
# Each system maps a card's *blackjack value* (2-10, or 11 for an Ace, as
# returned by Card.number_value) to its running-count tag. Note that 10, J, Q
# and K all share number_value 10, so the "10" entry tags every ten-valued
# card.
#
# All systems below are *balanced* (their tags sum to zero over a full 52-card
# deck), which is exactly what GameState.true_count assumes: it normalises the
# running count by the number of unseen cards, so an unbalanced system would
# drift off zero and break that normalisation.
#
#   - "hi-lo"       : level 1, integer tags. The framework's original count.
#   - "wong-halves" : level 3, *fractional* tags -> a richer count. This is the
#                     one whose half-point tags introduce the "decimals".
#   - "omega-ii"    : level 2, integer tags, ace-neutral.
#   - "hi-opt-ii"   : level 2, integer tags, ace-neutral.
COUNT_SYSTEMS = {
    "hi-lo":       {2: 1,   3: 1, 4: 1, 5: 1,   6: 1, 7: 0,   8: 0, 9: 0,    10: -1, 11: -1},
    "wong-halves": {2: 0.5, 3: 1, 4: 1, 5: 1.5, 6: 1, 7: 0.5, 8: 0, 9: -0.5, 10: -1, 11: -1},
    "omega-ii":    {2: 1,   3: 1, 4: 2, 5: 2,   6: 2, 7: 1,   8: 0, 9: -1,   10: -2, 11: 0},
    "hi-opt-ii":   {2: 1,   3: 1, 4: 2, 5: 2,   6: 1, 7: 1,   8: 0, 9: 0,    10: -2, 11: 0},
}


@dataclass(frozen=True)
class TableRules:
    """Immutable bundle of the table rules that a single experiment varies.

    Threaded down through Trainer -> AgentSession -> Blackjack_env -> GameState
    so an experiment can flip one rule (e.g. dealer_hits_soft_17) without
    touching the rest of the stack. The defaults reproduce the framework's
    original behaviour (6-deck shoe, 75% penetration, dealer stands on all 17s,
    Hi-Lo counting), so callers that pass no rules are unaffected.
    """

    num_decks: int = 6
    penetration: float = 0.75
    dealer_hits_soft_17: bool = False      # False = S17 (stand on all 17s); True = H17
    count_system: str = "hi-lo"

    def __post_init__(self):
        if self.count_system not in COUNT_SYSTEMS:
            raise ValueError(
                f"Unknown count_system {self.count_system!r}. "
                f"Choose one of: {', '.join(sorted(COUNT_SYSTEMS))}."
            )

    @property
    def count_values(self) -> dict:
        """The {card_value: count_tag} table for the selected point system."""
        return COUNT_SYSTEMS[self.count_system]
