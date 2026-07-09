from dataclasses import dataclass

COUNT_SYSTEMS = {
    "hi-lo":       {2: 1,   3: 1, 4: 1, 5: 1,   6: 1, 7: 0,   8: 0, 9: 0,    10: -1, 11: -1},
}


@dataclass(frozen=True)
class TableRules:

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
        return COUNT_SYSTEMS[self.count_system]
