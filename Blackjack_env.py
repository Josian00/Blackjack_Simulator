from typing import Any

from GameState import GameState
from Entitys.Action import Action
from Entitys.Phase import Phase
from Entitys.Hand import Hand
from Entitys.Payout import Payout

#creates an environment that the game can be played with
class Blackjack_env:
    def __init__(self, player_ids: list[int], use_betting=False):
        self.player_ids = list(player_ids)
        self.game_state = GameState(use_betting=use_betting)
        self.last_payouts: list[Payout] = []
        self.last_insurance_payouts: list[Payout] = []

        self.reset(self.player_ids)

    def reset(
            self,
            player_ids: list[int] | None = None,
            bets: dict[int, float] | None = None
    ) -> dict[str, Any]:
        if player_ids is not None:
            self.player_ids = list(player_ids)

        self.game_state.start(self.player_ids)
        self.last_payouts = []
        self.last_insurance_payouts = []

        if bets is not None:
            for hand in self.game_state.player_hands:
                if hand.player_id in bets:
                    hand.bet = bets[hand.player_id]

        return self.get_state()

    def step(self, action: Action) -> dict[str, Any]:
        if self.game_state.phase == Phase.FINISHED:
            raise RuntimeError("Round already finished. Call reset().")

        legal_actions = self.get_possible_actions()

        if action is not Action.Skip and action not in legal_actions:
            raise ValueError(
                f"Illegal action {action}. "
                f"Legal actions: {[a.name for a in legal_actions]}"
            )

        self.game_state.doAction(action)

        if self.game_state.phase == Phase.DEALER_TURN:
            self.game_state.executeDealer()

        if self.game_state.phase == Phase.FINISHED:
            self.last_insurance_payouts = self.game_state.payoutInsurance()
            self.last_payouts = self.game_state.evaluateHands()

        return self.get_state()

    def set_bets(self, bet_dict: dict[int, float]) -> None:
        for hand in self.game_state.player_hands:
            if hand.player_id in bet_dict:
                hand.bet = bet_dict[hand.player_id]

    def get_possible_actions(self) -> list[Action]:
        return self.game_state.possibleActions()

    def get_possible_action_names(self) -> list[str]:
        return [action.name for action in self.get_possible_actions()]

    def parse_action(self, action_name: str) -> Action:
        normalized = action_name.strip().lower()
        for action in Action:
            if action.name.lower() == normalized:
                return action
        return None

    def is_finished(self) -> bool:
        return self.game_state.phase == Phase.FINISHED

    def get_state(self) -> dict[str, Any]:
        if self.game_state.phase == Phase.FINISHED:
            self.last_insurance_payouts = self.game_state.payoutInsurance()
            self.last_payouts = self.game_state.evaluateHands()
        return {
            "phase": self.game_state.phase.name,
            "true_count": self.game_state.true_count,
            "round_finished": self.game_state.round_finished,
            "current_player_id": self.game_state.current_player_id,
            "current_hand_index": self.game_state.current_hand_idx,
            "dealer": self._build_dealer_state(),
            "players": {
                player_id: self._build_player_state(player_id)
                for player_id in self.player_ids
            },
            "possible_actions": self.get_possible_action_names(),
            "payouts": [self._payout_to_dict(p) for p in self.last_payouts],
            "insurance_payouts": [
                self._payout_to_dict(p) for p in self.last_insurance_payouts
            ],
            "deck_remaining": self.game_state.cards_remaining,
        }

    def get_state_string(self) -> str:
        return self.game_state.get_state_string()

    @property
    def current_player_id(self) -> int | None:
        return self.game_state.current_player_id

    @property
    def phase(self) -> Phase:
        return self.game_state.phase

    def _build_player_state(self, player_id: int) -> dict[str, Any]:
        player_hands_with_indices = [
            (idx, hand)
            for idx, hand in enumerate(self.game_state.player_hands)
            if hand.player_id == player_id
        ]

        return {
            "player_id": player_id,
            "is_active_player": player_id == self.game_state.current_player_id,
            "hands": [
                self._build_hand_state(hand, idx)
                for idx, hand in player_hands_with_indices
            ],
        }

    def _build_hand_state(self, hand: Hand, hand_index: int) -> dict[str, Any]:
        return {
            "hand_index": hand_index,
            "is_active_hand": hand_index == self.game_state.current_hand_idx,
            "cards": [str(card) for card in hand.cards],
            "value": hand.get_value(),
            "is_soft": hand.is_soft(),
            "bet": hand.bet,
            "insurance": hand.insurance,
            "blackjack": hand.is_blackjack(),
            "busted": hand.is_busted(),
            "done": hand.is_done(),
            "has_pair": len(hand.cards) == 2 and hand.has_pair(),
        }

    def _build_dealer_state(self) -> dict[str, Any]:
        reveal_all = self.game_state.phase == Phase.FINISHED

        if not self.game_state.dealer_hand.cards:
            return {
                "cards": [],
                "value": None,
                "blackjack": None,
                "busted": None,
                "upcard": None,
            }

        visible_cards = (
            [str(card) for card in self.game_state.dealer_hand.cards]
            if reveal_all
            else [str(self.game_state.dealer_hand.cards[0]), "?"]
        )

        return {
            "cards": visible_cards,
            "value": self.game_state.dealer_hand.get_value() if reveal_all else None,
            "is_soft": self.game_state.dealer_hand.is_soft() if reveal_all else None,
            "blackjack": self.game_state.dealer_hand.is_blackjack() if reveal_all else None,
            "busted": self.game_state.dealer_hand.is_busted() if reveal_all else None,
            "upcard": str(self.game_state.dealer_hand.cards[0]),
        }

    def _payout_to_dict(self, payout: Payout) -> dict[str, Any]:
        return {
            "player_id": payout.player_id,
            "payout": payout.payout,
        }