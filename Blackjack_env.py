from GameState import GameState
from Entitys.Action import Action

class Blackjack_env:
    def __init__(self, player_ids: list[int]):
        self.player_ids = player_ids
        self.game_state = GameState()
        self.new_game(player_ids)

    def new_game(self, player_ids: list[int] | None = None):
        if player_ids is not None:
            self.player_ids = player_ids
        self.game_state.start(self.player_ids)

    def reset(self, player_ids: list[int] | None = None):
        self.__init__(player_ids)

    def is_round_finished(self) -> bool:
        return self.game_state.round_finished

    def get_available_actions(self) -> list[str]:
        return [action.name for action in self.game_state.possibleActions()]

    def parse_action(self, action_name: str) -> Action | None:
        normalized = action_name.strip().lower()
        for action in Action:
            if action.name.lower() == normalized:
                return action
        return None
    
    def set_bets(self, bet_dict: dict[int, float]):
        for i, hand in enumerate(self.game_state.player_hands):
            if hand.player_id in bet_dict:
                hand.bet = bet_dict[hand.player_id]

    def play_game(self, action: Action | None):
        reward = 0
        if not self.game_state.round_finished:
            self.game_state.doAction(action)
            reward = 1
        return self.game_state.possibleActions(), reward, self.game_state.current_player_id

    def get_state_string(self):
        return self.game_state.get_state_string()
    
    #fix
    def apply_payout(self) -> float:
        insurance = self.payout_insurance()
        payouts = self.game_state.evaluateHands()
        for payout in payouts:
            if payout.player_id == self.player_id:
                if payout.payout >= 0: self.balance += payout.payout + insurance
                return payout.payout + insurance
        return 0 + insurance
    
    #fix
    def payout_insurance(self) -> float:
        insurance = self.game_state.payoutInsurance()
        for insure in insurance:
            if insure.player_id == self.player_id:
                if insure.payout >= 0: self.balance += insure.payout
                return insure.payout
        return 0


    @property
    def current_player_id(self) -> int:
        return self.game_state.current_player_id

    