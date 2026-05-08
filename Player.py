from Blackjack_env import Blackjack_env
from Entitys.Action import Action

class Player:
    def __init__(self, player_id: int, initial_balance = 1000, env: Blackjack_env | None = None):
        self.player_id = player_id
        self.balance = initial_balance
        self.env = env or Blackjack_env([player_id])
        self.current_bet = 0

    def take_action(self, action: Action):
        if self.env.current_player_id != self.player_id:
            raise RuntimeError(
                f"Player {self.player_id} cannot act when current player is {self.env.current_player_id}"
            )
        if action == Action.Insurance:
            self.balance -= 0.5 * self.current_bet
        if action == Action.Double:
            self.balance -= self.current_bet
        return self.env.play_game(action)
    
    def place_bet(self, amount: float) -> bool:
        if amount <= 0 or amount > self.balance:
            return False
        self.current_bet = amount
        self.balance -= self.current_bet
        bet_dict = {self.player_id: amount}
        self.env.set_bets(bet_dict)
        return True

    def reset(self):
        self.env.reset([self.player_id])

    def start_new_game(self, player_ids: list[int] | None = None):
        self.env.new_game(player_ids)
    
    def get_available_actions(self):
        return self.env.get_available_actions()
    
    def get_game_state(self):
        return self.env.get_state_string()
    
    @property
    def is_round_finished(self) -> bool:
        return self.env.is_round_finished()
