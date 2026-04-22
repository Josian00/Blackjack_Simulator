from GameState import GameState

class Blackjack_env():
    def __init__(self, player_id):
        self.player_id = player_id
        self.game_state = GameState()
        self.game_state.start()

    def new_game(self):
        self.game_state.start()
    
    def play_game(self, action: Action):
        if not game_state.round_finished:
            game_state.doAction(action)
            game_state.
        return game_state.possibleActions(), reward, game_state.current_player_id