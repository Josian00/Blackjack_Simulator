from Player import Player

player = Player(1)

### Deck leer abfangen
### Insurance testen (geld wird abgezogen aber payout noch nicht getestet)
### Multiplayer testen
### statt new, next round und new für reset benutzen also "neues Spiel"
### wann reshuffle? manuell auslösen oder nach bestimmter policy?
### check if instant blackjack before asking for move

def print_feedback():
    print("\n" + player.get_game_state())
    print("Current Balance:", player.balance, "$")
    print("Available actions:", player.get_available_actions())
    print("Commands: hit, stand, double, split, insurance, new, quit")


print("Blackjack game")
print("Type a command to play. Start a new game with 'new' or exit with 'quit'.")

bet_placed = False
while True:
    if player.is_round_finished:
        print_feedback()
        print("You won:", player.apply_payout())
        choice = input("Round finished. Type 'next' to start again or 'quit' to exit: ").strip().lower()
        if choice == "next":
            bet_placed = False
            player.start_new_game([player.player_id])
            continue
        if choice == "quit":
            break
        print("Unknown command. Use 'new' or 'quit'.")
        continue

    if not bet_placed:
        try:
            bet_amount = int(input("How much do you want to bet?: "))
            if not player.place_bet(bet_amount):
                print("Invalid amount")
                continue
        except ValueError as ve:
            print(ve)
            continue
    bet_placed = True
    print_feedback()
    choice = input("Your move: ").strip().lower()

    if choice == "quit":
        break
    if choice == "next":
        player.start_new_game([player.player_id])
        continue

    action = player.env.parse_action(choice)
    if action is None:
        print("Invalid action. Try hit, stand, double, split, insurance, new, or quit.")
        continue

    try:
        possible_actions, reward, current_id = player.take_action(action)
        print(f"Action: {action.name}, Reward: {reward}, Current player: {current_id}")
    except RuntimeError as exc:
        print(exc)
print("Goodbye!")