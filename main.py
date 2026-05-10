from Entitys.Action import Action
from TableSession import TableSession

#Todo
#Bugfix when player has a Blackjack.
#fix multiplayer

session = TableSession(player_ids=[1, 2], initial_balance=1000)

while True:
    print("Balance:", session.get_balance(1))
    bet = float(input("Bet amount (or 0 to quit): "))
    if bet == 0:
        break

    state = session.start_round({1: bet})

    if session.env.is_finished():
        print(session.env.get_state_string())
        session.print_round_result()
        print("Balances:", session.get_all_balances())
        continue

    while not session.env.is_finished():
        print(session.env.get_state_string())
        print("Possible actions:", session.env.get_possible_action_names())

        choice = input("Your move: ").strip().lower()
        if choice == "quit":
            exit()

        action = session.env.parse_action(choice)
        if choice == "skip":
            action = None

        try:
            state = session.step(action)
        except Exception as e:
            print("Error:", e)

    print(session.env.get_state_string())
    session.print_round_result()
    print("Balances:", session.get_all_balances())