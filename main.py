from TableSession import TableSession

#number of players
PLAYER_IDS = [1]
session = TableSession(PLAYER_IDS, initial_balance=1000)

def prompt_bets() -> dict[int, float]:
    bets: dict[int, float] = {}
    for player_id in PLAYER_IDS:
        while True:
            try:
                amount = float(input(f"Player {player_id} bet (0 quit): "))
            except ValueError:
                print("Invalid input")
                continue
            if amount == 0:
                print("Game ended.")
                exit()
            if amount > 0:
                bets[player_id] = amount
                break
            print("Bet must be > 0")
    return bets


def prompt_action():
    choice = input("Your move: ").strip().lower()
    if choice == "quit":
        exit()
    return session.env.parse_action(choice)


while True:
    print("\n=== NEW ROUND ===")
    print("Balances:", session.get_all_balances())

    session.start_round(prompt_bets())

    while not session.env.is_finished():
        print("=========================")
        print(session.env.get_state_string())
        print("Possible actions:", session.get_legal_action_names())
        try:
            obs, reward, term, trunc, info = session.step(prompt_action())
            print(f"--> Step Reward: {reward}")
        except Exception as e:
            print("Error:", e)

    #print("=========================")
    #print(session.env.get_state_string())
    session.print_round_result()
    print("Balances:", session.get_all_balances())