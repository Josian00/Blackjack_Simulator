from TableSession import TableSession
import time


#quickly skips through rounds to test the speed of the implementation 
PLAYER_IDS = [1,2,3,4]
session = TableSession(PLAYER_IDS, initial_balance=1000)

def prompt_bets() -> dict[int, float]:
    bets: dict[int, float] = {}
    for player_id in PLAYER_IDS:
        amount = 0.01
        bets[player_id] = amount
    return bets


def prompt_action(count, start_time):
    choice = "skip" #input("Your move: ").strip().lower()
    if count == 10000:
        print("Time for 10000 Rounds:",time.time()- start_time)
        exit()
    return session.env.parse_action(choice)

count = 0
start_time = time.time()
while True:
    #print("\n=== NEW ROUND ===")
    #print("Balances:", session.get_all_balances())

    session.start_round(prompt_bets())

    while not session.env.is_finished():
        print(session.env.get_state_string())
        #print("Possible actions:", session.get_legal_action_names())
        try:
            obs, reward, term, trunc, info = session.step(prompt_action(count, start_time))
            print(f"--> Step Reward: {reward}")
        except Exception as e:
            print("Error:", e)
    count +=1
    #print(session.env.get_state_string())
    #session.print_round_result()
    #print("Balances:", session.get_all_balances())