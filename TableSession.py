from typing import Any

from Blackjack_env import Blackjack_env
from Entitys.Action import Action
from Player_Account import PlayerAccount


class TableSession:
    def __init__(self, player_ids: list[int], initial_balance: float = 1000):
        self.env = Blackjack_env(player_ids)
        self.accounts: dict[int, PlayerAccount] = {
            pid: PlayerAccount(pid, initial_balance) for pid in player_ids
        }
        self.round_active = False
        self.initial_bets: dict[int, float] = {}

    def start_round(self, bets: dict[int, float]) -> dict[str, Any]:
        for pid in self.env.player_ids:
            if pid not in bets:
                raise RuntimeError(f"Missing initial bet for player {pid}.")
            amount = bets[pid]
            if amount <= 0:
                raise RuntimeError(f"Bet for player {pid} must be > 0.")
            self.accounts[pid].withdraw(amount)

        self.initial_bets = dict(bets)
        self.round_active = True
        return self.env.reset(player_ids=self.env.player_ids, bets=bets)

    def step(self, action: Action | None) -> dict[str, Any]:
        if not self.round_active:
            raise RuntimeError("No active round. Call start_round() first.")

        current_player = self.env.current_player_id
        if current_player is None:
            raise RuntimeError("No current player available.")

        self._apply_action_cost(current_player, action)

        state = self.env.step(action)

        if self.env.is_finished():
            self._settle_payouts(state)
            self.round_active = False

        return state

    def _apply_action_cost(self, player_id: int, action: Action | None) -> None:
        if action is None:
            return

        current_hand = self.env.game_state.current_hand()
        if current_hand is None:
            return

        account = self.accounts[player_id]

        if action == Action.Double:
            account.withdraw(current_hand.bet)

        elif action == Action.Split:
            account.withdraw(current_hand.bet)

        elif action == Action.Insurance:
            account.withdraw(0.5 * current_hand.bet)

    def _settle_payouts(self, state: dict[str, Any]) -> None:
        # Insurance: nur positive payouts buchen
        for payout in state["insurance_payouts"]:
            if payout["payout"] > 0:
                self.accounts[payout["player_id"]].deposit(payout["payout"])

        # Haupt-Payouts: nur positive Beträge buchen
        for payout in state["payouts"]:
            if payout["payout"] > 0:
                self.accounts[payout["player_id"]].deposit(payout["payout"])

    def get_balance(self, player_id: int) -> float:
        return self.accounts[player_id].balance

    def get_all_balances(self) -> dict[int, float]:
        return {pid: account.balance for pid, account in self.accounts.items()}

    def print_round_result(self) -> None:
        state = self.env.get_state()
        print("\n=== Round Result ===")

        dealer = state["dealer"]
        print(f"Dealer: {dealer['cards']}  Value: {dealer['value']}")
        print(f"Cards remaining in deck: {state['deck_remaining']}")

        insurance_map = {
            p["player_id"]: p["payout"]
            for p in state["insurance_payouts"]
        }
        payout_map = {
            p["player_id"]: p["payout"]
            for p in state["payouts"]
        }

        for pid in self.env.player_ids:
            bet = self.initial_bets.get(pid, 0.0)
            payout = payout_map.get(pid, 0.0)
            insurance_payout = insurance_map.get(pid, 0.0)
            balance = self.get_balance(pid)

            player_state = state["players"][pid]
            hands = player_state["hands"]

            print(f"Player {pid} hands:")
            for hand in hands:
                cards = ", ".join(hand["cards"])
                value = hand["value"]
                hand_bet = hand["bet"]

                flags = []
                if hand["blackjack"]:
                    flags.append("Blackjack")
                if hand["busted"]:
                    flags.append("Busted")
                if hand["done"]:
                    flags.append("Done")
                if hand["insurance"]:
                    flags.append("Insurance")

                flags_str = f" ({', '.join(flags)})" if flags else ""

                print(
                    f"  Hand #{hand['hand_index']}: "
                    f"[{cards}] (Value: {value}, Bet: {hand_bet:.2f}){flags_str}"
                )

            took_insurance = any(hand["insurance"] for hand in hands)
            insurance_cost = 0.5 * bet if took_insurance else 0.0

            if payout > 0:
                if payout == bet:
                    outcome = "Push"
                    detail = f"Bet returned: +{payout:.2f}"
                else:
                    profit = payout - bet
                    outcome = "Win"
                    detail = (
                        f"Main payout: +{payout:.2f} "
                        f"(includes returned bet {bet:.2f}, net profit +{profit:.2f})"
                    )
            elif payout < 0:
                outcome = "Loss"
                detail = f"Main loss: {payout:.2f}; bet already deducted."
            else:
                outcome = "No result"
                detail = "No main payout."

            if took_insurance:
                if insurance_payout > 0:
                    detail += (
                        f", Insurance payout: +{insurance_payout:.2f} "
                        f"(insurance cost {insurance_cost:.2f})"
                    )
                else:
                    detail += f", Insurance lost: -{insurance_cost:.2f}"

            print(f"Result: {outcome} | {detail} | Balance: {balance:.2f}")