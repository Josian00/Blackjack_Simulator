

class PlayerAccount:
    def __init__(self, player_id: int, initial_balance: float = 1000):
        self.player_id = player_id
        self.balance = round(float(initial_balance))

    def can_afford(self, amount: float) -> bool:
        return 0 <= amount <= self.balance

    def withdraw(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("Amount must be non-negative.")
        if amount > self.balance:
            raise RuntimeError(f"Player {self.player_id} has insufficient balance.")
        self.balance -= round(amount, 2)

    def deposit(self, amount: float) -> None:
        if amount < 0:
            raise ValueError("Amount must be non-negative.")
        self.balance += round(amount, 2)