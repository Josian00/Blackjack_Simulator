import os
import pickle
import random

from Agent import Agent
from Entitys.Action import Action


class OffPolicyBettingMonteCarloAgent(Agent):
    """
    Monte Carlo control for the BETTING decision only.

    Playing decisions (hit / stand / double / split / insurance) are taken from
    a fixed, already-learned policy supplied by another agent -- e.g. a trained
    ``MonteCarloAgent``. Those states are never updated. The only thing this
    agent learns is::

        Q( ("BET", true_count), Bet_k )

    i.e. how many units to wager as a function of the running count. This is the
    classic card-counter's job: keep flat-strategy play, and move money in and
    out with the count.

    Why "off-policy"
    ----------------
    The returns used to evaluate each bet are generated while *following an
    external play policy* rather than this agent's own play. Because that play
    policy is followed deterministically by both the behaviour and the target
    (there is no exploration during play) and the bet is a single decision at
    the root of the episode, the off-policy weighted-importance-sampling update
    collapses to a plain first-visit Monte Carlo average of the episode return.
    That equivalence is why the implementation below is a simple averaging of
    returns rather than an importance-sampling loop.

    Notes
    -----
    * Only meaningful with ``use_betting=True`` in the environment, and only
      *count-dependent* when ``use_counting=True`` (otherwise every round shares
      the single ``("BET", 0)`` state and the agent just learns one flat bet --
      which, since blackjack is -EV, is the table minimum).
    * The play policy may have been trained without counting (its states carry
      ``count = 0``); play look-ups fall back to the count-agnostic state so such
      a policy can be reused directly.

    Usage
    -----
        play = MonteCarloAgent(player_id=1, use_counting=False)
        play.load("mc_5m_expdecay_episodes.pkl")

        bettor = OffPolicyBettingMonteCarloAgent(
            player_id=1, play_policy=play.Q, use_counting=True)
        train_agent(bettor, episodes=2_000_000, use_betting=True,
                    use_epsilon_decay=True, epsilon_start=1.0, epsilon_end=0.0)
    """

    def __init__(self, player_id, play_policy=None, epsilon=0.1, gamma=1.0,
                 use_counting=True):
        # alpha is unused (learning is a running average), pass 0.0 for clarity.
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=0.0,
                         gamma=gamma, use_counting=use_counting)
        # Fixed play policy: {play_state: {action: q_value}}.
        self.play_policy = play_policy if play_policy is not None else {}
        # First-visit MC bookkeeping, betting states only. Only a visit count is
        # kept per (state, action); returns are folded into a running mean (O(1)
        # per update) instead of stored and re-summed (which is O(N^2) overall).
        self.returns_count = {}
        self.episode_bets = []

    # ------------------------------------------------------------------
    # Wiring the external play policy
    # ------------------------------------------------------------------
    def set_play_policy(self, play_policy):
        """Attach a play Q-table directly (e.g. ``trained_agent.Q``)."""
        self.play_policy = play_policy

    def load_play_policy(self, filename):
        """Load another agent's saved Q-table (from ``results/``) as the play
        policy, without touching this agent's own betting Q-table."""
        filepath = os.path.join("results", filename)
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.play_policy = data.get("Q", {})
        print(f"[{self.__class__.__name__}] Loaded play policy from {filepath} "
              f"({len(self.play_policy)} states)")

    # ------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------
    @staticmethod
    def _is_bet_state(state):
        return isinstance(state, tuple) and len(state) == 2 and state[0] == "BET"

    def choose_action(self, state, legal_actions):
        actions = list(legal_actions)

        if len(actions) == 1 and actions[0] == Action.Skip:
            return Action.Skip

        if self._is_bet_state(state):
            return self._choose_bet(state, actions)

        # Any non-betting decision: follow the fixed, pre-learned play policy.
        return self._play_action(state, actions)

    def _choose_bet(self, state, actions):
        """Epsilon-greedy over the bet sizes; this is the only thing we learn."""
        self._ensure_state_exists(state, actions)
        if random.random() < self.epsilon:
            return random.choice(actions)
        max_q = max(self.Q[state][a] for a in actions)
        best = [a for a in actions if self.Q[state][a] == max_q]
        return random.choice(best)

    def _play_action(self, state, actions):
        """Greedy action from the external play policy, restricted to what is
        currently legal. No learning, no exploration."""
        choices = actions
        if Action.Skip in choices and len(choices) > 1 and Action.Insurance not in choices:
            choices = [a for a in choices if a != Action.Skip]

        q = self.play_policy.get(state)
        if not q and state is not None:
            # Fall back to the count-agnostic state so a play policy trained
            # without counting can still be reused for count-based betting.
            q = self.play_policy.get(state[:-1] + (0,))

        if q:
            legal_q = {a: v for a, v in q.items() if a in choices}
            if legal_q:
                max_q = max(legal_q.values())
                best = [a for a, v in legal_q.items() if v == max_q]
                return random.choice(best)

        # Unknown state or no policy attached: sensible default.
        return Action.Stand if Action.Stand in choices else choices[0]

    # ------------------------------------------------------------------
    # Learning (betting states only)
    # ------------------------------------------------------------------
    def update(self, state, action, reward, next_state, next_legal_actions,
               terminated, hand_idx=0):
        if self._is_bet_state(state) and action != Action.Skip:
            self.episode_bets.append((state, action))

    def end_episode(self, final_rewards):
        # The bet's return is the whole round's net profit, which already scales
        # with the wager that was chosen.
        total_return = sum(final_rewards)

        seen = set()
        for (state, action) in self.episode_bets:      # first-visit
            if (state, action) in seen:
                continue
            seen.add((state, action))
            # Incremental sample mean: mean += (x - mean) / n.
            n = self.returns_count.get((state, action), 0) + 1
            self.returns_count[(state, action)] = n
            bucket = self.Q.setdefault(state, {})
            bucket[action] = bucket.get(action, 0.0) + (total_return - bucket.get(action, 0.0)) / n

        self.episode_bets = []

    # ------------------------------------------------------------------
    # Persistence (self-contained: also stores the attached play policy)
    # ------------------------------------------------------------------
    def save(self, filename="betting_agent.pkl"):
        filepath = os.path.join("results", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "Q": self.Q,
            "play_policy": self.play_policy,
            "returns_count": self.returns_count,
            "reward_history": self.reward_history,
            "use_counting": self.use_counting,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        print(f"[{self.__class__.__name__}] Successfully saved to {filepath}")

    def load(self, filename="betting_agent.pkl"):
        filepath = os.path.join("results", filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Could not find the saved agent file: {filepath}")
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.Q = data.get("Q", {})
        self.play_policy = data.get("play_policy", self.play_policy)
        self.returns_count = data.get("returns_count", {})
        self.reward_history = data.get("reward_history", [])
        self.use_counting = data.get("use_counting", self.use_counting)
        self.epsilon = data.get("epsilon", self.epsilon)
        self.gamma = data.get("gamma", self.gamma)
        print(f"[{self.__class__.__name__}] Successfully loaded from {filepath}")
