from Agent import Agent
from Entitys.Action import Action


class TDAgent(Agent):
    """
    Shared base for the tabular temporal-difference control agents
    (Q-Learning, SARSA, Expected-SARSA, Double-Q).

    All of them share the exact same bookkeeping:

      * record one trajectory per hand during the round (``update``),
      * at the end of the round replay each hand backwards and apply the
        TD update (``end_episode``).

    The only thing that differs between the algorithms is how the bootstrap
    value of the next state is estimated, so subclasses only implement
    ``_bootstrap_value`` (or override ``_learn_step`` for more exotic updates
    like Double-Q).

    Step size
    ---------
    By default (``alpha=None``) the agents use a per-(state, action) decaying
    step size ``alpha = 1 / N(s, a)``. This is the sample-average /
    Robbins-Monro schedule and is what makes the estimates actually converge:
    a *fixed* alpha leaves Q(s, a) as an exponential moving average that never
    settles, but instead rattles around the true value in a band whose width
    scales with ``alpha`` and the reward magnitude. In Blackjack the terminal
    rewards are +/-1 .. +/-2.5, so a band of that size easily swamps the small
    gap between, say, Double and Hit -- which is exactly why a fixed alpha=0.1
    fails to learn to double. Passing an explicit ``alpha`` restores the old
    fixed-step behaviour for experimentation.
    """

    def __init__(self, player_id, epsilon=0.1, alpha=None, gamma=1.0, use_counting=False):
        super().__init__(player_id=player_id, epsilon=epsilon, alpha=alpha,
                         gamma=gamma, use_counting=use_counting)
        self.episode_history = {}
        self.N = {}  # visit counts N(s, a), used for the 1/N step size

    # ------------------------------------------------------------------
    # Trajectory recording (identical for every TD agent)
    # ------------------------------------------------------------------
    def update(self, state, action, reward, next_state, next_legal_actions, terminated, hand_idx=0):
        if state is None or action == Action.Skip:
            return
        self.episode_history.setdefault(hand_idx, []).append(
            (state, action, next_state, list(next_legal_actions))
        )

    def _split_return(self, hand_idx, final_rewards):
        """A split is treated as terminal; its return is the sum of the two
        hands it produced (this hand and the one inserted right after it)."""
        total = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0
        if (hand_idx + 1) < len(final_rewards):
            total += final_rewards[hand_idx + 1]
        return total

    def _step_size(self, state, action):
        if self.alpha is not None:
            return self.alpha
        self.N.setdefault(state, {})
        self.N[state][action] = self.N[state].get(action, 0) + 1
        return 1.0 / self.N[state][action]

    # ------------------------------------------------------------------
    # Backward replay (identical skeleton; only the bootstrap differs)
    # ------------------------------------------------------------------
    def end_episode(self, final_rewards):
        for hand_idx, history in self.episode_history.items():
            hand_reward = final_rewards[hand_idx] if hand_idx < len(final_rewards) else 0.0
            last = len(history) - 1

            for t in reversed(range(len(history))):
                state, action, next_state, next_legal_actions = history[t]
                self._ensure_state_exists(state, [action])

                if action == Action.Split:
                    step_reward, next_actions = self._split_return(hand_idx, final_rewards), None
                elif t == last:
                    # The last action recorded for a hand is always the one
                    # that ends *that* hand (Stand / Double / a busting or 21
                    # Hit). Its target is the hand's own payout with no
                    # bootstrap -- even if the episode continues with another
                    # split hand afterwards. Relying on the episode-level
                    # ``terminated`` flag here would instead bootstrap the
                    # first split hand off the second one's state.
                    step_reward, next_actions = hand_reward, None
                else:
                    next_actions = [a for a in next_legal_actions if a != Action.Skip]
                    if next_actions:
                        self._ensure_state_exists(next_state, next_actions)
                        step_reward = 0.0
                    else:
                        step_reward, next_actions = hand_reward, None

                self._learn_step(state, action, step_reward, next_state, next_actions, history, t)

        self.episode_history = {}

    def _learn_step(self, state, action, step_reward, next_state, next_actions, history, t):
        """Standard one-table TD update. ``next_actions is None`` marks a
        terminal (no bootstrap). Double-Q overrides this."""
        bootstrap = 0.0 if next_actions is None else self._bootstrap_value(
            next_state, next_actions, history, t
        )
        target = step_reward + self.gamma * bootstrap
        alpha = self._step_size(state, action)
        self.Q[state][action] += alpha * (target - self.Q[state][action])

    def _bootstrap_value(self, next_state, next_actions, history, t):
        raise NotImplementedError("TD subclasses must define _bootstrap_value().")
