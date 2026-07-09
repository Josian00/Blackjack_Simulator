"""
Trainer.py

The training and evaluation loop shared by every agent. ``train_agent`` runs the
episode loop -- reset, drive the agent through the hand, then hand it the terminal
reward via ``record_reward`` / ``end_episode`` -- with an optional epsilon-decay
schedule and a checkpoint hook for learning-curve tracking. ``evaluate_agent``
replays the same loop fully greedily (epsilon = alpha = 0) and reports the
expected payout per episode plus win/loss/draw counts.

Both build an ``AgentSession`` around the environment and are agnostic to the
learning algorithm: any ``Agent`` subclass works, so the same driver trains the
Monte Carlo, TD, off-policy and betting agents.
"""

from AgentSession import AgentSession
from Entitys.Action import Action
from tqdm import tqdm


def _compute_epsilon(episode, total_episodes, epsilon_start, epsilon_end,
                      decay_episodes, decay_type):
    """
    Epsilon for the current episode under the chosen schedule.

    - "linear":      straight line from start to end.
    - "exponential": geometric decay (fast at first, flattening later). This
                     works well for large episode counts because it spends most
                     episodes near the final epsilon, letting the Q-table settle
                     instead of constantly re-exploring.

    After ``decay_episodes`` epsilon is held at ``epsilon_end`` for the rest of
    training -- a fully-greedy tail matters for Monte Carlo control, where the
    returns for each (state, action) pair only stabilise under a fixed policy.
    """
    if episode >= decay_episodes:
        return epsilon_end

    progress = episode / decay_episodes

    if decay_type == "linear":
        return epsilon_start + (epsilon_end - epsilon_start) * progress

    if decay_type == "exponential":
        if epsilon_start <= 0:
            return epsilon_end
        ratio = epsilon_end / epsilon_start
        return epsilon_start * (ratio ** progress)

    raise ValueError(f"Unknown decay_type: {decay_type!r}. Use 'linear' or 'exponential'.")


def train_agent(
    agent,
    episodes=10000,
    use_betting=False,
    rules=None,
    use_epsilon_decay=False,
    epsilon_start=1.0,
    epsilon_end=0.05,
    decay_fraction=0.8,
    decay_type="exponential",
    on_checkpoint=None,
    checkpoint_every=0,
):
    """
    Train ``agent`` for ``episodes`` rounds.

    With ``use_epsilon_decay=True`` the agent's epsilon is overridden each episode
    on a schedule from ``epsilon_start`` down to ``epsilon_end``, reaching
    ``epsilon_end`` after ``decay_fraction * episodes`` episodes and then held flat
    for the remainder. Exponential decay is recommended for long runs: it explores
    broadly in the first ~10-20% of episodes (where most new states are
    discovered), then spends the bulk of training refining Q-values at low, mostly
    fixed epsilon -- which matters for Monte Carlo methods, where every
    (state, action) pair needs many revisits under a *stable* policy for its
    running-average return to converge. With ``use_epsilon_decay=False`` the
    agent's own fixed epsilon is used throughout.
    """
    session = AgentSession([agent.player_id], use_betting=use_betting, rules=rules)
    print(f"Training {agent.__class__.__name__} for {episodes} episodes...")

    if use_epsilon_decay:
        decay_episodes = max(1, int(episodes * decay_fraction))
        print(
            f"Epsilon decay enabled: {epsilon_start} -> {epsilon_end} "
            f"over {decay_episodes:,} episodes ({decay_type}), "
            f"then held at {epsilon_end} for the remaining "
            f"{episodes - decay_episodes:,} episodes."
        )

    for ep in tqdm(range(episodes)):
        if use_epsilon_decay:
            agent.epsilon = _compute_epsilon(
                ep, episodes, epsilon_start, epsilon_end, decay_episodes, decay_type
            )

        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)

        while not terminated:
            if session.env.current_player_id == agent.player_id:
                hand_idx = obs.get("current_hand_index", 0)
                legal_actions = session.get_legal_actions()
                action = agent.choose_action(state, legal_actions)
                next_obs, step_reward, terminated, _, info = session.step(action)
                next_state = agent.extract_state(next_obs)
                next_legal_actions = session.get_legal_actions()

                agent.update(state, action, step_reward, next_state, next_legal_actions, terminated, hand_idx)
                state = next_state
                obs = next_obs
            else:
                legal_actions = session.get_legal_actions()
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]
                next_obs, _, terminated, _, info = session.step(action)
                state = agent.extract_state(next_obs)
                obs = next_obs

        final_reward = info.get("agent_rewards", {}).get(agent.player_id, [0, 0])
        agent.record_reward(sum(final_reward))
        agent.end_episode(final_reward)

        # Optional learning-curve hook: the callback is responsible for
        # saving/restoring any global RNG state it disturbs.
        if on_checkpoint is not None and checkpoint_every and (ep + 1) % checkpoint_every == 0:
            on_checkpoint(agent, ep + 1)

    if use_epsilon_decay:
        agent.epsilon = epsilon_end

    print("Training complete!\n")
    return agent


def evaluate_agent(agent, episodes=10000, use_betting=False, rules=None):
    original_epsilon = agent.epsilon
    original_alpha = agent.alpha
    agent.epsilon = 0.0
    agent.alpha = 0.0

    session = AgentSession([agent.player_id], use_betting=use_betting, rules=rules)
    total_net_reward = 0.0
    wins = 0
    losses = 0
    draws = 0

    print(f"\nEvaluating {agent.__class__.__name__} for {episodes:,} episodes...")

    for ep in range(episodes):
        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)

        while not terminated:
            legal_actions = session.get_legal_actions()

            if session.env.current_player_id == agent.player_id:
                action = agent.choose_action(state, legal_actions)
            else:
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]

            obs, _, terminated, _, info = session.step(action)
            state = agent.extract_state(obs)

        final_rewards_list = info.get("agent_rewards", {}).get(agent.player_id, [0.0])
        episode_total = sum(final_rewards_list)
        total_net_reward += episode_total

        if episode_total > 0:
            wins += 1
        elif episode_total < 0:
            losses += 1
        else:
            draws += 1

    agent.epsilon = original_epsilon
    agent.alpha = original_alpha

    expected_payout = total_net_reward / episodes
    decisive_games = wins + losses
    win_rate = (wins / decisive_games * 100) if decisive_games > 0 else 0.0

    print(f"{'='*40}")
    print(f"Evaluation Results: {agent.__class__.__name__}")
    print(f"{'='*40}")
    print(f"Total Episodes: {episodes:,}")
    print(f"Wins: {wins:,}")
    print(f"Losses: {losses:,}")
    print(f"Draws (Pushes): {draws:,}")
    print(f"Win Rate: {win_rate:.2f}% (excluding draws)")
    print(f"Expected payout per episode: {expected_payout:.4f} units")
    print(f"{'='*40}\n")

    return expected_payout, wins, losses, draws
