
from AgentSession import AgentSession
from Entitys.Action import Action
from tqdm import tqdm
import math


def _compute_epsilon(episode, total_episodes, epsilon_start, epsilon_end,
                      decay_episodes, decay_type):
    """
    Computes the epsilon value for the current episode according to the
    chosen decay schedule.

    - "linear":      epsilon decreases in a straight line from start to end.
    - "exponential": epsilon decays geometrically (fast at first, flattens
                      out later). This tends to work well for large episode
                      counts (e.g. 10M+) since it spends more total episodes
                      near the final epsilon, allowing the Q-table to
                      converge instead of constantly re-exploring.

    After `decay_episodes`, epsilon is held constant at epsilon_end for the
    remainder of training, which is important for Monte Carlo control since
    a fully-greedy tail lets the returns for each (state, action) pair
    stabilize.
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
    Trains a Monte Carlo agent.

    Epsilon decay (optional):
        When use_epsilon_decay=True, the agent's epsilon is overridden every
        episode according to a schedule from `epsilon_start` down to
        `epsilon_end`, reaching epsilon_end after `decay_fraction * episodes`
        episodes, then holding flat for the remaining episodes.

        Suggested defaults for large runs (e.g. 10,000,000 episodes):
            epsilon_start   = 1.0    # fully random early on -> broad state coverage
            epsilon_end     = 0.05   # small residual exploration, or 0.0 for fully greedy tail
            decay_fraction  = 0.8    # spend 80% of episodes decaying, 20% exploiting/refining
            decay_type      = "exponential"

        Exponential decay is recommended over linear for long runs because
        it explores broadly during the first ~10-20% of episodes (where most
        new states are discovered) and then spends the majority of training
        time refining Q-values with low, mostly-fixed epsilon -- this matters
        a lot for Monte Carlo methods since every (state, action) pair needs
        many revisits under a *stable* policy for its running average return
        to converge. Constantly changing epsilon late in training would keep
        shifting the behavior policy and slow convergence.

        If use_epsilon_decay=False (default), the agent's own fixed epsilon
        (set at construction time) is used for the entire run, preserving
        the original behavior of this function.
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

        # Track the final reward for our convergence charts
        agent.record_reward(sum(final_reward))
        agent.end_episode(final_reward)

        # Optional hook for learning-curve tracking: evaluate/snapshot the agent
        # every `checkpoint_every` episodes. The callback is responsible for
        # saving/restoring any global RNG state it disturbs.
        if on_checkpoint is not None and checkpoint_every and (ep + 1) % checkpoint_every == 0:
            on_checkpoint(agent, ep + 1)

    if use_epsilon_decay:
        agent.epsilon = epsilon_end

    print("Training complete!\n")
    return agent


def evaluate_agent(agent, episodes=10000, use_betting=False, rules=None):
    """
    Evaluates a trained agent by forcing it to exploit its policy (epsilon=0).
    Returns the expected payout per episode and the win/loss/draw statistics.

    Pass the same ``rules`` used for training so the agent is measured under the
    rule variation it learned (e.g. an H17-trained agent evaluated against an
    H17 dealer).
    """
    # 1. Prepare environment and freeze agent parameters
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
            # Legal actions are retrieved from the environment state
            legal_actions = session.get_legal_actions()

            if session.env.current_player_id == agent.player_id:
                action = agent.choose_action(state, legal_actions)
            else:
                # Default behavior for non-agent turns
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]

            obs, _, terminated, _, info = session.step(action)
            state = agent.extract_state(obs)

        # 2. Accumulate rewards and track outcomes using the fixed list logic
        final_rewards_list = info.get("agent_rewards", {}).get(agent.player_id, [0.0])
        episode_total = sum(final_rewards_list)
        total_net_reward += episode_total

        if episode_total > 0:
            wins += 1
        elif episode_total < 0:
            losses += 1
        else:
            draws += 1

    # 3. Restore agent parameters
    agent.epsilon = original_epsilon
    agent.alpha = original_alpha

    # 4. Calculate and print stats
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
