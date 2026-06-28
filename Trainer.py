from AgentSession import AgentSession
from Entitys.Action import Action

def train_agent(agent, episodes=10000):
    session = AgentSession([agent.player_id])
    print(f"Training {agent.__class__.__name__} for {episodes} episodes...")

    for ep in range(episodes):
        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)

        while not terminated:
            if session.env.current_player_id == agent.player_id:
                legal_actions = session.get_legal_actions()
                action = agent.choose_action(state, legal_actions)
                next_obs, step_reward, terminated, _, info = session.step(action)
                next_state = agent.extract_state(next_obs)
                next_legal_actions = session.get_legal_actions()
                
                agent.update(state, action, step_reward, next_state, next_legal_actions, terminated)
                state = next_state
            else:
                legal_actions = session.get_legal_actions()
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]
                next_obs, _, terminated, _, info = session.step(action)
                state = agent.extract_state(next_obs)

        final_reward = info.get("agent_rewards", {}).get(agent.player_id, 0.0)
        
        # Track the final reward for our convergence charts
        agent.record_reward(final_reward)
        agent.end_episode(final_reward)

    print("Training complete!\n")
    return agent

def evaluate_agent(agent, episodes=100000):
    """
    Evaluates a trained agent by forcing it to exploit its policy (epsilon = 0).
    Returns the expected mathematical payout per hand.
    """
    original_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Turn off random exploration
    
    session = AgentSession([agent.player_id])
    total_reward = 0.0
    
    print(f"\nEvaluating policy strictly for {episodes} episodes (Epsilon=0.0)...")
    
    for ep in range(episodes):
        obs, info = session.reset()
        terminated = session.env.is_finished()
        state = agent.extract_state(obs)
        
        while not terminated:
            if session.env.current_player_id == agent.player_id:
                legal_actions = session.get_legal_actions()
                action = agent.choose_action(state, legal_actions)
                next_obs, _, terminated, _, info = session.step(action)
                state = agent.extract_state(next_obs)
            else:
                legal_actions = session.get_legal_actions()
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]
                next_obs, _, terminated, _, info = session.step(action)
                state = agent.extract_state(next_obs)
                
        final_reward = info.get("agent_rewards", {}).get(agent.player_id, 0.0)
        total_reward += final_reward
        
    expected_payout = total_reward / episodes
    agent.epsilon = original_epsilon  # Restore epsilon to its original state
    
    print(f"Result: Expected payout per hand: {expected_payout:.4f} units")
    # Note: A perfect basic strategy usually yields around -0.005 (a 0.5% house edge)
    return expected_payout