from AgentSession import AgentSession
from Entitys.Action import Action

def train_agent(agent, episodes=10000):
    session = AgentSession([agent.player_id])
    print(f"Training {agent.__class__.__name__} for {episodes} episodes...")

    for ep in range(episodes):
        obs, info = session.reset()
        terminated = session.env.is_finished()
        
        # State tracking for the loop
        state = agent.extract_state(obs)

        while not terminated:
            if session.env.current_player_id == agent.player_id:
                legal_actions = session.get_legal_actions()
                action = agent.choose_action(state, legal_actions)
                
                # Take the step
                next_obs, step_reward, terminated, _, info = session.step(action)
                
                # Get the new state and actions for the update math
                next_state = agent.extract_state(next_obs)
                next_legal_actions = session.get_legal_actions()
                
                # 1. Step-by-step learning happens here (Q-Learning uses this)
                agent.update(state, action, step_reward, next_state, next_legal_actions, terminated)
                
                state = next_state
                
            else:
                # If it's the dealer's turn or insurance phase, force a skip/stand
                legal_actions = session.get_legal_actions()
                action = Action.Skip if Action.Skip in legal_actions else legal_actions[0]
                
                next_obs, _, terminated, _, info = session.step(action)
                state = agent.extract_state(next_obs)

        # Get the final payout for this specific player
        final_reward = info.get("agent_rewards", {}).get(agent.player_id, 0.0)
        
        # 2. End-of-round learning happens here (Monte Carlo uses this)
        agent.end_episode(final_reward)

    print("Training complete!\n")
    return agent