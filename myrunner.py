import numpy as np
from mycheckersenv import env as make_env
from myagent import ActorCriticAgent

def play_episode(env, agent):
    """Play one full self-play game. Both sides use the same agent (shared weights).

    Returns:
        data:           dict mapping agent name -> {"obs", "masks", "actions"}
        final_rewards:  dict mapping agent name -> terminal reward
    """
    env.reset()

    data = {a: {"obs": [], "masks": [], "actions": []} for a in env.possible_agents}
    final_rewards = {a: 0.0 for a in env.possible_agents}

    for current_agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()

        if term or trunc:
            final_rewards[current_agent] = reward
            env.step(None)
            continue

        board_flat = obs["observation"].flatten().astype(np.float32)
        mask = obs["action_mask"].astype(np.float32)
        action = agent.get_action(obs)

        data[current_agent]["obs"].append(board_flat)
        data[current_agent]["masks"].append(mask)
        data[current_agent]["actions"].append(action)

        env.step(action)

    return data, final_rewards

def train(num_episodes=10_000, log_interval=500):
    """Train an Actor-Critic agent via self-play. After every game both players' trajectories are
    used for a gradient update so the agent learns from both winning and losing perspectives.
    """
    env = make_env()
    agent = ActorCriticAgent()

    stats = {"player_0": 0, "player_1": 0, "draw": 0, "moves": 0}

    for ep in range(1, num_episodes + 1):
        data, rewards = play_episode(env, agent)

        for player in env.possible_agents:
            agent.update(
                data[player]["obs"],
                data[player]["masks"],
                data[player]["actions"],
                rewards[player],
            )

        moves = sum(len(data[p]["obs"]) for p in env.possible_agents)
        stats["moves"] += moves
        if rewards["player_0"] > 0:
            stats["player_0"] += 1
        elif rewards["player_1"] > 0:
            stats["player_1"] += 1
        else:
            stats["draw"] += 1

        if ep % log_interval == 0:
            avg = stats["moves"] / log_interval
            print(
                f"Ep {ep:>6}/{num_episodes} | "
                f"P0 wins {stats['player_0']:>3} | "
                f"P1 wins {stats['player_1']:>3} | "
                f"Draws {stats['draw']:>3} | "
                f"Avg moves {avg:.1f}"
            )
            stats = {"player_0": 0, "player_1": 0, "draw": 0, "moves": 0}

    agent.save("model.pt")
    env.close()
    print("\nTraining complete. Model saved to model.pt")
    return agent

def demo_game(agent):
    """Play a single game with the trained agent and print board states."""
    env = make_env(render_mode="human")
    env.reset()

    cumulative = {a: 0.0 for a in env.possible_agents}
    move_num = 0

    print("=" * 40)
    print("        DEMO GAME  (trained agent)")
    print("=" * 40)
    env.unwrapped.render()

    for current_agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()
        cumulative[current_agent] += reward

        if term or trunc:
            env.step(None)
            continue

        action = agent.get_action(obs)
        move_num += 1

        fr, fc, tr, tc, jump = env.unwrapped._decode_action(action)
        tag = "jump" if jump else "step"
        print(f"Move {move_num}: {current_agent} {tag} ({fr},{fc})->({tr},{tc})")

        env.step(action)

    print("-" * 40)
    print(f"Game over in {move_num} moves")
    print(f"Cumulative rewards: {cumulative}")
    print("=" * 40)
    env.close()
    return cumulative

if __name__ == "__main__":
    trained_agent = train()
    print()
    demo_game(trained_agent)
