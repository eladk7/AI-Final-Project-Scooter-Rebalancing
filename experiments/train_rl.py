"""Train the Q-learning agent on independent demand seeds."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.environment import ScooterEnvironment
from src.agents.q_learning import QLearningAgent
from src.metrics import EpisodeMetrics


def train_agent(episodes=3000, seed=42):
    agent = QLearningAgent(seed=seed)
    env = ScooterEnvironment()

    history = []

    for episode in range(episodes):
        env.reset(seed=10000 + episode)

        metrics = EpisodeMetrics()

        for _ in range(env.config.time_steps):
            state = agent.encode_state(env)

            action = agent.select_action(
                env, training=True
            )

            _, reward, done, truncated, info = (
                env.step(action)
            )

            finished = done or truncated

            next_state = agent.encode_state(env)

            next_legal = (
                [] if finished else env.legal_actions()
            )

            agent.update(
                state,
                action,
                reward,
                next_state,
                next_legal,
                finished,
            )

            metrics.update(reward, info)

            if finished:
                break

        agent.decay_exploration()

        row = metrics.to_dict()

        row.update({
            "episode": episode + 1,
            "epsilon": agent.epsilon,
            "q_states": len(agent.q_table),
        })

        history.append(row)

        if (episode + 1) % 250 == 0:
            recent = history[-250:]

            mean_reward = sum(
                item["total_reward"]
                for item in recent
            ) / len(recent)

            mean_service = sum(
                item["service_rate"]
                for item in recent
            ) / len(recent)

            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Reward: {mean_reward:.2f} | "
                f"Service: {mean_service:.2f}% | "
                f"Epsilon: {agent.epsilon:.4f} | "
                f"States: {len(agent.q_table)}",
                flush=True,
            )

    return agent, pd.DataFrame(history)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes", type=int, default=3000
    )

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("Episodes must be positive.")

    start = perf_counter()

    agent, history = train_agent(
        episodes=args.episodes
    )

    output = Path("results")
    output.mkdir(exist_ok=True)

    agent.save(output / "q_learning_model.json")

    history.to_csv(
        output / "q_learning_training.csv",
        index=False,
    )

    elapsed = perf_counter() - start

    summary = pd.DataFrame([{
        "episodes": args.episodes,
        "training_steps": args.episodes * 24,
        "training_seconds": elapsed,
        "q_states": len(agent.q_table),
        "q_entries": sum(
            len(actions)
            for actions in agent.q_table.values()
        ),
        "final_epsilon": agent.epsilon,
    }])

    summary.to_csv(
        output / "q_learning_training_summary.csv",
        index=False,
    )

    print("\nTRAINING SUMMARY")
    print(summary.to_string(index=False))
    print("Model saved successfully.")


if __name__ == "__main__":
    main()
