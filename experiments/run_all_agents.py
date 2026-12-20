"""Preliminary comparison of all implemented agents."""

from pathlib import Path

import pandas as pd

from src.agents.greedy import GreedyAgent
from src.agents.beam_search import BeamSearchAgent
from src.agents.genetic import GeneticAgent
from src.agents.q_learning import QLearningAgent

from experiments.run_comparison import (
    NoRebalancingAgent,
    run_episode,
)


def main():
    output = Path("results")

    rl = QLearningAgent.load(
        output / "q_learning_model.json"
    )

    agents = [
        NoRebalancingAgent(),
        GreedyAgent(),
        BeamSearchAgent(),
        GeneticAgent(),
        rl,
    ]

    results = []

    for seed in range(100, 110):
        for agent in agents:
            result = run_episode(agent, seed)

            results.append(result)

            print(
                f"Seed {seed} | "
                f"{agent.name} | "
                f"Service: {result['service_rate']:.2f}% | "
                f"Reward: {result['total_reward']:.2f}",
                flush=True,
            )

    df = pd.DataFrame(results)

    columns = [
        "total_demand",
        "served",
        "unmet",
        "service_rate",
        "truck_distance",
        "relocated",
        "total_reward",
        "execution_time",
        "invalid_actions",
    ]

    summary = df.groupby("agent")[columns].mean()

    df.to_csv(
        output / "all_agents_initial_results.csv",
        index=False,
    )

    summary.to_csv(
        output / "all_agents_initial_summary.csv"
    )

    print("\nALL AGENTS COMPARISON")
    print("=" * 70)
    print(summary.T.round(4).to_string())
    print("\nEpisodes:", len(df))


if __name__ == "__main__":
    main()
