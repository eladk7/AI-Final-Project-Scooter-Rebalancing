"""Initial comparison including the genetic algorithm."""

from pathlib import Path

import pandas as pd

from src.agents.greedy import GreedyAgent
from src.agents.beam_search import BeamSearchAgent
from src.agents.genetic import GeneticAgent

from experiments.run_comparison import (
    NoRebalancingAgent,
    run_episode,
)


def main():
    agents = [
        NoRebalancingAgent(),
        GreedyAgent(),
        BeamSearchAgent(),
        GeneticAgent(),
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

    output = Path("results")
    output.mkdir(exist_ok=True)

    df.to_csv(
        output / "genetic_initial_results.csv",
        index=False,
    )

    summary.to_csv(
        output / "genetic_initial_summary.csv"
    )

    print("\nGENETIC ALGORITHM COMPARISON")
    print("=" * 70)
    print(summary.T.round(4).to_string())
    print("\nEpisodes:", len(df))


if __name__ == "__main__":
    main()
