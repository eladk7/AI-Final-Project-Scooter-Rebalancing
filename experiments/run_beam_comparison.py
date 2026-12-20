"""Compare Greedy and Beam Search on identical scenarios."""

from pathlib import Path

import pandas as pd

from src.agents.greedy import GreedyAgent
from src.agents.beam_search import BeamSearchAgent

from experiments.run_comparison import (
    NoRebalancingAgent,
    run_episode,
)


def main():
    agents = [
        NoRebalancingAgent(),
        GreedyAgent(),
        BeamSearchAgent(),
    ]

    results = []

    for seed in range(100, 110):
        for agent in agents:
            result = run_episode(agent, seed)
            results.append(result)

        print(f"Completed seed {seed}", flush=True)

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
        output / "beam_initial_results.csv",
        index=False,
    )

    summary.to_csv(
        output / "beam_initial_summary.csv"
    )

    print("\nBEAM SEARCH COMPARISON")
    print("=" * 70)
    print(summary.T.round(4).to_string())
    print("\nEpisodes:", len(df))


if __name__ == "__main__":
    main()
