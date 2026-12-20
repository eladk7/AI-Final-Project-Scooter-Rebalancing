"""Initial comparison: no rebalancing versus Greedy."""

from pathlib import Path
from time import perf_counter

import pandas as pd

from src.environment import ScooterEnvironment
from src.agents.greedy import GreedyAgent
from src.metrics import EpisodeMetrics


class NoRebalancingAgent:
    name = "No Rebalancing"

    def select_action(self, env):
        return 0


def run_episode(agent, seed, demand_multiplier=1.0):
    env = ScooterEnvironment(
        demand_multiplier=demand_multiplier
    )

    env.reset(seed=seed)

    metrics = EpisodeMetrics()
    start = perf_counter()

    for _ in range(env.config.time_steps):
        action = agent.select_action(env)

        _, reward, done, _, info = env.step(action)

        metrics.update(reward, info)

        if done:
            break

    metrics.execution_time = perf_counter() - start

    result = metrics.to_dict()
    result["agent"] = agent.name
    result["seed"] = seed

    return result


def main():
    agents = [
        NoRebalancingAgent(),
        GreedyAgent(),
    ]

    seeds = range(100, 110)

    results = []

    for seed in seeds:
        for agent in agents:
            results.append(run_episode(agent, seed))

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

    output = Path("results")
    output.mkdir(exist_ok=True)

    df.to_csv(
        output / "greedy_initial_results.csv",
        index=False,
    )

    summary.to_csv(
        output / "greedy_initial_summary.csv"
    )

    print("\nINITIAL COMPARISON")
    print("=" * 70)

    print(summary.T.round(4).to_string())

    print("\nEpisodes:", len(df))
    print("Results saved to results/")


if __name__ == "__main__":
    main()
