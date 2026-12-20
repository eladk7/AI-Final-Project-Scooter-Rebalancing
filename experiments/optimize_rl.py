"""Train and select Q-learning models using independent validation."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.agents.q_learning import QLearningAgent
from src.agents.greedy import GreedyAgent

from experiments.train_rl import train_agent
from experiments.run_comparison import run_episode


OUTPUT = Path("results/rl_optimization")
FIGURES = Path("results/figures")

VALIDATION_SEEDS = range(2000, 2030)
DEMAND_LEVELS = [0.5, 1.0, 1.5, 2.0]


def train_candidate(episodes):
    label = f"Q-Learning-{episodes}"

    print(
        f"\nTRAINING {label}",
        flush=True,
    )

    start = perf_counter()

    agent, history = train_agent(
        episodes=episodes,
        seed=42,
    )

    elapsed = perf_counter() - start

    agent.save(
        OUTPUT / f"model_{episodes}.json"
    )

    history.to_csv(
        OUTPUT / f"training_{episodes}.csv",
        index=False,
    )

    summary = {
        "model": label,
        "episodes": episodes,
        "training_steps": episodes * 24,
        "training_seconds": elapsed,
        "q_states": len(agent.q_table),
        "q_entries": sum(
            len(actions)
            for actions in agent.q_table.values()
        ),
        "final_epsilon": agent.epsilon,
    }

    return agent, summary


def validate_candidate(agent, label):
    results = []

    for multiplier in DEMAND_LEVELS:
        for seed in VALIDATION_SEEDS:
            result = run_episode(
                agent,
                seed,
                demand_multiplier=multiplier,
            )

            result["model"] = label
            result["demand_multiplier"] = multiplier

            results.append(result)

    frame = pd.DataFrame(results)

    print(
        f"{label} | "
        f"Validation reward: "
        f"{frame['total_reward'].mean():.2f} | "
        f"Service: "
        f"{frame['service_rate'].mean():.2f}%",
        flush=True,
    )

    return frame


def create_training_figure():
    plt.figure(figsize=(11, 6))

    histories = {
        3000: Path(
            "results/q_learning_training.csv"
        ),
        10000: OUTPUT / "training_10000.csv",
        30000: OUTPUT / "training_30000.csv",
    }

    for episodes, path in histories.items():
        history = pd.read_csv(path)

        rolling = history["total_reward"].rolling(
            window=250,
            min_periods=250,
        ).mean()

        plt.plot(
            history["episode"],
            rolling,
            label=f"{episodes:,} episodes",
            linewidth=1.5,
        )

    plt.title("Q-Learning Training Performance")
    plt.xlabel("Training episode")
    plt.ylabel("Mean reward (250-episode window)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "rl_training_comparison.png",
        dpi=200,
    )

    plt.close()


def create_validation_figure(summary):
    ordered = summary.sort_values(
        "total_reward"
    )

    plt.figure(figsize=(10, 5))

    plt.barh(
        ordered.index,
        ordered["total_reward"],
    )

    plt.title("Validation Reward by Model")
    plt.xlabel("Mean cumulative reward")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "rl_validation_comparison.png",
        dpi=200,
    )

    plt.close()


def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES.mkdir(
        parents=True,
        exist_ok=True,
    )

    original = QLearningAgent.load(
        "results/q_learning_model.json"
    )

    original_summary = pd.read_csv(
        "results/q_learning_training_summary.csv"
    ).iloc[0].to_dict()

    original_summary["model"] = "Q-Learning-3000"

    models = {
        "Q-Learning-3000": original,
    }

    training_summaries = [
        original_summary
    ]

    validation_results = [
        validate_candidate(
            original,
            "Q-Learning-3000",
        )
    ]

    for episodes in [10000, 30000]:
        agent, summary = train_candidate(
            episodes
        )

        label = f"Q-Learning-{episodes}"

        models[label] = agent

        training_summaries.append(summary)

        validation_results.append(
            validate_candidate(agent, label)
        )

    validation_results.append(
        validate_candidate(
            GreedyAgent(),
            "Greedy",
        )
    )

    validation = pd.concat(
        validation_results,
        ignore_index=True,
    )

    if not (validation["invalid_actions"] == 0).all():
        raise RuntimeError(
            "Invalid actions found during validation."
        )

    if not (
        validation.groupby(
            ["seed", "demand_multiplier"]
        )["total_demand"].nunique() == 1
    ).all():
        raise RuntimeError(
            "Demand mismatch between models."
        )

    if len(validation) != 480:
        raise RuntimeError(
            "Unexpected validation episode count."
        )

    metrics = [
        "service_rate",
        "served",
        "unmet",
        "truck_distance",
        "relocated",
        "total_reward",
        "execution_time",
        "invalid_actions",
    ]

    summary = validation.groupby(
        "model"
    )[metrics].mean()

    scenario_summary = validation.groupby(
        ["model", "demand_multiplier"]
    )[metrics].mean()

    rl_summary = summary.loc[
        list(models.keys())
    ]

    winner = rl_summary[
        "total_reward"
    ].idxmax()

    models[winner].save(
        OUTPUT / "selected_q_learning_model.json"
    )

    validation.to_csv(
        OUTPUT / "validation_results.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT / "validation_summary.csv"
    )

    scenario_summary.to_csv(
        OUTPUT / "validation_by_scenario.csv"
    )

    pd.DataFrame(training_summaries).to_csv(
        OUTPUT / "training_summary.csv",
        index=False,
    )

    selection = pd.DataFrame([{
        "selected_model": winner,
        "validation_reward": float(
            summary.loc[winner, "total_reward"]
        ),
        "validation_service_rate": float(
            summary.loc[winner, "service_rate"]
        ),
        "validation_episodes_per_model": 120,
        "selection_metric": "mean_total_reward",
    }])

    selection.to_csv(
        OUTPUT / "selected_model.csv",
        index=False,
    )

    create_training_figure()
    create_validation_figure(summary)

    print("\nVALIDATION SUMMARY")
    print("=" * 70)
    print(summary.T.round(4).to_string())

    print("\nSELECTED Q-LEARNING MODEL")
    print(selection.to_string(index=False))

    print("\nTRAINING RESOURCE SUMMARY")
    print(
        pd.DataFrame(
            training_summaries
        ).to_string(index=False)
    )

    print("\nValidation episodes:", len(validation))
    print("RL OPTIMIZATION COMPLETED")


if __name__ == "__main__":
    main()
