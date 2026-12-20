"""Validate the development checkpoint."""

from pathlib import Path
import pandas as pd


REQUIRED_FILES = [
    "README.md",
    "requirements.txt",
    "requirements-lock.txt",
    "main.py",
    "src/config.py",
    "src/environment.py",
    "src/demand.py",
    "src/metrics.py",
    "src/planning.py",
    "src/agents/greedy.py",
    "src/agents/beam_search.py",
    "src/agents/genetic.py",
    "src/agents/q_learning.py",
    "experiments/train_rl.py",
    "experiments/run_comparison.py",
    "experiments/run_beam_comparison.py",
    "experiments/run_genetic_comparison.py",
    "experiments/run_all_agents.py",
    "tests/test_environment.py",
    "tests/test_agents.py",
    "tests/test_beam_search.py",
    "tests/test_genetic.py",
    "tests/test_q_learning.py",
    "tests/test_integration.py",
    "results/q_learning_model.json",
    "results/q_learning_training.csv",
    "results/q_learning_training_summary.csv",
    "results/all_agents_initial_results.csv",
    "results/all_agents_initial_summary.csv",
    "docs/PROJECT_PLAN.md",
]


def main():
    missing = [
        name for name in REQUIRED_FILES
        if not Path(name).is_file()
        or Path(name).stat().st_size == 0
    ]

    if missing:
        raise RuntimeError(f"Missing files: {missing}")

    print("Required files:", len(REQUIRED_FILES))
    print("All required files exist.")

    results = pd.read_csv(
        "results/all_agents_initial_results.csv"
    )

    summary = results.groupby("agent")[
        [
            "service_rate",
            "served",
            "unmet",
            "truck_distance",
            "relocated",
            "total_reward",
            "execution_time",
            "invalid_actions",
        ]
    ].mean()

    print("\nPRELIMINARY RESULTS")
    print(summary.T.round(4).to_string())
    print("\nEvaluation episodes:", len(results))
    print("Invalid actions:", int(results["invalid_actions"].sum()))
    print("\nPROJECT VALIDATION PASSED")


if __name__ == "__main__":
    main()
