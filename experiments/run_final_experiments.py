"""Final independent evaluation and resource measurements."""

import gc
import hashlib
import json
import platform
import sys
import tracemalloc

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.config import DEFAULT_CONFIG
from src.environment import ScooterEnvironment
from src.agents.greedy import GreedyAgent
from src.agents.beam_search import BeamSearchAgent
from src.agents.genetic import GeneticAgent
from src.agents.q_learning import QLearningAgent

from experiments.run_comparison import (
    NoRebalancingAgent,
    run_episode,
)


OUTPUT = Path("results/final")
RL_OUTPUT = Path("results/rl_optimization")
MODEL_PATH = RL_OUTPUT / "selected_q_learning_model.json"

TEST_SEEDS = range(5000, 5050)
MEMORY_SEEDS = range(5000, 5003)
SENSITIVITY_SEEDS = range(5000, 5010)

SCENARIOS = {
    "Low": 0.5,
    "Normal": 1.0,
    "High": 1.5,
    "Extreme": 2.0,
}


def make_agents():
    return [
        NoRebalancingAgent(),
        GreedyAgent(),
        BeamSearchAgent(),
        GeneticAgent(),
        QLearningAgent.load(MODEL_PATH),
    ]


def add_operational_cost(result):
    result["operational_cost"] = (
        DEFAULT_CONFIG.distance_cost
        * result["truck_distance"]
        + DEFAULT_CONFIG.relocation_cost
        * result["relocated"]
    )

    return result


def validate_selection():
    validation = pd.read_csv(
        RL_OUTPUT / "validation_results.csv"
    )

    selection = pd.read_csv(
        RL_OUTPUT / "selected_model.csv"
    )

    if len(validation) != 480:
        raise RuntimeError("Invalid validation size.")

    if len(selection) != 1:
        raise RuntimeError("Invalid model selection file.")

    candidates = validation[
        validation["model"].str.startswith("Q-Learning-")
    ]

    means = candidates.groupby(
        "model"
    )["total_reward"].mean()

    expected = means.idxmax()
    selected = selection.iloc[0]["selected_model"]

    if expected != selected:
        raise RuntimeError("Incorrect model selection.")

    if set(validation["seed"]) != set(range(2000, 2030)):
        raise RuntimeError("Unexpected validation seeds.")

    if set(TEST_SEEDS) & set(validation["seed"]):
        raise RuntimeError("Validation and test overlap.")

    if set(TEST_SEEDS) & set(range(10000, 40000)):
        raise RuntimeError("Training and test overlap.")

    if validation.duplicated(
        ["model", "seed", "demand_multiplier"]
    ).any():
        raise RuntimeError("Duplicate validation records.")

    if not (validation["invalid_actions"] == 0).all():
        raise RuntimeError("Invalid validation actions.")

    episodes = int(selected.rsplit("-", 1)[-1])

    source_path = (
        Path("results/q_learning_model.json")
        if episodes == 3000
        else RL_OUTPUT / f"model_{episodes}.json"
    )

    source_model = QLearningAgent.load(source_path)
    selected_model = QLearningAgent.load(MODEL_PATH)

    if source_model.q_table != selected_model.q_table:
        raise RuntimeError("Selected model does not match candidate.")

    print("Selected RL model:", selected)
    print("Validation reward:", round(means.loc[selected], 4))

    return selected


def demand_fingerprint(seed, multiplier):
    env = ScooterEnvironment(
        demand_multiplier=multiplier
    )

    env.reset(seed=seed)

    return hashlib.sha256(
        env.demand.tobytes()
    ).hexdigest()


def run_final_experiment():
    agents = make_agents()
    results = []

    total = (
        len(SCENARIOS)
        * len(TEST_SEEDS)
        * len(agents)
    )

    completed = 0

    for scenario, multiplier in SCENARIOS.items():

        print(
            f"\nSCENARIO: {scenario} ({multiplier}x)",
            flush=True,
        )

        for seed in TEST_SEEDS:
            fingerprint = demand_fingerprint(
                seed, multiplier
            )

            # Rotate policy order to reduce order effects.
            offset = (seed - TEST_SEEDS.start) % len(agents)
            ordered_agents = agents[offset:] + agents[:offset]

            for agent in ordered_agents:
                result = run_episode(
                    agent,
                    seed,
                    demand_multiplier=multiplier,
                )

                result["scenario"] = scenario
                result["demand_multiplier"] = multiplier
                result["demand_hash"] = fingerprint

                results.append(
                    add_operational_cost(result)
                )

                completed += 1

            if completed % 25 == 0:
                print(
                    f"Progress: {completed}/{total}",
                    flush=True,
                )

            pd.DataFrame(results).to_csv(
                OUTPUT / "final_results_partial.csv",
                index=False,
            )

    return pd.DataFrame(results)


def validate_results(frame):
    if len(frame) != 1000:
        raise RuntimeError("Expected 1000 evaluation episodes.")

    if frame.duplicated(
        ["agent", "scenario", "seed"]
    ).any():
        raise RuntimeError("Duplicate evaluation episodes.")

    if frame["agent"].nunique() != 5:
        raise RuntimeError("Expected five policies.")

    counts = frame.groupby(
        ["agent", "scenario"]
    ).size()

    if len(counts) != 20 or not (counts == 50).all():
        raise RuntimeError("Unbalanced evaluation design.")

    if not (frame["invalid_actions"] == 0).all():
        raise RuntimeError("Invalid actions detected.")

    if not (
        frame["served"] + frame["unmet"]
        == frame["total_demand"]
    ).all():
        raise RuntimeError("Demand accounting mismatch.")

    if not (
        frame.groupby(
            ["scenario", "seed"]
        )["total_demand"].nunique() == 1
    ).all():
        raise RuntimeError("Demand mismatch across policies.")

    if not frame["service_rate"].between(0, 100).all():
        raise RuntimeError("Invalid service rates.")

    expected_service = np.where(
        frame["total_demand"] > 0,
        100 * frame["served"]
        / frame["total_demand"].clip(lower=1),
        100.0,
    )

    if not np.allclose(
        expected_service,
        frame["service_rate"],
    ):
        raise RuntimeError("Service rate mismatch.")

    expected_reward = (
        DEFAULT_CONFIG.served_reward
        * frame["served"]
        - DEFAULT_CONFIG.unmet_penalty
        * frame["unmet"]
        - frame["operational_cost"]
    )

    if not np.allclose(
        expected_reward,
        frame["total_reward"],
    ):
        raise RuntimeError("Reward calculation mismatch.")

    numeric = frame.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        raise RuntimeError("Non-finite result values.")

    if not (frame["execution_time"] >= 0).all():
        raise RuntimeError("Invalid execution times.")

    if set(frame["seed"]) != set(TEST_SEEDS):
        raise RuntimeError("Unexpected final test seeds.")

    print("\nFINAL RESULTS VALIDATION PASSED")


def measure_memory():
    results = []

    factories = [
        NoRebalancingAgent,
        GreedyAgent,
        BeamSearchAgent,
        GeneticAgent,
        lambda: QLearningAgent.load(MODEL_PATH),
    ]

    for scenario, multiplier in SCENARIOS.items():
        for seed in MEMORY_SEEDS:
            for factory in factories:

                gc.collect()

                tracemalloc.start()

                try:
                    agent = factory()

                    result = run_episode(
                        agent,
                        seed,
                        demand_multiplier=multiplier,
                    )

                    current, peak = (
                        tracemalloc.get_traced_memory()
                    )

                finally:
                    tracemalloc.stop()

                results.append({
                    "agent": agent.name,
                    "scenario": scenario,
                    "seed": seed,
                    "peak_traced_memory_mb": (
                        peak / 1024**2
                    ),
                    "current_traced_memory_mb": (
                        current / 1024**2
                    ),
                    "invalid_actions": result["invalid_actions"],
                })

                del agent

        print(
            f"Memory measurements completed: {scenario}",
            flush=True,
        )

    frame = pd.DataFrame(results)

    if len(frame) != 60:
        raise RuntimeError("Expected 60 memory measurements.")

    if not (frame["invalid_actions"] == 0).all():
        raise RuntimeError("Invalid actions in memory experiment.")

    return frame


def run_sensitivity_experiment():
    agents = [
        BeamSearchAgent(
            beam_width=5,
            depth=3,
        ),
        GeneticAgent(
            population_size=30,
            generations=20,
            horizon=3,
        ),
    ]

    results = []

    for scenario, multiplier in SCENARIOS.items():
        for seed in SENSITIVITY_SEEDS:
            for agent in agents:

                result = run_episode(
                    agent,
                    seed,
                    demand_multiplier=multiplier,
                )

                result["scenario"] = scenario
                result["demand_multiplier"] = multiplier
                result["planning_horizon"] = 3

                results.append(
                    add_operational_cost(result)
                )

        print(
            f"Sensitivity completed: {scenario}",
            flush=True,
        )

    frame = pd.DataFrame(results)

    if len(frame) != 80:
        raise RuntimeError("Expected 80 sensitivity episodes.")

    if not (frame["invalid_actions"] == 0).all():
        raise RuntimeError("Invalid sensitivity actions.")

    return frame


def create_summaries(frame, memory, sensitivity):
    metrics = [
        "total_demand",
        "served",
        "unmet",
        "service_rate",
        "truck_distance",
        "relocated",
        "operational_cost",
        "total_reward",
        "execution_time",
        "invalid_actions",
    ]

    overall = frame.groupby("agent")[metrics].mean()

    by_scenario = frame.groupby(
        ["scenario", "agent"]
    )[metrics].mean()

    statistics = frame.groupby(
        ["scenario", "agent"]
    )[metrics].agg(["mean", "std", "min", "max"])

    statistics.columns = [
        "_".join(column)
        for column in statistics.columns
    ]

    memory_summary = memory.groupby("agent")[
        "peak_traced_memory_mb"
    ].agg(["mean", "std", "max"])

    overall["peak_traced_memory_mb"] = (
        memory_summary["mean"]
    )

    overall.to_csv(
        OUTPUT / "final_overall_summary.csv"
    )

    by_scenario.to_csv(
        OUTPUT / "final_scenario_summary.csv"
    )

    statistics.to_csv(
        OUTPUT / "final_descriptive_statistics.csv"
    )

    memory_summary.to_csv(
        OUTPUT / "memory_summary.csv"
    )

    sensitivity.groupby(
        ["scenario", "agent"]
    )[metrics].mean().to_csv(
        OUTPUT / "sensitivity_summary.csv"
    )

    print("\nFINAL OVERALL SUMMARY")
    print("=" * 80)
    print(overall.T.round(4).to_string())

    print("\nSERVICE RATE BY DEMAND LEVEL")

    service = frame.pivot_table(
        index="agent",
        columns="scenario",
        values="service_rate",
        aggfunc="mean",
    )

    print(service.round(3).to_string())

    print("\nMEMORY SUMMARY")
    print(memory_summary.round(4).to_string())


def save_metadata(selected, elapsed):
    metadata = {
        "selected_rl_model": selected,
        "model_sha256": hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest(),
        "model_file_size_mb": (
            MODEL_PATH.stat().st_size / 1024**2
        ),
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "test_seeds": list(TEST_SEEDS),
        "memory_seeds": list(MEMORY_SEEDS),
        "sensitivity_seeds": list(SENSITIVITY_SEEDS),
        "scenarios": SCENARIOS,
        "evaluation_episodes": 1000,
        "memory_episodes": 60,
        "sensitivity_episodes": 80,
        "total_experiment_seconds": elapsed,
        "memory_method": "Python tracemalloc",
        "memory_unit": "MiB",
        "memory_scope": (
            "Traced allocations during policy construction "
            "and episode execution; not total process RSS."
        ),
        "runtime_scope": (
            "Episode execution without tracemalloc "
            "or policy construction."
        ),
    }

    (OUTPUT / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def main():
    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected = validate_selection()

    start = perf_counter()

    print("\n===== FINAL EVALUATION =====")

    frame = run_final_experiment()

    validate_results(frame)

    frame.to_csv(
        OUTPUT / "final_results.csv",
        index=False,
    )

    print("\n===== SEPARATE MEMORY EXPERIMENT =====")

    memory = measure_memory()

    memory.to_csv(
        OUTPUT / "memory_results.csv",
        index=False,
    )

    print("\n===== EQUAL-HORIZON SENSITIVITY =====")

    sensitivity = run_sensitivity_experiment()

    sensitivity.to_csv(
        OUTPUT / "sensitivity_results.csv",
        index=False,
    )

    create_summaries(
        frame,
        memory,
        sensitivity,
    )

    elapsed = perf_counter() - start

    save_metadata(selected, elapsed)

    partial = OUTPUT / "final_results_partial.csv"

    if partial.exists():
        partial.unlink()

    print("\nFINAL EXPERIMENTS COMPLETED")
    print("Evaluation episodes:", len(frame))
    print("Memory episodes:", len(memory))
    print("Sensitivity episodes:", len(sensitivity))
    print("Total experiment seconds:", round(elapsed, 2))


if __name__ == "__main__":
    main()
