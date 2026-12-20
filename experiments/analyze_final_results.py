"""Statistical analysis of independent final experiments."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from experiments.run_final_experiments import (
    validate_results,
    validate_selection,
)

ROOT = Path("results/final")
OUTPUT = ROOT / "analysis"
FIGURES = Path("results/figures")

SCENARIOS = ["Low", "Normal", "High", "Extreme"]

METRICS = [
    "service_rate",
    "served",
    "unmet",
    "truck_distance",
    "relocated",
    "operational_cost",
    "total_reward",
    "execution_time",
]

BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 2026


def confidence_interval(values):
    values = np.asarray(values, dtype=float)

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    indices = rng.integers(
        0,
        len(values),
        size=(BOOTSTRAP_REPETITIONS, len(values)),
    )

    means = values[indices].mean(axis=1)

    low, high = np.quantile(
        means, [0.025, 0.975]
    )

    return float(low), float(high)


def describe(values):
    values = np.asarray(values, dtype=float)

    low, high = confidence_interval(values)

    return {
        "n": len(values),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "ci95_low": low,
        "ci95_high": high,
    }


def descriptive_analysis(frame):
    rows = []

    for (scenario, agent), group in frame.groupby(
        ["scenario", "agent"]
    ):
        for metric in METRICS:
            rows.append({
                "scenario": scenario,
                "agent": agent,
                "metric": metric,
                **describe(group[metric]),
            })

    return pd.DataFrame(rows)


def paired_analysis(frame):
    rows = []

    for scenario, group in frame.groupby("scenario"):

        baseline = group[
            group["agent"] == "Greedy"
        ].set_index("seed").sort_index()

        if len(baseline) != 50:
            raise RuntimeError("Missing Greedy baseline.")

        for agent in group["agent"].unique():

            if agent == "Greedy":
                continue

            candidate = group[
                group["agent"] == agent
            ].set_index("seed").sort_index()

            if not candidate.index.equals(baseline.index):
                raise RuntimeError("Paired seed mismatch.")

            for metric in METRICS:

                differences = (
                    candidate[metric] - baseline[metric]
                ).to_numpy()

                stats = describe(differences)

                baseline_mean = float(
                    baseline[metric].mean()
                )

                candidate_mean = float(
                    candidate[metric].mean()
                )

                relative_change = (
                    100 * stats["mean"] / abs(baseline_mean)
                    if abs(baseline_mean) > 1e-12
                    else np.nan
                )

                higher_is_better = metric in [
                    "service_rate",
                    "served",
                    "total_reward",
                ]

                wins = (
                    differences > 1e-9
                    if higher_is_better
                    else differences < -1e-9
                )

                ties = np.isclose(
                    differences, 0, atol=1e-9, rtol=0
                )

                rows.append({
                    "scenario": scenario,
                    "agent": agent,
                    "baseline": "Greedy",
                    "metric": metric,
                    "baseline_mean": baseline_mean,
                    "candidate_mean": candidate_mean,
                    "relative_change_percent": relative_change,
                    "wins": int(wins.sum()),
                    "ties": int(ties.sum()),
                    "losses": int(
                        len(differences)
                        - wins.sum()
                        - ties.sum()
                    ),
                    **stats,
                })

    return pd.DataFrame(rows)


def overall_paired_analysis(frame):
    rows = []

    # Aggregate the four demand levels within each seed.
    # This preserves the seed as the resampling unit.

    aggregated = frame.groupby(
        ["agent", "seed"]
    )[METRICS].mean().reset_index()

    baseline = aggregated[
        aggregated["agent"] == "Greedy"
    ].set_index("seed").sort_index()

    for agent in aggregated["agent"].unique():

        if agent == "Greedy":
            continue

        candidate = aggregated[
            aggregated["agent"] == agent
        ].set_index("seed").sort_index()

        if not candidate.index.equals(baseline.index):
            raise RuntimeError("Overall seed mismatch.")

        for metric in METRICS:

            differences = (
                candidate[metric] - baseline[metric]
            )

            rows.append({
                "agent": agent,
                "baseline": "Greedy",
                "metric": metric,
                **describe(differences),
            })

    return pd.DataFrame(rows)


def save_figure(name):
    plt.tight_layout()

    plt.savefig(
        FIGURES / name,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close()


def scenario_plot(frame, metric, title, ylabel, filename):

    pivot = frame.pivot_table(
        index="scenario",
        columns="agent",
        values=metric,
        aggfunc="mean",
    ).reindex(SCENARIOS)

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8,
    )

    ax.set_title(title)
    ax.set_xlabel("Demand level")
    ax.set_ylabel(ylabel)

    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(title="Policy", fontsize=8)

    if metric == "service_rate":
        plt.ylim(0, 105)

    save_figure(filename)


def overall_plot(frame, metric, title, ylabel, filename):

    summary = frame.groupby("agent")[metric].mean()

    summary = summary.sort_values()

    plt.figure(figsize=(10, 5))

    plt.barh(
        summary.index,
        summary.values,
    )

    plt.title(title)
    plt.xlabel(ylabel)
    plt.grid(axis="x", alpha=0.25)

    if metric == "service_rate":
        plt.xlim(0, 105)

    save_figure(filename)


def reward_confidence_plot(paired):

    data = paired[
        paired["metric"] == "total_reward"
    ].sort_values("mean")

    means = data["mean"].to_numpy()
    low = data["ci95_low"].to_numpy()
    high = data["ci95_high"].to_numpy()

    plt.figure(figsize=(10, 5))

    plt.errorbar(
        means,
        data["agent"],
        xerr=[
            np.maximum(0, means - low),
            np.maximum(0, high - means),
        ],
        fmt="o",
        capsize=5,
    )

    plt.axvline(
        0,
        color="black",
        linestyle="--",
    )

    plt.title("Paired Reward Difference vs Greedy")
    plt.xlabel("Mean difference with 95% bootstrap CI")
    plt.grid(axis="x", alpha=0.25)

    save_figure("final_paired_reward_ci.png")


def runtime_quality_plot(frame):

    summary = frame.groupby("agent")[
        ["execution_time", "service_rate"]
    ].mean()

    plt.figure(figsize=(11, 6))

    for agent, row in summary.iterrows():

        plt.scatter(
            row["execution_time"],
            row["service_rate"],
            s=85,
        )

        plt.annotate(
            agent,
            (
                row["execution_time"],
                row["service_rate"],
            ),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=8,
        )

    plt.xscale("log")
    plt.title("Solution Quality vs Execution Time")
    plt.xlabel("Mean episode runtime (seconds, log scale)")
    plt.ylabel("Mean service rate (%)")
    plt.grid(alpha=0.25)

    save_figure("final_quality_runtime_tradeoff.png")


def memory_plot(memory):

    summary = memory.groupby("agent")[
        "peak_traced_memory_mb"
    ].mean().sort_values()

    plt.figure(figsize=(10, 5))

    plt.barh(summary.index, summary.values)

    plt.xscale("log")
    plt.title("Peak Traced Memory by Policy")
    plt.xlabel("Mean peak traced memory (MiB, log scale)")
    plt.grid(axis="x", alpha=0.25)

    save_figure("final_memory_comparison.png")


def sensitivity_plot(sensitivity):

    pivot = sensitivity.pivot_table(
        index="scenario",
        columns="agent",
        values="total_reward",
        aggfunc="mean",
    ).reindex(SCENARIOS)

    pivot.plot(
        kind="bar",
        figsize=(10, 5),
    )

    plt.title("Equal Planning Horizon: 3 Hours")
    plt.xlabel("Demand level")
    plt.ylabel("Mean cumulative reward")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.25)

    save_figure("final_equal_horizon.png")


def sensitivity_analysis(sensitivity):

    rows = []

    for scenario, group in sensitivity.groupby("scenario"):

        agents = sorted(group["agent"].unique())

        if len(agents) != 2:
            raise RuntimeError("Invalid sensitivity policies.")

        first = group[
            group["agent"] == agents[0]
        ].set_index("seed").sort_index()

        second = group[
            group["agent"] == agents[1]
        ].set_index("seed").sort_index()

        if not first.index.equals(second.index):
            raise RuntimeError("Sensitivity seed mismatch.")

        for metric in METRICS:

            rows.append({
                "scenario": scenario,
                "agent": agents[1],
                "baseline": agents[0],
                "planning_horizon": 3,
                "metric": metric,
                **describe(
                    second[metric] - first[metric]
                ),
            })

    return pd.DataFrame(rows)


def create_figures(frame, memory, sensitivity, paired):

    scenario_plot(
        frame,
        "service_rate",
        "Service Rate by Demand Level",
        "Service rate (%)",
        "final_service_by_scenario.png",
    )

    scenario_plot(
        frame,
        "total_reward",
        "Cumulative Reward by Demand Level",
        "Mean cumulative reward",
        "final_reward_by_scenario.png",
    )

    scenario_plot(
        frame,
        "unmet",
        "Unmet Demand by Scenario",
        "Unserved trips",
        "final_unmet_by_scenario.png",
    )

    scenario_plot(
        frame,
        "operational_cost",
        "Operational Cost by Demand Level",
        "Weighted cost units",
        "final_cost_by_scenario.png",
    )

    overall_plot(
        frame,
        "service_rate",
        "Overall Service Rate",
        "Mean service rate (%)",
        "final_overall_service.png",
    )

    overall_plot(
        frame,
        "total_reward",
        "Overall Cumulative Reward",
        "Mean cumulative reward",
        "final_overall_reward.png",
    )

    overall_plot(
        frame,
        "truck_distance",
        "Truck Travel Distance",
        "Mean distance (km)",
        "final_truck_distance.png",
    )

    overall_plot(
        frame,
        "relocated",
        "Relocated Scooters",
        "Mean relocated scooters",
        "final_relocated_scooters.png",
    )

    reward_confidence_plot(paired)
    runtime_quality_plot(frame)
    memory_plot(memory)
    sensitivity_plot(sensitivity)


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    selected = validate_selection()

    frame = pd.read_csv(ROOT / "final_results.csv")

    memory = pd.read_csv(ROOT / "memory_results.csv")

    sensitivity = pd.read_csv(
        ROOT / "sensitivity_results.csv"
    )

    validate_results(frame)

    if len(memory) != 60 or len(sensitivity) != 80:
        raise RuntimeError("Incomplete resource experiments.")

    descriptive = descriptive_analysis(frame)

    paired = paired_analysis(frame)

    overall_paired = overall_paired_analysis(frame)

    sensitivity_stats = sensitivity_analysis(sensitivity)

    descriptive.to_csv(
        OUTPUT / "descriptive_with_ci.csv",
        index=False,
    )

    paired.to_csv(
        OUTPUT / "paired_vs_greedy.csv",
        index=False,
    )

    overall_paired.to_csv(
        OUTPUT / "overall_paired_vs_greedy.csv",
        index=False,
    )

    sensitivity_stats.to_csv(
        OUTPUT / "sensitivity_paired_analysis.csv",
        index=False,
    )

    overall = frame.groupby("agent")[
        METRICS
    ].mean()

    overall["peak_traced_memory_mb"] = (
        memory.groupby("agent")[
            "peak_traced_memory_mb"
        ].mean()
    )

    overall["reward_rank"] = overall[
        "total_reward"
    ].rank(ascending=False, method="min").astype(int)

    overall["service_rank"] = overall[
        "service_rate"
    ].rank(ascending=False, method="min").astype(int)

    overall = overall.sort_values("reward_rank")

    overall.to_csv(
        OUTPUT / "final_rankings.csv"
    )

    winners = {
        "best_reward": overall["total_reward"].idxmax(),
        "best_service_rate": overall["service_rate"].idxmax(),
        "lowest_unmet_demand": overall["unmet"].idxmin(),
        "fastest_policy": overall["execution_time"].idxmin(),
        "lowest_operational_cost": overall[
            "operational_cost"
        ].idxmin(),
        "lowest_traced_memory": overall[
            "peak_traced_memory_mb"
        ].idxmin(),
        "selected_rl_model": selected,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "final_evaluation_episodes": len(frame),
    }

    (OUTPUT / "key_findings.json").write_text(
        json.dumps(winners, indent=2),
        encoding="utf-8",
    )

    create_figures(
        frame,
        memory,
        sensitivity,
        overall_paired,
    )

    print("\nFINAL RANKINGS")
    print("=" * 80)
    print(overall.T.round(4).to_string())

    print("\nOVERALL PAIRED REWARD DIFFERENCES")

    print(
        overall_paired[
            overall_paired["metric"] == "total_reward"
        ].round(4).to_string(index=False)
    )

    print("\nKEY FINDINGS")
    print(json.dumps(winners, indent=2))

    print("\nDescriptive records:", len(descriptive))
    print("Paired records:", len(paired))
    print("Overall paired records:", len(overall_paired))
    print("Sensitivity records:", len(sensitivity_stats))

    print("\nSTATISTICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
