"""Interactive scooter fleet rebalancing simulator."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.environment import ScooterEnvironment
from src.demand import ZONE_NAMES
from src.agents.greedy import GreedyAgent
from src.agents.beam_search import BeamSearchAgent
from src.agents.genetic import GeneticAgent
from src.agents.q_learning import QLearningAgent
from experiments.run_comparison import NoRebalancingAgent


MODEL = Path(
    "results/rl_optimization/selected_q_learning_model.json"
)

OUTPUT = Path("results/demo")

POLICIES = [
    "No Rebalancing",
    "Greedy",
    "Beam Search",
    "Genetic Algorithm",
    "Q-Learning",
]

DEMAND_LEVELS = {
    "Low": 0.5,
    "Normal": 1.0,
    "High": 1.5,
    "Extreme": 2.0,
}

POSITIONS = [
    (0, 2),
    (4, 2),
    (2, 1),
    (0, 0),
    (4, 0),
]


def create_agent(name):
    factories = {
        "No Rebalancing": NoRebalancingAgent,
        "Greedy": GreedyAgent,
        "Beam Search": BeamSearchAgent,
        "Genetic Algorithm": GeneticAgent,
        "Q-Learning": lambda: QLearningAgent.load(MODEL),
    }

    return factories[name]()


def initialize(name, multiplier, seed):
    env = ScooterEnvironment(
        demand_multiplier=multiplier
    )

    env.reset(seed=seed)

    return {
        "env": env,
        "agent": create_agent(name),
        "seed": seed,
        "multiplier": multiplier,
        "history": [],
    }


def advance(sim):
    env = sim["env"]

    if env.hour >= env.config.time_steps:
        return

    before = env.inventory.copy()
    truck_before = env.truck_zone
    hour = env.hour

    start = perf_counter()

    action = sim["agent"].select_action(env)

    decision_seconds = perf_counter() - start

    transfer = env.actions[action]

    _, reward, done, _, info = env.step(action)

    if transfer is None:
        source = -1
        destination = -1
        description = "No relocation"
    else:
        source, destination, quantity = transfer

        description = (
            f"{quantity} scooters: "
            f"{ZONE_NAMES[source]} -> "
            f"{ZONE_NAMES[destination]}"
        )

    row = {
        "agent": sim["agent"].name,
        "seed": sim["seed"],
        "demand_multiplier": sim["multiplier"],
        "hour": hour,
        "action": description,
        "source": source,
        "destination": destination,
        "truck_before": truck_before,
        "truck_after": env.truck_zone,
        "demand": info["total_demand"],
        "served": info["served"],
        "unmet": info["unmet"],
        "distance": info["truck_distance"],
        "relocated": info["relocated"],
        "reward": reward,
        "decision_seconds": decision_seconds,
        "invalid_action": int(info["invalid_action"]),
    }

    for i, zone in enumerate(ZONE_NAMES):
        row[f"before_{zone}"] = int(before[i])
        row[f"after_{zone}"] = int(env.inventory[i])

    assert env.inventory.sum() == env.config.total_scooters
    assert info["served"] + info["unmet"] == info["total_demand"]
    assert not info["invalid_action"]

    sim["history"].append(row)


def city_figure(sim):
    env = sim["env"]
    fig = go.Figure()

    for i in range(len(POSITIONS)):
        for j in range(i + 1, len(POSITIONS)):
            x1, y1 = POSITIONS[i]
            x2, y2 = POSITIONS[j]

            fig.add_trace(go.Scatter(
                x=[x1, x2],
                y=[y1, y2],
                mode="lines",
                line=dict(color="#CBD5E1", width=2),
                hoverinfo="skip",
                showlegend=False,
            ))

    if sim["history"]:
        last = sim["history"][-1]

        if last["source"] >= 0:
            source = last["source"]
            destination = last["destination"]

            x1, y1 = POSITIONS[source]
            x2, y2 = POSITIONS[destination]

            fig.add_annotation(
                x=x2,
                y=y2,
                ax=x1,
                ay=y1,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.5,
                arrowwidth=4,
                arrowcolor="#2563EB",
                text="",
            )

    for i, zone in enumerate(ZONE_NAMES):
        x, y = POSITIONS[i]
        count = int(env.inventory[i])

        color = (
            "#DC2626" if count < 10
            else "#D97706" if count < 15
            else "#059669"
        )

        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode="markers+text",
            marker=dict(
                size=65,
                color=color,
                line=dict(color="white", width=3),
            ),
            text=[str(count)],
            textposition="middle center",
            textfont=dict(size=20, color="white"),
            hovertext=[f"{zone}: {count} scooters"],
            hoverinfo="text",
            showlegend=False,
        ))

        fig.add_annotation(
            x=x,
            y=y,
            text=zone,
            showarrow=False,
            yshift=-45,
            font=dict(size=14),
        )

    tx, ty = POSITIONS[env.truck_zone]

    fig.add_trace(go.Scatter(
        x=[tx + 0.38],
        y=[ty + 0.28],
        mode="markers+text",
        marker=dict(
            size=23,
            color="#2563EB",
            symbol="square",
        ),
        text=["T"],
        textposition="middle center",
        textfont=dict(color="white"),
        hovertext=["Truck location"],
        hoverinfo="text",
        showlegend=False,
    ))

    fig.update_layout(
        title="City zones and scooter inventory",
        height=460,
        margin=dict(l=10, r=10, t=45, b=20),
        xaxis=dict(
            visible=False,
            range=[-0.8, 4.8],
        ),
        yaxis=dict(
            visible=False,
            range=[-0.65, 2.65],
        ),
    )

    return fig


def summarize(history):
    frame = pd.DataFrame(history)

    demand = int(frame["demand"].sum())
    served = int(frame["served"].sum())

    return {
        "agent": frame.iloc[0]["agent"],
        "seed": int(frame.iloc[0]["seed"]),
        "demand_multiplier": float(
            frame.iloc[0]["demand_multiplier"]
        ),
        "demand": demand,
        "served": served,
        "unmet": int(frame["unmet"].sum()),
        "service_rate": (
            100 * served / demand if demand else 100
        ),
        "distance": float(frame["distance"].sum()),
        "relocated": int(frame["relocated"].sum()),
        "operational_cost": float(
            0.5 * frame["distance"].sum()
            + 0.1 * frame["relocated"].sum()
        ),
        "reward": float(frame["reward"].sum()),
        "decision_seconds": float(
            frame["decision_seconds"].sum()
        ),
    }



