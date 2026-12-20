"""Deterministic forecast model for planning agents."""

import numpy as np

from src.demand import DISTANCES, expected_demand


def legal_actions(env, inventory):
    legal = [0]

    for index, action in enumerate(env.actions[1:], 1):
        source, destination, quantity = action

        if inventory[source] + 1e-9 >= quantity:
            legal.append(index)

    return legal


def predict_transition(
    env, inventory, truck_zone, hour, action
):
    inventory = np.asarray(
        inventory, dtype=float
    ).copy()

    distance = 0.0
    moved = 0

    if action != 0:
        source, destination, quantity = env.actions[action]

        if inventory[source] + 1e-9 < quantity:
            raise ValueError("Illegal planning action.")

        inventory[source] -= quantity
        inventory[destination] += quantity

        distance = float(
            DISTANCES[truck_zone, source]
            + DISTANCES[source, destination]
        )

        truck_zone = destination
        moved = quantity

    forecast = expected_demand(
        hour, env.demand_multiplier
    )

    outgoing = forecast.sum(axis=1)

    served_by_zone = np.minimum(
        inventory, outgoing
    )

    ratios = np.divide(
        served_by_zone,
        outgoing,
        out=np.zeros_like(outgoing),
        where=outgoing > 0,
    )

    completed = forecast * ratios[:, None]

    next_inventory = (
        inventory
        - completed.sum(axis=1)
        + completed.sum(axis=0)
    )

    served = float(completed.sum())
    unmet = float(forecast.sum()) - served

    config = env.config

    reward = (
        config.served_reward * served
        - config.unmet_penalty * unmet
        - config.distance_cost * distance
        - config.relocation_cost * moved
    )

    return next_inventory, truck_zone, float(reward)
