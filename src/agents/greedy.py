"""Greedy baseline for scooter fleet rebalancing."""

import numpy as np

from src.demand import DISTANCES, expected_demand


class GreedyAgent:
    name = "Greedy"

    def evaluate_action(self, env, action):
        inventory = env.inventory.astype(float).copy()

        distance = 0.0
        moved = 0

        if action != 0:
            source, destination, quantity = env.actions[action]

            if inventory[source] < quantity:
                return float("-inf")

            inventory[source] -= quantity
            inventory[destination] += quantity

            distance = float(
                DISTANCES[env.truck_zone, source]
                + DISTANCES[source, destination]
            )

            moved = quantity

        forecast = expected_demand(
            env.hour,
            env.demand_multiplier,
        )

        outgoing = forecast.sum(axis=1)

        served = float(
            np.minimum(inventory, outgoing).sum()
        )

        unmet = float(outgoing.sum()) - served

        config = env.config

        return (
            config.served_reward * served
            - config.unmet_penalty * unmet
            - config.distance_cost * distance
            - config.relocation_cost * moved
        )

    def select_action(self, env):
        legal = env.legal_actions()

        best_action = 0
        best_score = self.evaluate_action(env, 0)

        for action in legal:
            score = self.evaluate_action(env, action)

            if score > best_score + 1e-9:
                best_action = action
                best_score = score

        return best_action
