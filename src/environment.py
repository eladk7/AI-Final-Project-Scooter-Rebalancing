"""Gymnasium environment for scooter fleet rebalancing."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.config import DEFAULT_CONFIG
from src.demand import DISTANCES, generate_demand


class ScooterEnvironment(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=DEFAULT_CONFIG, demand_multiplier=1.0):
        super().__init__()

        self.config = config
        self.demand_multiplier = demand_multiplier
        self.n = config.num_zones

        if self.n != 5 or config.num_trucks != 1:
            raise ValueError("This model supports five zones and one truck.")

        self.actions = [None]

        quantities = sorted({
            q for q in (1, 5, 10, 20, config.truck_capacity)
            if 0 < q <= config.truck_capacity
        })

        for source in range(self.n):
            for destination in range(self.n):
                if source != destination:
                    for quantity in quantities:
                        self.actions.append(
                            (source, destination, quantity)
                        )

        self.action_space = spaces.Discrete(len(self.actions))

        self.observation_space = spaces.MultiDiscrete(
            [config.total_scooters + 1] * self.n
            + [config.time_steps + 1, self.n]
        )

        self.hour = 0
        self.truck_zone = 2
        self.inventory = None
        self.demand = None

    def _observation(self):
        return np.array(
            [*self.inventory, self.hour, self.truck_zone],
            dtype=np.int64,
        )

    def reset(self, seed=None, options=None):
        if seed is None and self.inventory is None:
            seed = self.config.random_seed

        super().reset(seed=seed)

        self.hour = 0
        self.truck_zone = 2

        base, remainder = divmod(
            self.config.total_scooters, self.n
        )

        self.inventory = np.full(
            self.n, base, dtype=np.int64
        )

        self.inventory[:remainder] += 1

        demand_seed = int(
            self.np_random.integers(0, 2**32)
        )

        self.demand = generate_demand(
            demand_seed,
            self.config.time_steps,
            self.demand_multiplier,
        )

        return self._observation(), {}

    def legal_actions(self):
        if self.inventory is None:
            raise RuntimeError("Reset environment first.")

        legal = [0]

        for index, action in enumerate(self.actions[1:], 1):
            source, destination, quantity = action

            if self.inventory[source] >= quantity:
                legal.append(index)

        return legal

    def step(self, action):
        if self.inventory is None:
            raise RuntimeError("Reset environment first.")

        if self.hour >= self.config.time_steps:
            raise RuntimeError("Episode finished. Reset first.")

        if not self.action_space.contains(action):
            raise ValueError("Invalid action index.")

        distance = 0.0
        moved = 0
        invalid_action = False

        if action != 0:
            source, destination, quantity = self.actions[action]

            if self.inventory[source] >= quantity:
                distance = float(
                    DISTANCES[self.truck_zone, source]
                    + DISTANCES[source, destination]
                )

                self.inventory[source] -= quantity
                self.inventory[destination] += quantity
                self.truck_zone = destination
                moved = quantity

            else:
                invalid_action = True

        requests = self.demand[self.hour]
        available = self.inventory.copy()
        arrivals = np.zeros(self.n, dtype=np.int64)

        served = 0

        for source in range(self.n):
            for destination in self.np_random.permutation(self.n):
                requested = int(requests[source, destination])

                completed = min(
                    requested, int(available[source])
                )

                available[source] -= completed
                arrivals[destination] += completed
                served += completed

        self.inventory = available + arrivals

        total_demand = int(requests.sum())
        unmet = total_demand - served

        reward = (
            self.config.served_reward * served
            - self.config.unmet_penalty * unmet
            - self.config.distance_cost * distance
            - self.config.relocation_cost * moved
        )

        if invalid_action:
            reward -= 5.0

        self.hour += 1

        terminated = self.hour >= self.config.time_steps

        info = {
            "hour": self.hour,
            "total_demand": total_demand,
            "served": served,
            "unmet": unmet,
            "truck_distance": distance,
            "relocated": moved,
            "invalid_action": invalid_action,
            "inventory": self.inventory.copy(),
        }

        return (
            self._observation(),
            float(reward),
            terminated,
            False,
            info,
        )
