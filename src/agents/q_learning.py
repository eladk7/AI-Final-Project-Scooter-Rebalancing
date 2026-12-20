"""Tabular Q-learning agent with discretized states."""

import json
from pathlib import Path

import numpy as np


class QLearningAgent:
    name = "Q-Learning"

    def __init__(
        self,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.998,
        seed=42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table = {}

    def encode_state(self, env):
        inventory = np.digitize(
            env.inventory,
            bins=[5, 15, 30],
        )

        return tuple(
            int(value) for value in inventory
        ) + (
            int(env.hour),
            int(env.truck_zone),
        )

    def q_value(self, state, action):
        return self.q_table.get(
            state, {}
        ).get(int(action), 0.0)

    def best_action(self, state, legal):
        return int(max(
            legal,
            key=lambda action: (
                self.q_value(state, action),
                -action,
            ),
        ))

    def select_action(self, env, training=False):
        state = self.encode_state(env)
        legal = env.legal_actions()

        if training and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))

        return self.best_action(state, legal)

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        next_legal,
        done,
    ):
        old_value = self.q_value(state, action)

        if done:
            target = reward
        else:
            next_value = max(
                self.q_value(next_state, candidate)
                for candidate in next_legal
            )

            target = reward + self.gamma * next_value

        new_value = old_value + self.alpha * (
            target - old_value
        )

        self.q_table.setdefault(state, {})[
            int(action)
        ] = float(new_value)

    def decay_exploration(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(
            parents=True, exist_ok=True
        )

        data = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "q_table": {
                ",".join(map(str, state)): {
                    str(action): value
                    for action, value in actions.items()
                }
                for state, actions in self.q_table.items()
            },
        }

        path.write_text(
            json.dumps(data, allow_nan=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        data = json.loads(
            Path(path).read_text(encoding="utf-8")
        )

        agent = cls(
            alpha=data["alpha"],
            gamma=data["gamma"],
            epsilon=data["epsilon"],
            epsilon_min=data["epsilon_min"],
            epsilon_decay=data["epsilon_decay"],
        )

        agent.q_table = {
            tuple(map(int, state.split(","))): {
                int(action): float(value)
                for action, value in actions.items()
            }
            for state, actions in data["q_table"].items()
        }

        return agent
