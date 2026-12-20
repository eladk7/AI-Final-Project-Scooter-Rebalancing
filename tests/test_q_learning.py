import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.environment import ScooterEnvironment
from src.agents.q_learning import QLearningAgent
from experiments.train_rl import train_agent


class TestQLearning(unittest.TestCase):

    def setUp(self):
        self.env = ScooterEnvironment()
        self.env.reset(seed=42)
        self.agent = QLearningAgent()

    def test_state_encoding(self):
        state = self.agent.encode_state(self.env)

        self.assertEqual(len(state), 7)

        self.assertTrue(
            all(0 <= value <= 3 for value in state[:5])
        )

    def test_legal_training_actions(self):
        for _ in range(100):
            action = self.agent.select_action(
                self.env, training=True
            )

            self.assertIn(
                action, self.env.legal_actions()
            )

    def test_legal_evaluation_action(self):
        action = self.agent.select_action(self.env)

        self.assertIn(
            action, self.env.legal_actions()
        )

    def test_terminal_update(self):
        state = self.agent.encode_state(self.env)

        self.agent.update(
            state, 0, 10.0, state, [], True
        )

        self.assertAlmostEqual(
            self.agent.q_value(state, 0), 1.0
        )

    def test_nonterminal_update(self):
        state = self.agent.encode_state(self.env)
        next_state = state[:-2] + (1, state[-1])

        self.agent.q_table[next_state] = {
            0: 4.0,
            1: 2.0,
            2: 100.0,
        }

        self.agent.update(
            state,
            0,
            2.0,
            next_state,
            [0, 1],
            False,
        )

        expected = 0.1 * (2.0 + 0.95 * 4.0)

        self.assertAlmostEqual(
            self.agent.q_value(state, 0),
            expected,
        )

    def test_epsilon_decay(self):
        initial = self.agent.epsilon

        self.agent.decay_exploration()

        self.assertLess(
            self.agent.epsilon, initial
        )

        for _ in range(10000):
            self.agent.decay_exploration()

        self.assertAlmostEqual(
            self.agent.epsilon,
            self.agent.epsilon_min,
        )

    def test_evaluation_is_deterministic(self):
        first = self.agent.select_action(self.env)
        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_no_future_demand_access(self):
        first = self.agent.select_action(self.env)

        self.env.demand[:] = 999

        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_evaluation_does_not_learn(self):
        self.agent.select_action(self.env)

        self.assertEqual(len(self.agent.q_table), 0)

    def test_model_serialization(self):
        state = self.agent.encode_state(self.env)

        self.agent.update(
            state, 0, 10.0, state, [], True
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"

            self.agent.save(path)

            loaded = QLearningAgent.load(path)

            self.assertEqual(
                self.agent.q_table,
                loaded.q_table,
            )

            self.assertEqual(
                self.agent.select_action(self.env),
                loaded.select_action(self.env),
            )

    def test_training_smoke(self):
        agent, history = train_agent(episodes=3)

        self.assertEqual(len(history), 3)
        self.assertGreater(len(agent.q_table), 0)

        self.assertTrue(
            np.isfinite(
                history["total_reward"]
            ).all()
        )

    def test_full_episode(self):
        for _ in range(24):
            action = self.agent.select_action(self.env)

            _, _, done, _, info = self.env.step(action)

            self.assertFalse(info["invalid_action"])

            self.assertEqual(
                int(self.env.inventory.sum()), 100
            )

        self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()
