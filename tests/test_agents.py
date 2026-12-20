import unittest
import numpy as np

from src.environment import ScooterEnvironment
from src.agents.greedy import GreedyAgent
from src.metrics import EpisodeMetrics


class TestGreedyAgent(unittest.TestCase):

    def setUp(self):
        self.env = ScooterEnvironment()
        self.env.reset(seed=42)
        self.agent = GreedyAgent()

    def test_legal_action(self):
        action = self.agent.select_action(self.env)
        self.assertIn(action, self.env.legal_actions())

    def test_does_not_modify_environment(self):
        before = self.env.inventory.copy()
        hour = self.env.hour
        truck_zone = self.env.truck_zone

        self.agent.select_action(self.env)

        np.testing.assert_array_equal(
            before, self.env.inventory
        )

        self.assertEqual(hour, self.env.hour)
        self.assertEqual(truck_zone, self.env.truck_zone)

    def test_deterministic_action(self):
        first = self.agent.select_action(self.env)
        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_no_future_demand_access(self):
        first = self.agent.select_action(self.env)

        self.env.demand[:] = 999

        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_action_score(self):
        action = self.agent.select_action(self.env)

        self.assertGreaterEqual(
            self.agent.evaluate_action(self.env, action),
            self.agent.evaluate_action(self.env, 0),
        )

    def test_full_episode(self):
        metrics = EpisodeMetrics()

        for _ in range(24):
            action = self.agent.select_action(self.env)

            _, reward, done, _, info = self.env.step(action)

            metrics.update(reward, info)

            self.assertFalse(info["invalid_action"])
            self.assertEqual(
                int(self.env.inventory.sum()), 100
            )

        self.assertTrue(done)

        self.assertEqual(
            metrics.served + metrics.unmet,
            metrics.total_demand,
        )

        self.assertEqual(metrics.invalid_actions, 0)

    def test_metrics_service_rate(self):
        metrics = EpisodeMetrics(
            total_demand=100,
            served=80,
            unmet=20,
        )

        self.assertAlmostEqual(
            metrics.service_rate, 80.0
        )


if __name__ == "__main__":
    unittest.main()
