import unittest
import numpy as np

from src.environment import ScooterEnvironment
from src.agents.beam_search import BeamSearchAgent
from src.agents.greedy import GreedyAgent
from src.planning import predict_transition


class TestBeamSearch(unittest.TestCase):

    def setUp(self):
        self.env = ScooterEnvironment()
        self.env.reset(seed=42)
        self.agent = BeamSearchAgent()

    def test_legal_action(self):
        action = self.agent.select_action(self.env)

        self.assertIn(
            action, self.env.legal_actions()
        )

    def test_deterministic_action(self):
        self.assertEqual(
            self.agent.select_action(self.env),
            self.agent.select_action(self.env),
        )

    def test_environment_not_modified(self):
        inventory = self.env.inventory.copy()
        hour = self.env.hour
        truck = self.env.truck_zone

        self.agent.select_action(self.env)

        np.testing.assert_array_equal(
            inventory, self.env.inventory
        )

        self.assertEqual(hour, self.env.hour)
        self.assertEqual(truck, self.env.truck_zone)

    def test_no_future_demand_access(self):
        first = self.agent.select_action(self.env)

        self.env.demand[:] = 999

        second = self.agent.select_action(self.env)

        self.assertEqual(first, second)

    def test_planning_conservation(self):
        for action in self.env.legal_actions():
            inventory, _, _ = predict_transition(
                self.env,
                self.env.inventory,
                self.env.truck_zone,
                self.env.hour,
                action,
            )

            self.assertAlmostEqual(
                float(inventory.sum()), 100.0
            )

            self.assertTrue(
                np.all(inventory >= -1e-9)
            )

    def test_depth_one_matches_greedy_score(self):
        beam = BeamSearchAgent(depth=1)
        greedy = GreedyAgent()

        self.env.hour = 8

        beam_action = beam.select_action(self.env)
        greedy_action = greedy.select_action(self.env)

        self.assertAlmostEqual(
            greedy.evaluate_action(
                self.env, beam_action
            ),
            greedy.evaluate_action(
                self.env, greedy_action
            ),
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

    def test_final_hour(self):
        self.env.hour = 23

        action = self.agent.select_action(self.env)

        self.assertIn(
            action, self.env.legal_actions()
        )


if __name__ == "__main__":
    unittest.main()
