import unittest
import numpy as np

from gymnasium.utils.env_checker import check_env

from src.environment import ScooterEnvironment
from src.demand import generate_demand


class TestEnvironment(unittest.TestCase):

    def setUp(self):
        self.env = ScooterEnvironment()
        self.env.reset(seed=42)

    def test_initial_inventory(self):
        self.assertEqual(
            int(self.env.inventory.sum()), 100
        )

    def test_reproducible_demand(self):
        np.testing.assert_array_equal(
            generate_demand(42),
            generate_demand(42),
        )

    def test_reset_reproducibility(self):
        first, _ = self.env.reset(seed=42)
        demand = self.env.demand.copy()

        second, _ = self.env.reset(seed=42)

        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(
            demand, self.env.demand
        )

    def test_scooter_conservation(self):
        for _ in range(24):
            action = self.env.legal_actions()[-1]

            self.env.step(action)

            self.assertEqual(
                int(self.env.inventory.sum()), 100
            )

            self.assertTrue(
                np.all(self.env.inventory >= 0)
            )

    def test_truck_capacity(self):
        for action in self.env.actions[1:]:
            self.assertLessEqual(action[2], 20)

    def test_demand_accounting(self):
        _, _, _, _, info = self.env.step(0)

        self.assertEqual(
            info["served"] + info["unmet"],
            info["total_demand"],
        )

    def test_relocation(self):
        self.env.demand[:] = 0

        action = self.env.actions.index((0, 1, 10))

        _, reward, _, _, info = self.env.step(action)

        self.assertEqual(info["relocated"], 10)
        self.assertEqual(self.env.inventory[0], 10)
        self.assertEqual(self.env.inventory[1], 30)
        self.assertEqual(self.env.truck_zone, 1)
        self.assertEqual(info["truck_distance"], 5.0)
        self.assertAlmostEqual(reward, -3.5)

    def test_invalid_relocation(self):
        self.env.demand[:] = 0

        action = self.env.actions.index((0, 1, 20))

        self.env.step(action)

        self.assertNotIn(action, self.env.legal_actions())

        _, reward, _, _, info = self.env.step(action)

        self.assertTrue(info["invalid_action"])
        self.assertEqual(info["relocated"], 0)
        self.assertEqual(reward, -5.0)

    def test_episode_length(self):
        for hour in range(24):
            _, _, terminated, _, _ = self.env.step(0)

            self.assertEqual(terminated, hour == 23)

    def test_observation_space(self):
        observation, _ = self.env.reset(seed=42)

        self.assertTrue(
            self.env.observation_space.contains(observation)
        )

    def test_gymnasium_compatibility(self):
        check_env(self.env, skip_render_check=True)


if __name__ == "__main__":
    unittest.main()
